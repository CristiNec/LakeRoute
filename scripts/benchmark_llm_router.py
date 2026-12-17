"""
scripts/benchmark_llm_router.py
Benchmark comparativ al modelelor LLM (locale Ollama + OCI Generative AI) pe
sarcinile reale ale agentilor din Autonomous Lakehouse, plus simularea
strategiilor de routing (STATIC / COST_AWARE / CASCADE) pe datele masurate.

SURSE DE DATE (--source):
    bronze     tabela din Bronze (implicit cand dai --table). Citire cu Spark + Delta
               (sesiune creata de script; sau --spark-factory pachet.modul:functie pentru
               sesiunea proiectului). Alternativ: --reader deltars (pip install deltalake)
    csv        un fisier CSV oarecare (--csv cale)
    synthetic  schema sintetica de tranzactii, fara nicio data reala (implicit
               cand nu dai nimic)

EXEMPLE (din radacina proiectului, cu mediul virtual activat):
    python scripts/benchmark_llm_router.py --table transactions --repeats 5
    python scripts/benchmark_llm_router.py --table transactions --spark-memory 4g
    python scripts/benchmark_llm_router.py --source csv --csv data/raw/sample.csv
    python scripts/benchmark_llm_router.py                       # schema sintetica
    python scripts/benchmark_llm_router.py --models llama3.1,meta.llama-3.3-70b-instruct --include-heavy

RASPUNSUL CORECT (adevarul-teren) pentru scorul semantic:
    - se DEDUCE din date: tinta = coloana binara 0/1 (preferat cu nume fraud/target/label),
      id-uri = coloane cu >=98% valori unice, timestamp = coloane de tip data, numerice = restul
      coloanelor numerice;
    - tipurile semantice din catalog sunt EURISTICE (dupa nume si tip); le poti inlocui cu
      etichete manuale: --ground-truth fisier.json, de forma
        {"target": "is_fraud", "ids": ["transaction_id"], "timestamps": ["transaction_date"],
         "semantic_types": {"transaction_amount": "amount", "country": ["location","category"]}}

CE SE MASOARA, per (model, sarcina), pe N repetari:
    succes apel, JSON valid strict/lenient, validitate structurala (schema asteptata de
    agent), scor semantic [0,1], latenta (medie, STDEV populationala, p50, p95), tokeni,
    tokeni/s, cost estimat USD, S(m,t) din router, cold start per model.

--samples real|masked|none controleaza ce valori din date intra in prompturi
(implicit real; masked = pattern ex. "C77" -> "A99"; none = fara exemple).

Rezultate in results/benchmark_<timestamp>/:
    raw_calls.csv, summary_model_task.csv, summary_model.csv, strategy_simulation.csv,
    dataset_profile.json, summary.md (tabele gata de inclus in lucrare)
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import llm_router as R  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

SEMANTIC_TYPES = "id/name/amount/date/flag/category/score/location/contact/text/other"
ANALYSIS_REGISTRY = ["distribution", "aggregation", "correlation", "top_n", "time_series",
                     "segment_comparison", "anomaly_summary", "percentile", "geographic", "free_sql"]
ENRICH_REGISTRY = ["time_features", "amount_bucket", "risk_score", "geo_features",
                   "cross_border", "log_amount"]
DQ_RULES = ["not_null", "range", "regex", "accepted_values", "no_duplicates"]
NUMERIC_TYPES = ("LongType", "DoubleType")


# ─────────────────────────────────────────────────────────────────────────────
# Contextul setului de date (aceeasi structura pentru toate sursele)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Ctx:
    table: str
    source: str
    n_rows: int
    cols: list
    dtype: dict                 # col -> StringType|LongType|DoubleType|BooleanType|TimestampType
    samples: dict               # col -> [str, ...] (conform --samples)
    stats: dict                 # col -> {null_pct, distinct, min, max, avg}
    head_rows: list             # 3 randuri (liste de str) pentru analiza de schema
    numeric: set
    target: str | None
    ids: set
    timestamps: set
    sem_types: dict             # col -> set(tipuri semantice acceptate)
    sem_source: str             # manual | euristic | sintetic
    interpret_rows: list        # [{"label":..., "count":..., "rate":...|None}]
    interpret_label: str
    interpret_patterns: list
    dq_facts: dict
    samples_mode: str = "real"
    truth_notes: dict = field(default_factory=dict)


def mask_value(v) -> str:
    s = str(v)[:24]
    s = re.sub(r"\d", "9", s)
    s = re.sub(r"[A-Z]", "A", s)
    return re.sub(r"[a-z]", "a", s)


DATE_RE = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2})?)?$")
OUTPUTS: list = []   # continutul brut al raspunsurilor (pentru diagnostic)

NAME_HINTS = [
    (r"(^|_)id($|_)|uuid|guid|(^|_)key($|_)|(^|_)cod($|_)", {"id", "category", "other"}),
    (r"latitude|longitude|(^|_)lat($|_)|(^|_)lon($|_)|(^|_)lng($|_)", {"location", "amount", "score", "other"}),
    (r"amount|balance|price|sum|total|value|suma|pret", {"amount"}),
    (r"score|rate|risk|prob|rating", {"score"}),
    (r"country|city|region|state|address|location|tara|oras", {"location", "category"}),
    (r"email|phone|iban|mobile|telefon", {"contact"}),
    (r"(^|_)name($|_)|first|last|nume", {"name", "text"}),
]


def _is_binary_series(s) -> bool:
    vals = {str(v).strip().lower() for v in s.dropna().unique()}
    return len(vals) == 2 and vals <= {"0", "1", "0.0", "1.0", "true", "false"}


def spark_like_dtype(s) -> str:
    import pandas as pd
    if pd.api.types.is_bool_dtype(s):
        return "BooleanType"
    if pd.api.types.is_integer_dtype(s):
        return "LongType"
    if pd.api.types.is_float_dtype(s):
        return "DoubleType"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "TimestampType"
    return "StringType"


def _num_pattern(num: int) -> str:
    return str(num)


def fold(text: str) -> str:
    """elimina diacriticele (inclusiv ş/ţ cu sedila vs ș/ț cu virgula) si trece in litere mici"""
    import unicodedata
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)).lower()


def normalize_numbers(text: str) -> str:
    """elimina separatorii de mii (1.200 / 1,200 / 1 200 -> 1200)"""
    return re.sub(r"(?<=\d)[.,\s](?=\d{3}\b)", "", text)


def rate_patterns(rate: float) -> list:
    cands = {f"{rate * 100:.1f}", f"{rate * 100:.0f}", f"{rate:.3f}", f"{rate:.2f}"}
    return [re.escape(c).replace(r"\.", "[.,]") for c in cands]


def build_ctx_from_df(df, table: str, source: str, samples_mode: str, truth: dict | None) -> Ctx:
    import pandas as pd
    truth = truth or {}
    cols = [c for c in df.columns if not str(c).startswith("_")]
    n = len(df)
    dtype, stats, samples = {}, {}, {}
    for c in cols:
        s = df[c]
        dt = spark_like_dtype(s)
        dtype[c] = dt
        nn = s.dropna()
        st = {"null_pct": round(float(s.isna().mean()) * 100, 2), "distinct": int(nn.nunique())}
        if dt in NUMERIC_TYPES and len(nn):
            st.update(min=round(float(nn.min()), 4), max=round(float(nn.max()), 4), avg=round(float(nn.mean()), 4))
        stats[c] = st
        vals = [str(v) for v in nn.drop_duplicates().head(3).tolist()]
        samples[c] = [] if samples_mode == "none" else ([mask_value(v) for v in vals] if samples_mode == "masked" else vals)

    numeric_all = {c for c in cols if dtype[c] in NUMERIC_TYPES}

    # timestamp-uri
    ts = set()
    for c in cols:
        if dtype[c] == "TimestampType":
            ts.add(c)
        elif dtype[c] == "StringType":
            head = [str(v) for v in df[c].dropna().head(20)]
            if head and all(DATE_RE.match(v) for v in head):
                ts.add(c)
        if re.search(r"date|time|timestamp|data_", c.lower()) and dtype[c] in ("StringType", "TimestampType"):
            ts.add(c)

    # id-uri: >= 98% valori unice, fara nule (toleranta pentru randuri duplicate)
    ids = {c for c in cols if n >= 20 and df[c].notna().all() and stats[c]["distinct"] >= 0.98 * n
           and dtype[c] in ("StringType", "LongType") and c not in ts}

    # tinta binara
    bin_cols = [c for c in cols if c not in ids and _is_binary_series(df[c])]
    pref = [c for c in bin_cols if re.search(r"fraud|target|label|class|churn|default", c.lower())]
    target = truth.get("target") or (pref[0] if len(pref) == 1 else (bin_cols[0] if len(bin_cols) == 1 else None))
    ids = set(truth["ids"]) if truth.get("ids") else ids
    ts = set(truth["timestamps"]) if truth.get("timestamps") else ts

    # tipuri semantice (euristic sau manual)
    sem, sem_source = {}, "euristic"
    for c in cols:
        if c == target:
            sem[c] = {"flag"}
        elif c in ids:
            sem[c] = {"id", "contact", "location", "other"} if re.search(r"ip|address|email|phone", c.lower()) else {"id"}
        elif c in ts:
            sem[c] = {"date"}
        else:
            exp = None
            for pat, tset in NAME_HINTS:
                if re.search(pat, c.lower()):
                    exp = set(tset)
                    break
            if exp is None:
                if c in numeric_all:
                    exp = {"amount", "score", "other"}
                elif stats[c]["distinct"] <= 50 and n and stats[c]["distinct"] / n < 0.2:
                    exp = {"category", "text", "other"}
                else:
                    exp = {"text", "other", "name", "category"}
            sem[c] = exp
    if truth.get("semantic_types"):
        sem_source = "manual"
        for c, t in truth["semantic_types"].items():
            sem[c] = set(t) if isinstance(t, (list, set)) else {t}

    numeric_truth = {c for c in numeric_all if c != target and c not in ids and c not in ts
                     and stats[c]["null_pct"] < 50}

    # date pentru sarcina de interpretare: grupare dupa o coloana categorica
    cat = [c for c in cols if dtype[c] == "StringType" and c not in ids and c not in ts and 2 <= stats[c]["distinct"] <= 30]
    hint = [c for c in cat if re.search(r"country|category|region|type|status|channel|segment|tara|city", c.lower())]
    group_col = (hint or sorted(cat, key=lambda c: stats[c]["distinct"]))[:1]
    group_col = group_col[0] if group_col else None
    rows, label, patterns = [], "", []
    if group_col:
        g = df.groupby(group_col).size().sort_values(ascending=False).head(4)
        tgt_num = None
        if target:
            tgt_num = pd.to_numeric(df[target].astype(str).str.lower().replace({"true": "1", "false": "0"}), errors="coerce")
        for i, (lab, cnt) in enumerate(g.items(), 1):
            rate = float(tgt_num[df[group_col] == lab].mean()) if tgt_num is not None else None
            shown = str(lab) if samples_mode == "real" else f"Categoria_{i}"
            rows.append({"label": shown, "count": int(cnt), "rate": None if rate is None or math.isnan(rate) else round(rate, 4)})
        with_rate = [r for r in rows if r["rate"] is not None and r["count"] >= 5]
        if with_rate:
            best = max(with_rate, key=lambda r: r["rate"])
            label, patterns = best["label"], rate_patterns(best["rate"])
        else:
            best = rows[0]
            label, patterns = best["label"], [re.escape(str(best["count"]))]

    # fapte pentru raportul DQ (calculate pe date)
    try:
        dup = int(df.duplicated().sum())
    except Exception:
        dup = 0
    nulls = sorted(((c, int(df[c].isna().sum())) for c in cols), key=lambda x: -x[1])
    nulls = [(c, k) for c, k in nulls if k > 0][:2]

    return Ctx(
        table=table, source=source, n_rows=n, cols=cols, dtype=dtype, samples=samples, stats=stats,
        head_rows=[[mask_value(v) if samples_mode == "masked" else ("" if samples_mode == "none" else str(v))
                    for v in df[cols].iloc[i].tolist()] for i in range(min(3, n))],
        numeric=numeric_all, target=target, ids=ids, timestamps=ts, sem_types=sem, sem_source=sem_source,
        interpret_rows=rows, interpret_label=label, interpret_patterns=patterns,
        dq_facts={"n_rows": n, "dup_rows": dup, "null_cols": nulls}, samples_mode=samples_mode,
        truth_notes={"numeric_truth": sorted(numeric_truth), "group_col": group_col},
    )


def synthetic_ctx() -> Ctx:
    cols = {
        "transaction_id": ("StringType", ["T1001", "T1002", "T1003"]),
        "customer_id": ("StringType", ["C77", "C12", "C77"]),
        "transaction_amount": ("DoubleType", [120.5, 9.99, 4300.0]),
        "transaction_date": ("StringType", ["03/02/2025", "04/02/2025", "04/02/2025"]),
        "country": ("StringType", ["RO", "DE", "NG"]),
        "merchant_category": ("StringType", ["grocery", "travel", "electronics"]),
        "is_fraud": ("IntegerType", [0, 0, 1]),
        "fraud_risk_score": ("DoubleType", [0.03, 0.01, 0.91]),
        "customer_age": ("IntegerType", [34, 51, 27]),
        "account_balance": ("DoubleType", [2300.0, 120.4, 15000.0]),
    }
    names = list(cols)
    dtype = {c: ("LongType" if t == "IntegerType" else t) for c, (t, _) in cols.items()}
    numeric = {c for c in names if dtype[c] in NUMERIC_TYPES}
    sem = {"transaction_id": {"id"}, "customer_id": {"id"}, "transaction_amount": {"amount"},
           "transaction_date": {"date"}, "country": {"location", "category"}, "merchant_category": {"category"},
           "is_fraud": {"flag"}, "fraud_risk_score": {"score"}, "customer_age": {"other", "amount", "score"},
           "account_balance": {"amount"}}
    return Ctx(
        table="transactions", source="synthetic", n_rows=50000, cols=names, dtype=dtype,
        samples={c: [str(v) for v in s] for c, (_, s) in cols.items()},
        stats={c: {"null_pct": 0.0, "distinct": 3} for c in names},
        head_rows=[[str(cols[c][1][i]) for c in names] for i in range(3)],
        numeric=numeric, target="is_fraud", ids={"transaction_id", "customer_id"},
        timestamps={"transaction_date"}, sem_types=sem, sem_source="sintetic",
        interpret_rows=[{"label": "RO", "count": 1200, "rate": 0.021}, {"label": "NG", "count": 300, "rate": 0.187},
                        {"label": "DE", "count": 900, "rate": 0.012}],
        interpret_label="NG", interpret_patterns=rate_patterns(0.187),
        dq_facts={"n_rows": 50000, "dup_rows": 245, "null_cols": [("country", 120)]},
        truth_notes={"numeric_truth": ["account_balance", "customer_age", "fraud_risk_score", "transaction_amount"],
                     "group_col": "country"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Incarcare date
# ─────────────────────────────────────────────────────────────────────────────

def make_spark(args):
    """Sesiune Spark locala cu Delta, pentru citirea Bronze."""
    try:
        from pyspark.sql import SparkSession
        from delta import configure_spark_with_delta_pip
    except ImportError as e:
        sys.exit(f"PySpark / delta-spark indisponibile in acest mediu: {e}")
    builder = (SparkSession.builder.appName("llm-router-benchmark").master("local[2]")
               .config("spark.driver.memory", args.spark_memory)
               .config("spark.sql.shuffle.partitions", "2")
               .config("spark.ui.enabled", "false")
               .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
               .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"))
    return configure_spark_with_delta_pip(builder).getOrCreate()


def _decimals_to_float(df):
    import decimal
    for c in df.columns:
        if df[c].dtype == object:
            first = next((v for v in df[c] if v is not None), None)
            if isinstance(first, decimal.Decimal):
                df[c] = df[c].astype(float)
    return df


def load_dataframe(args):
    import pandas as pd
    if args.source == "csv":
        return pd.read_csv(args.csv, nrows=args.max_rows), Path(args.csv).stem, "csv"
    bronze = Path(args.bronze_path or os.getenv("BRONZE_PATH", "./data/bronze")).resolve()
    path = str(bronze / args.table)
    if not Path(path).exists():
        have = sorted(p.name for p in bronze.iterdir()) if bronze.exists() else []
        sys.exit(f"Nu exista {path}\nTabele in Bronze: {have}")
    if args.reader == "deltars":
        try:
            from deltalake import DeltaTable
        except ImportError:
            sys.exit("--reader deltars necesita: pip install deltalake  (apoi `pip check`)")
        dt = DeltaTable(path)
        try:
            df = dt.to_pyarrow_dataset().head(args.max_rows).to_pandas()
        except Exception:
            df = dt.to_pandas().head(args.max_rows)
        return df, args.table, "bronze (delta-rs)"
    # Spark (implicit): sesiune proprie sau din --spark-factory
    if args.spark_factory:
        mod, fn = args.spark_factory.split(":")
        spark = getattr(importlib.import_module(mod), fn)()
    else:
        spark = make_spark(args)
    try:
        sdf = spark.read.format("delta").load(path)
        total = sdf.count()
        df = _decimals_to_float(sdf.limit(args.max_rows).toPandas())
        print(f"Bronze/{args.table}: {total} randuri in tabela; profilate {len(df)}; {len(df.columns)} coloane")
    finally:
        spark.stop()            # elibereaza JVM-ul inainte de benchmark (Ollama are nevoie de RAM)
    return df, args.table, "bronze (Spark)"


# ─────────────────────────────────────────────────────────────────────────────
# Parsare JSON si utilitare de scor
# ─────────────────────────────────────────────────────────────────────────────

def strip_fences(s: str) -> str:
    s = s.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else s


def parse_strict(s: str):
    try:
        return json.loads(strip_fences(s))
    except Exception:
        return None


def parse_lenient(s: str, kind: str):
    obj = parse_strict(s)
    if obj is not None:
        return obj
    m = re.search(r"\[.*\]" if kind == "array" else r"\{.*\}", s, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            return None
    return None


def _f1(pred: set, truth: set) -> float:
    if not pred or not truth:
        return 0.0
    tp = len(pred & truth)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(truth)
    return 2 * p * r / (p + r)


def _avg(parts):
    parts = [p for p in parts if p is not None]
    return statistics.mean(parts) if parts else 0.0


def schema_text(ctx: Ctx, cols=None) -> str:
    out = []
    for c in (cols or ctx.cols):
        st = ctx.stats[c]
        extra = [f"distinct={st['distinct']}"]
        if "min" in st:
            extra = [f"min={st['min']}, max={st['max']}, avg={st['avg']}"] + extra
        ex = ctx.samples[c] if ctx.samples[c] else "indisponibile"
        out.append(f"  - {c} ({ctx.dtype[c]}): exemple {ex} [{', '.join(extra)}]")
    return "\n".join(out)


# ─────────────────────────────────────────────────────────────────────────────
# Sarcini: (task, system, prompt, validator, kind); validator -> (schema_ok, semantic)
# ─────────────────────────────────────────────────────────────────────────────

def t_catalog_single(ctx: Ctx):
    cand = [c for c in ctx.cols if c in ctx.numeric and c != ctx.target and c not in ctx.ids]
    col = cand[0] if cand else ctx.cols[0]
    prompt = (
        f"Coloana '{col}' din tabelul '{ctx.table}'.\n"
        f"Tip: {ctx.dtype[col]}, null: {ctx.stats[col]['null_pct']}%, sample: {ctx.samples[col][:3]}\n\n"
        "Returneaza un singur obiect JSON:\n"
        f'{{"column_name":"{col}","business_description":"descriere scurta in romana",'
        f'"semantic_type":"{SEMANTIC_TYPES}","pii":false,"tags":["tag"],'
        '"dq_rules_suggested":["not_null"],"business_owner":"Finance/Risk/Operations/Customer/Other"}\n'
        "DOAR JSON."
    )

    def validate(content):
        o = parse_lenient(content, "object")
        if isinstance(o, list) and len(o) == 1:
            o = o[0]
        if not isinstance(o, dict):
            return False, 0.0
        need = {"column_name", "business_description", "semantic_type", "pii", "tags",
                "dq_rules_suggested", "business_owner"}
        ok = need <= set(o) and o.get("column_name") == col and bool(str(o.get("business_description", "")).strip())
        return ok, 1.0 if str(o.get("semantic_type", "")).lower() in ctx.sem_types[col] else 0.0
    return "catalog_column_simple", "Returneaza DOAR un obiect JSON valid.", prompt, validate, "object"


def t_catalog_batch(ctx: Ctx):
    cols = ctx.cols[:6]
    lines = "\n".join(
        f"- {c} (tip: {ctx.dtype[c]}, null: {ctx.stats[c]['null_pct']}%, distinct: {ctx.stats[c]['distinct']}, "
        f"sample: {ctx.samples[c][:3]})" + (f", min={ctx.stats[c]['min']}, max={ctx.stats[c]['max']}" if "min" in ctx.stats[c] else "")
        for c in cols)
    prompt = (
        f"Tabel: {ctx.table}. Genereaza metadate business pentru {len(cols)} coloane.\n\n{lines}\n\n"
        f"Returneaza EXACT {len(cols)} obiecte JSON intr-un array.\n"
        'Format: [{"column_name":"...","business_description":"...(romana, max 15 cuvinte)",'
        f'"semantic_type":"{SEMANTIC_TYPES}","pii":false,"tags":["tag1"],'
        '"dq_rules_suggested":["not_null"],"business_owner":"Finance/Risk/Operations/Customer/Other"}]\n'
        "DOAR array JSON, fara text."
    )

    def validate(content):
        a = parse_lenient(content, "array")
        if not isinstance(a, list) or not all(isinstance(x, dict) for x in a):
            return False, 0.0
        need = {"column_name", "business_description", "semantic_type", "pii", "tags",
                "dq_rules_suggested", "business_owner"}
        ok = len(a) == len(cols) and {x.get("column_name") for x in a} == set(cols) and all(need <= set(x) for x in a)
        hits = sum(1 for x in a if str(x.get("semantic_type", "")).lower() in ctx.sem_types.get(x.get("column_name"), set()))
        return ok, hits / len(cols)
    return ("catalog_batch", "Returneaza DOAR un array JSON valid. Fara markdown. Fara text suplimentar.",
            prompt, validate, "array")


def t_dq_rules(ctx: Ctx):
    prompt = (
        "Pe baza acestui profil de date, defineste regulile de validare potrivite in format JSON.\n"
        "Returneaza DOAR un array JSON valid cu reguli, fara alt text.\n"
        'Exemplu: [{"column":"email","rule":"not_null"},{"column":"age","rule":"range","min":0,"max":130}]\n'
        f"Reguli permise: {', '.join(DQ_RULES)}\n\nProfil (tabel {ctx.table}):\n{schema_text(ctx)}"
    )

    def validate(content):
        a = parse_lenient(content, "array")
        if not isinstance(a, list) or not a:
            return False, 0.0
        good = 0
        for r in a:
            if not (isinstance(r, dict) and r.get("column") in ctx.cols and r.get("rule") in DQ_RULES):
                continue
            if r["rule"] == "range":
                if not (isinstance(r.get("min"), (int, float)) and isinstance(r.get("max"), (int, float))
                        and r["min"] <= r["max"] and r["column"] in ctx.numeric):
                    continue
            good += 1
        return (good == len(a) and len(a) >= 3), good / len(a)
    return ("dq_rules_proposal", "Returneaza doar JSON valid, fara explicatii sau markdown.",
            prompt, validate, "array")


def t_analysis_proposal(ctx: Ctx):
    reg = "\n".join(f"  - {k}" for k in ANALYSIS_REGISTRY)
    prompt = (
        f"Esti un analist de date expert. Analizeaza schema tabelului '{ctx.table}' cu {ctx.n_rows} randuri "
        f"si propune 5-8 analize valoroase.\n\nSCHEMA:\n{schema_text(ctx)}\n\nTIPURI DE ANALIZE DISPONIBILE:\n{reg}\n\n"
        "Returneaza DOAR un array JSON cu propunerile. Fiecare propunere trebuie sa aiba:\n"
        '- "type": tipul analizei din lista\n- "title": titlu scurt (max 8 cuvinte)\n'
        '- "rationale": de ce e valoroasa (1 propozitie)\n'
        '- "params": parametrii necesari pentru executie (coloane existente din schema), ca OBIECT JSON\n'
        '- "priority": high/medium/low\n- "insight": ce insight ne asteptam\n'
        "Returneaza DOAR JSON valid, fara text suplimentar sau markdown."
    )
    skip = {"agg_function", "period", "sql", "n", "percentiles", "extra_columns"}

    def validate(content):
        a = parse_lenient(content, "array")
        if not isinstance(a, list) or not a or not all(isinstance(x, dict) for x in a):
            return False, 0.0
        ok = 5 <= len(a) <= 8
        scores = []
        for p in a:
            params = p.get("params")
            if (p.get("type") not in ANALYSIS_REGISTRY or not isinstance(params, dict)
                    or not str(p.get("title", "")).strip() or p.get("priority") not in ("high", "medium", "low")):
                ok = False
            vals = []
            if isinstance(params, dict):
                for k, v in params.items():
                    if k not in skip:
                        vals += [v] if isinstance(v, str) else (v if isinstance(v, list) else [])
            vals = [v for v in vals if isinstance(v, str)]
            scores.append(sum(v in ctx.cols for v in vals) / len(vals) if vals else 0.0)
        types = {p.get("type") for p in a if p.get("type") in ANALYSIS_REGISTRY}
        return ok, 0.7 * statistics.mean(scores) + 0.3 * min(1.0, len(types) / 5)
    return ("analysis_proposal", "Returneaza doar JSON valid. Fara markdown, fara ```json, fara explicatii.",
            prompt, validate, "array")


def t_enrichment(ctx: Ctx):
    reg = "\n".join(f"  - {k}" for k in ENRICH_REGISTRY)
    prompt = (
        f"Analizeaza schema tabelului '{ctx.table}' si propune imbogatiri de date relevante.\n\n"
        f"SCHEMA TABEL:\n{schema_text(ctx)}\n\nTIPURI DE IMBOGATIRE DISPONIBILE:\n{reg}\n\n"
        "Returneaza DOAR un array JSON valid cu propunerile tale. Fiecare propunere trebuie sa aiba:\n"
        '- "type": tipul din lista\n- "rationale": de ce e utila (1 propozitie)\n'
        '- "params": parametrii necesari, ca obiect (ex: {"date_column": "<coloana>"})\n'
        '- "new_columns": lista coloanelor noi\n- "priority": high/medium/low\n'
        "Propune doar imbogatirile pentru care exista coloanele necesare in schema.\n"
        "Returneaza doar JSON, fara text suplimentar."
    )

    def validate(content):
        a = parse_lenient(content, "array")
        if not isinstance(a, list) or not a or not all(isinstance(x, dict) for x in a):
            return False, 0.0
        good, ok = 0, True
        for p in a:
            valid = (p.get("type") in ENRICH_REGISTRY and isinstance(p.get("params"), dict)
                     and isinstance(p.get("new_columns"), list) and bool(p["new_columns"])
                     and p.get("priority") in ("high", "medium", "low"))
            grounded = (isinstance(p.get("params"), dict)
                        and all(v in ctx.cols for v in p["params"].values() if isinstance(v, str)))
            ok = ok and bool(valid)
            good += 1 if (valid and grounded) else 0
        return ok, good / len(a)
    return ("enrichment_proposal", "Returneaza doar JSON valid, fara markdown sau explicatii.",
            prompt, validate, "array")


def t_ml_strategy(ctx: Ctx):
    prompt = (
        f"Esti expert ML. Pentru tabelul Gold '{ctx.table}' alege strategia ML.\n\nSCHEMA:\n{schema_text(ctx)}\n\n"
        "Raspunde cu un obiect JSON:\n"
        '{"ml_type":"classification|regression|clustering","target_column":"...",'
        '"feature_columns":["..."],"data_notes":"observatii"}\n\nReguli STRICTE:\n'
        "- Coloana cu exact 2 valori distincte (0/1) => classification, aceasta e TINTA\n"
        "- Include in feature_columns TOATE coloanele numerice cu null_pct < 50%\n"
        "- EXCLUDE: coloane id text, coloana tinta\n- DOAR JSON valid, fara text suplimentar"
    )
    num_truth = set(ctx.truth_notes["numeric_truth"])

    def validate(content):
        o = parse_lenient(content, "object")
        if not isinstance(o, dict):
            return False, 0.0
        feats = o.get("feature_columns")
        ok = (o.get("ml_type") in ("classification", "regression", "clustering")
              and isinstance(feats, list) and bool(feats) and "target_column" in o)
        fs = {f for f in feats if isinstance(f, str)} if isinstance(feats, list) else set()
        grounded = (len(fs & set(ctx.cols)) / len(fs)) if fs else 0.0
        parts = [
            (o.get("ml_type") == "classification") if ctx.target else None,
            (o.get("target_column") == ctx.target) if ctx.target else None,
            _f1(fs - {ctx.target}, num_truth) if num_truth else None,
            grounded,
        ]
        sem = _avg([float(p) if p is not None else None for p in parts])
        if (ctx.target and ctx.target in fs) or (ctx.ids & fs):
            sem *= 0.8  # penalizare: scurgere tinta / id-uri in features
        return ok, sem
    return "ml_strategy_complex", "Returneaza doar JSON valid. Fara markdown.", prompt, validate, "object"


def t_schema_analysis(ctx: Ctx):
    cols = ctx.cols[:40]
    rows = "\n".join(",".join(r[:40]) for r in ctx.head_rows)
    prompt = (
        f"Analizeaza acest fisier CSV (antet + {len(ctx.head_rows)} randuri):\n{','.join(cols)}\n{rows}\n\n"
        "Returneaza un obiect JSON:\n"
        '{"table_name":"snake_case","id_columns":["..."],"target_column":"...",'
        '"timestamp_columns":["..."],"numeric_columns":["..."],"description":"descriere business"}\n'
        "Reguli:\n- table_name: snake_case, descriptiv, fara extensie\n"
        "- id_columns: coloane cu valori unice (id, transaction_id, etc)\n"
        "- target_column: coloana binara 0/1 sau label pentru ML\n- DOAR JSON valid, fara text"
    )

    def validate(content):
        o = parse_lenient(content, "object")
        if not isinstance(o, dict):
            return False, 0.0
        need = {"table_name", "id_columns", "target_column", "timestamp_columns", "numeric_columns", "description"}
        if not (need <= set(o) and isinstance(o.get("id_columns"), list) and isinstance(o.get("numeric_columns"), list)
                and isinstance(o.get("timestamp_columns"), list)):
            return False, 0.0
        parts = [
            1.0 if re.fullmatch(r"[a-z][a-z0-9_]*", str(o["table_name"])) else 0.0,
            (1.0 if o.get("target_column") == ctx.target else 0.0) if ctx.target else None,
            _f1(set(o["timestamp_columns"]), ctx.timestamps) if ctx.timestamps else None,
            _f1(set(o["id_columns"]), ctx.ids) if ctx.ids else None,
            _f1(set(o["numeric_columns"]), ctx.numeric),
        ]
        return True, _avg(parts)
    return "schema_analysis", "Returneaza doar JSON valid. Fara markdown.", prompt, validate, "object"


def _sentences(t: str) -> int:
    return len([s for s in re.split(r"[.!?]+(?:\s|$)", t.strip()) if s.strip()])


def t_interpret(ctx: Ctx):
    prompt = (
        "Interpreteaza scurt rezultatele acestei analize de date.\n\n"
        f"Analiza: distributia pe '{ctx.truth_notes['group_col']}'" + (f" si rata '{ctx.target}'" if ctx.target else "") + "\n"
        "Context: identifica segmentele relevante\n"
        f"Rezultate: {json.dumps(ctx.interpret_rows, ensure_ascii=False)}\n\n"
        "Ofera o interpretare concisa in 2-3 propozitii in romana: ce arata datele, ce pattern-uri sunt "
        "vizibile, ce actiuni sunt recomandate."
    )

    def validate(content):
        t = content.strip()
        if not t:
            return False, 0.0
        n = _sentences(t)
        tn = normalize_numbers(t)
        mention_label = 1.0 if ctx.interpret_label and ctx.interpret_label in t else 0.0
        mention_num = 1.0 if any(re.search(p, tn) for p in ctx.interpret_patterns) else 0.0
        length_ok = n <= 4 and len(t.split()) <= 110
        return (n <= 4), 0.3 * mention_label + 0.3 * mention_num + 0.4 * length_ok
    return "analysis_interpret", "Esti un analist de date concis. Raspunde in maxim 3 propozitii in romana.", prompt, validate, "text"


def t_dq_report(ctx: Ctx):
    f = ctx.dq_facts
    nulls = "; ".join(f"{c}: {k} valori nule" for c, k in f["null_cols"]) or "nu s-au gasit valori nule"
    prompt = (
        f"Genereaza raportul final de calitate a datelor.\n\nTabel: {ctx.table} ({f['n_rows']} randuri profilate)\n"
        f"CONSTATARI:\n- Randuri duplicate complete: {f['dup_rows']}\n- Valori lipsa: {nulls}\n\n"
        "Structureaza raportul cu: 1) Sumar, 2) Probleme gasite, 3) Actiuni recomandate, 4) Recomandari. "
        "Raspunde concis in romana, maxim 150 de cuvinte."
    )
    must = [str(f["dup_rows"])] + [c for c, _ in f["null_cols"][:1]]

    def validate(content):
        t = content.strip()
        if not t:
            return False, 0.0
        ft = fold(t)
        heads = sum(bool(re.search(p, ft)) for p in (r"sumar", r"probleme", r"actiuni", r"recomand"))
        facts = sum(m in normalize_numbers(t) for m in must) / len(must)
        length_ok = len(t.split()) <= 220
        return heads == 4, 0.5 * heads / 4 + 0.3 * facts + 0.2 * length_ok
    return ("dq_report", "Esti un expert in calitatea datelor. Raspunde concis in romana, structurat pe puncte.",
            prompt, validate, "text")


TASKS = [t_catalog_single, t_catalog_batch, t_dq_rules, t_analysis_proposal,
         t_enrichment, t_ml_strategy, t_schema_analysis, t_interpret, t_dq_report]


# ─────────────────────────────────────────────────────────────────────────────
# Rulare
# ─────────────────────────────────────────────────────────────────────────────

def content_of(resp) -> str:
    c = resp.content if hasattr(resp, "content") else str(resp)
    if isinstance(c, list):
        c = "".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
    return str(c)


def usage_of(resp, prompt_chars: int, out_chars: int):
    u = getattr(resp, "usage_metadata", None) or {}
    return int(u.get("input_tokens") or max(1, prompt_chars // 4)), int(u.get("output_tokens") or max(1, out_chars // 4))


def pct(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def fmt(x, nd=2):
    return "—" if (x is None or (isinstance(x, float) and math.isnan(x))) else f"{x:.{nd}f}"


def call_once(llm, sys_msg, prompt):
    t0 = time.perf_counter()
    resp = llm.invoke([SystemMessage(content=sys_msg), HumanMessage(content=prompt)])
    return resp, (time.perf_counter() - t0) * 1000


def run_benchmark(router, models, tasks, repeats, warmup, sleep_s, max_fail, log):
    raw, cold = [], {}
    for model in models:
        cv = router.cost_vectors[model]
        log(f"\n=== Model: {model} ({cv.tier.value}) ===")
        try:
            llm = router._build_llm(model)
            _, tsys, tprompt, _, _ = tasks[0]()
            _, ms = call_once(llm, tsys, tprompt)          # cold start
            cold[model] = ms
            log(f"  cold start: {ms:.0f} ms")
            for _ in range(max(0, warmup - 1)):
                call_once(llm, tsys, tprompt)
        except Exception as e:
            log(f"  INDISPONIBIL: {type(e).__name__}: {str(e)[:160]} -> model omis")
            continue

        for tfn in tasks:
            task, sys_msg, prompt, validate, kind = tfn()
            profile = router._get_profile(task)
            fails = 0
            for i in range(repeats):
                rec = dict(model=model, tier=cv.tier.value, task=task, run=i + 1, ok=0, error="",
                           latency_ms=float("nan"), tokens_in=0, tokens_out=0,
                           json_strict=0, json_lenient=0, schema_ok=0, semantic=0.0, q_router=0.0,
                           chars_in=len(sys_msg) + len(prompt), chars_out=0)
                try:
                    resp, ms = call_once(llm, sys_msg, prompt)
                    content = content_of(resp)
                    tin, tout = usage_of(resp, len(sys_msg) + len(prompt), len(content))
                    schema_ok, sem = validate(content)
                    OUTPUTS.append(dict(model=model, task=task, run=i + 1, content=content))
                    js = jl = 1 if kind == "text" else None
                    if kind != "text":
                        js = int(parse_strict(content) is not None)
                        jl = int(parse_lenient(content, kind) is not None)
                    rec.update(ok=1, chars_out=len(content), latency_ms=ms, tokens_in=tin, tokens_out=tout, json_strict=js, json_lenient=jl,
                               schema_ok=int(schema_ok), semantic=float(sem),
                               q_router=router._compute_quality(content, task, tout, profile.est_out_tok))
                    fails = 0
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {str(e)[:120]}"
                    fails += 1
                raw.append(rec)
                if sleep_s:
                    time.sleep(sleep_s)
                if fails >= max_fail:
                    log(f"  {task}: {fails} esecuri consecutive -> sar peste restul repetarilor")
                    break
            done = [r for r in raw if r["model"] == model and r["task"] == task and r["ok"]]
            log(f"  {task:<24} ok={len(done)}/{repeats}  "
                f"lat={fmt(statistics.mean([r['latency_ms'] for r in done]) if done else float('nan'), 0)} ms  "
                f"sem={fmt(statistics.mean([r['semantic'] for r in done]) if done else float('nan'))}")
    return raw, cold


# ─────────────────────────────────────────────────────────────────────────────
# Agregare
# ─────────────────────────────────────────────────────────────────────────────

def merge_previous(prev: Path, rerun_models, raw, cold, log):
    """Combina rezultatele noi cu cele dintr-o rulare anterioara; modelele re-rulate le inlocuiesc pe cele vechi."""
    import csv
    ints = ("ok", "json_strict", "json_lenient", "schema_ok", "tokens_in", "tokens_out", "run", "chars_in", "chars_out")
    flts = ("latency_ms", "semantic", "q_router")
    old = []
    with open(prev / "raw_calls.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] in rerun_models:
                continue
            for k in ints:
                r[k] = int(float(r[k])) if r.get(k) not in (None, "") else 0
            for k in flts:
                r[k] = float(r[k]) if r.get(k) not in (None, "") else float("nan")
            old.append(r)
    old_cold = {}
    with open(prev / "summary_model.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] not in rerun_models and r.get("cold_start_ms") not in (None, ""):
                old_cold[r["model"]] = float(r["cold_start_ms"])
    old_out = []
    po = prev / "outputs.jsonl"
    if po.exists():
        for line in po.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                if o["model"] not in rerun_models:
                    old_out.append(o)
    kept = sorted({r["model"] for r in old})
    log(f"Combinat cu {prev}: pastrate {len(old)} apeluri pentru modelele {kept}; re-rulate: {list(rerun_models)}")
    return old + raw, {**old_cold, **cold}, old_out


def summarize(router, raw):
    by = {}
    for r in raw:
        by.setdefault((r["model"], r["task"]), []).append(r)
    rows = []
    for (model, task), rs in by.items():
        cv = router.cost_vectors[model]
        okr = [r for r in rs if r["ok"]]
        lat = [r["latency_ms"] for r in okr]
        tin = statistics.mean([r["tokens_in"] for r in okr]) if okr else 0
        tout = statistics.mean([r["tokens_out"] for r in okr]) if okr else 0
        ml = statistics.mean(lat) if lat else float("nan")
        mean = lambda k: statistics.mean([r[k] for r in okr]) if okr else 0
        rows.append(dict(
            model=model, tier=cv.tier.value, task=task, n=len(rs), n_ok=len(okr), success_rate=len(okr) / len(rs),
            json_strict=mean("json_strict"), json_lenient=mean("json_lenient"), schema_ok=mean("schema_ok"),
            semantic=mean("semantic"), q_router=mean("q_router"),
            lat_mean_ms=ml, lat_std_ms=statistics.pstdev(lat) if lat else float("nan"),
            lat_p50_ms=pct(lat, 0.5), lat_p95_ms=pct(lat, 0.95), tokens_in=tin, tokens_out=tout,
            tokens_per_s=(tout / (ml / 1000)) if lat and ml > 0 else float("nan"),
            cost_usd_per_call=cv.cost_usd(tin, tout, int(round(mean("chars_in"))), int(round(mean("chars_out"))), ml),
            score_S=router._compute_score(cv, router._get_profile(task)),
        ))
    return rows


def summarize_models(rows, cold):
    out = []
    for model in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == model]

        def m(k):
            v = [r[k] for r in rs if not (isinstance(r[k], float) and math.isnan(r[k]))]
            return statistics.mean(v) if v else float("nan")
        out.append(dict(
            model=model, tier=rs[0]["tier"], tasks=len(rs), success_rate=m("success_rate"),
            json_lenient=m("json_lenient"), schema_ok=m("schema_ok"), semantic=m("semantic"), q_router=m("q_router"),
            lat_mean_ms=m("lat_mean_ms"), lat_std_ms=m("lat_std_ms"), lat_p95_ms=m("lat_p95_ms"),
            tokens_per_s=m("tokens_per_s"), cost_usd_per_1000_calls=1000 * m("cost_usd_per_call"),
            cold_start_ms=cold.get(model, float("nan"))))
    return out


def simulate_strategies(router, rows, task_names):
    meas = {(r["model"], r["task"]): r for r in rows}
    models = sorted({r["model"] for r in rows})
    out = []

    def agg(name, picks, extra=None):
        used = [(t, m) for t, m in picks.items() if m and (m, t) in meas]
        miss = [t for t, m in picks.items() if not (m and (m, t) in meas)]
        if not used:
            return
        out.append(dict(
            strategy=name, tasks_covered=len(used), tasks_missing=",".join(miss),
            semantic_mean=statistics.mean([meas[(m, t)]["semantic"] for t, m in used]),
            schema_ok_mean=statistics.mean([meas[(m, t)]["schema_ok"] for t, m in used]),
            latency_total_s=sum(meas[(m, t)]["lat_mean_ms"] + (extra or {}).get(t, 0) for t, m in used) / 1000,
            cost_usd_total=sum(meas[(m, t)]["cost_usd_per_call"] for t, m in used),
            cloud_calls=sum(1 for _, m in used if router.cost_vectors[m].tier == R.ModelTier.CLOUD),
            models_used=",".join(sorted({m for _, m in used}))))

    # STATIC si COST_AWARE; COST_AWARE restrans la modelele masurate
    r_static = R.LLMRouter(strategy=R.RouterStrategy.STATIC, cloud_enabled=router.cloud_enabled)
    agg("STATIC", {t: r_static._route(r_static._get_profile(t)).model_name for t in task_names})
    picks = {}
    for t in task_names:
        prof = router._get_profile(t)
        gmin = R.GAMMA_MIN[prof.precision]
        cand = [m for m in models if router.cost_vectors[m].gamma >= gmin]
        picks[t] = min(cand, key=lambda m: router._compute_score(router.cost_vectors[m], prof)) if cand else None
    agg("COST_AWARE (modele masurate)", picks)

    # CASCADE: S(m,t) crescator; accepta primul cu q_router >= prag
    picks, extra = {}, {}
    for t in task_names:
        prof = router._get_profile(t)
        gmin = R.GAMMA_MIN[prof.precision]
        elig = sorted([m for m in models if router.cost_vectors[m].gamma >= gmin],
                      key=lambda m: router._compute_score(router.cost_vectors[m], prof))
        spent, chosen = 0.0, None
        for m in elig:
            if (m, t) not in meas:
                continue
            chosen = m
            if meas[(m, t)]["q_router"] >= R.CASCADE_QUALITY_THRESHOLD:
                break
            spent += meas[(m, t)]["lat_mean_ms"]
        if chosen:
            extra[t] = spent if meas[(chosen, t)]["q_router"] >= R.CASCADE_QUALITY_THRESHOLD else max(0.0, spent - meas[(chosen, t)]["lat_mean_ms"])
        picks[t] = chosen
    agg("CASCADE (simulat)", picks, extra)

    for m in models:
        agg(f"toate pe {m}", {t: m for t in task_names})
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Raport
# ─────────────────────────────────────────────────────────────────────────────

def md_table(headers, rows):
    s = "| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s + "\n"


def write_markdown(path, meta, ctx, model_rows, mt_rows, sim_rows):
    models = [r["model"] for r in model_rows]
    tasks = sorted({r["task"] for r in mt_rows})
    vm = R.vm_rates()
    vm_note = ("Modelele locale: cost = durata apelului x tariful orar al VM-ului ("
               f"{vm['ocpus']:g} OCPU, {vm['mem_gb']:g} GB RAM"
               + (f", {vm['gpus']:g} GPU" if vm.get("gpus") else "")
               + f": {vm['compute_h']:.4f} USD/ora"
               + (f"; plus stocare {vm['storage_h']:.4f} USD/ora" if vm.get("storage_included") else "; stocarea nu e inclusa")
               + "). Costul VM-ului se plateste oricum cat timp masina ruleaza, deci este un cost alocat, nu marginal."
               if vm["enabled"] else "Modelele locale: cost 0 (tarif VM neconfigurat).")
    md = ["# Rezultate benchmark LLM Router\n\n",
          f"- Data rularii: {meta['when']}\n"
          f"- Set de date: **{ctx.table}** (sursa: {ctx.source}); {ctx.n_rows} randuri profilate, {len(ctx.cols)} coloane; "
          f"exemple in prompt: {ctx.samples_mode}\n"
          f"- Adevar-teren: tinta = {ctx.target or 'nedetectata'}; id-uri = {sorted(ctx.ids) or 'niciunul'}; "
          f"timestamp = {sorted(ctx.timestamps) or 'niciunul'}; tipuri semantice = {ctx.sem_source}\n"
          f"- Repetari per (model, sarcina): {meta['repeats']}; warmup: {meta['warmup']}; regiune OCI: {meta['region']}\n"
          "- Abaterea standard este populationala (impartire la N). Costul = tarif Oracle (lista de preturi OCI, "
          "inferenta on-demand) aplicat consumului masurat: per 1M tokeni (intrare/iesire separat) sau, la modelele "
          "taxate per 10.000 de tranzactii (1 tranzactie = 1 caracter), pe caracterele reale din prompt + raspuns. "
          "Modelele fara tarif configurat folosesc o valoare implicita (epsilon) si NU sunt comparabile. "
          + vm_note + "\n\n"]
    md.append(f"## Tabelul 1. Rezultate agregate per model (media celor {len(tasks)} sarcini)\n\n")
    md.append(md_table(
        ["Model", "Tier", "Succes", "JSON lenient", "Schema OK", "Scor semantic", "Q(r) router", "Latenta medie (ms)",
         "STDEV (ms)", "p95 (ms)", "tok/s", "USD/1000 apeluri", "Cold start (ms)"],
        [[r["model"], r["tier"], fmt(r["success_rate"]), fmt(r["json_lenient"]), fmt(r["schema_ok"]), fmt(r["semantic"]),
          fmt(r["q_router"]), fmt(r["lat_mean_ms"], 0), fmt(r["lat_std_ms"], 0), fmt(r["lat_p95_ms"], 0),
          fmt(r["tokens_per_s"], 1), fmt(r["cost_usd_per_1000_calls"], 3), fmt(r["cold_start_ms"], 0)] for r in model_rows]))
    idx = {(r["model"], r["task"]): r for r in mt_rows}
    for title, key, nd in (("Tabelul 2. Scor semantic per sarcina si model [0-1]", "semantic", 2),
                           ("Tabelul 3. Validitate structurala (schema asteptata de agent) [0-1]", "schema_ok", 2),
                           ("Tabelul 4. Latenta medie per sarcina si model (ms)", "lat_mean_ms", 0)):
        md.append(f"## {title}\n\n")
        md.append(md_table(["Sarcina"] + models,
                           [[t] + [fmt(idx[(m, t)][key], nd) if (m, t) in idx else "—" for m in models] for t in tasks]))
    md.append("## Tabelul 5. Simularea strategiilor de routing pe datele masurate\n\n")
    md.append("Pentru fiecare strategie se alege modelul pe sarcina, apoi se insumeaza valorile masurate (latenta, cost) "
              "si se mediaza calitatea. CASCADE include latenta incercarilor esuate sub prag.\n\n")
    md.append(md_table(
        ["Strategie", "Sarcini", "Scor semantic", "Schema OK", "Latenta totala (s)", "Cost total (USD)", "Apeluri cloud", "Modele folosite"],
        [[r["strategy"], r["tasks_covered"], fmt(r["semantic_mean"]), fmt(r["schema_ok_mean"]), fmt(r["latency_total_s"], 1),
          fmt(r["cost_usd_total"], 4), r["cloud_calls"], r["models_used"]] for r in sim_rows]))
    md.append("ADAPTIVE nu este simulata aici: necesita invatare online (EMA) pe apeluri reale; rezultatele ei se obtin "
              "rulandu-i pe agenti si interogand `llm_router_calls`.\n")
    path.write_text("".join(md), encoding="utf-8")


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["synthetic", "bronze", "csv"])
    ap.add_argument("--table", help="numele tabelei din Bronze (director sub BRONZE_PATH)")
    ap.add_argument("--bronze-path", help="suprascrie BRONZE_PATH")
    ap.add_argument("--csv", help="cale CSV pentru --source csv")
    ap.add_argument("--reader", choices=["spark", "deltars"], default="spark", help="cum se citeste Bronze (implicit Spark)")
    ap.add_argument("--spark-factory", help="optional: pachet.modul:functie care intoarce un SparkSession (altfel se creeaza unul)")
    ap.add_argument("--spark-memory", default="2g", help="spark.driver.memory pentru sesiunea de profilare")
    ap.add_argument("--max-rows", type=int, default=100000, help="randuri citite pentru profilare")
    ap.add_argument("--samples", choices=["real", "masked", "none"], default="real")
    ap.add_argument("--ground-truth", help="JSON cu etichete manuale (tinta, ids, timestamps, semantic_types)")
    ap.add_argument("--models", help="lista separata prin virgula; implicit: model local fast + modelele OCI")
    ap.add_argument("--include-heavy", action="store_true", help="include si modelul local heavy (ex. llama3.3)")
    ap.add_argument("--merge-from", help="director de rezultate anterior: se pastreaza rezultatele modelelor care NU "
                    "sunt rulate acum (ex. re-rulezi doar --models google.gemini-2.5-flash,google.gemini-2.5-pro)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--tasks", help="subset de sarcini, separate prin virgula")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--max-fail", type=int, default=2)
    ap.add_argument("--out", help="director de iesire")
    args = ap.parse_args()
    args.source = args.source or ("bronze" if args.table else "synthetic")

    # ── date
    if args.source == "synthetic":
        ctx = synthetic_ctx()
        if args.samples != "real":
            print("(--samples ignorat pe schema sintetica)")
    else:
        if args.source == "bronze" and not args.table:
            sys.exit("--source bronze necesita --table")
        if args.source == "csv" and not args.csv:
            sys.exit("--source csv necesita --csv")
        df, name, src = load_dataframe(args)
        truth = json.loads(Path(args.ground_truth).read_text(encoding="utf-8")) if args.ground_truth else None
        ctx = build_ctx_from_df(df, name, src, args.samples, truth)
        if len(ctx.cols) < 3:
            sys.exit("Tabela are prea putine coloane pentru benchmark.")

    # ── modele
    router = R.LLMRouter(strategy=R.RouterStrategy.STATIC)
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        models = [R.OLLAMA_MODEL_FAST] + sorted(R.OCI_MODEL_IDS if router.cloud_enabled else [])
        if args.include_heavy:
            models.insert(1, R.OLLAMA_MODEL_HEAVY)
    unknown = [m for m in models if m not in router.cost_vectors]
    if unknown:
        sys.exit(f"Modele necunoscute routerului: {unknown}\nDisponibile: {sorted(router.cost_vectors)}")
    cloud = [m for m in models if router.cost_vectors[m].tier == R.ModelTier.CLOUD]
    if cloud and not router.cloud_enabled:
        sys.exit(f"Modele cloud selectate ({cloud}) dar cloud dezactivat: verifica ROUTER_CLOUD_ENABLED / OCI_COMPARTMENT_ID in .env")

    tasks = [(lambda f=f: f(ctx)) for f in TASKS]
    if args.tasks:
        want = set(args.tasks.split(","))
        tasks = [t for t in tasks if t()[0] in want]
    out_dir = Path(args.out or ROOT / "results" / f"benchmark_{datetime.now():%Y%m%d_%H%M}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "run.log", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")

    log(f"Set de date: {ctx.table} ({ctx.source}), {ctx.n_rows} randuri, {len(ctx.cols)} coloane, exemple={ctx.samples_mode}")
    log(f"Adevar-teren: tinta={ctx.target} ids={sorted(ctx.ids)} timestamp={sorted(ctx.timestamps)} "
        f"numerice={len(ctx.truth_notes['numeric_truth'])} semantic={ctx.sem_source}")
    log(f"Modele: {models}\nSarcini: {[t()[0] for t in tasks]}\nRepetari: {args.repeats}\nDirector: {out_dir}")

    raw, cold = run_benchmark(router, models, tasks, args.repeats, args.warmup, args.sleep, args.max_fail, log)
    if not raw:
        sys.exit("Niciun apel reusit. Verifica Ollama / configurarea OCI.")

    prev_outputs = []
    if args.merge_from:
        raw, cold, prev_outputs = merge_previous(Path(args.merge_from), models, raw, cold, log)
    mt_rows = summarize(router, raw)
    model_rows = summarize_models(mt_rows, cold)
    sim_rows = simulate_strategies(router, mt_rows, [t()[0] for t in tasks])

    write_csv(out_dir / "raw_calls.csv", raw)
    with open(out_dir / "outputs.jsonl", "w", encoding="utf-8") as fo:
        for o in prev_outputs + OUTPUTS:
            fo.write(json.dumps(o, ensure_ascii=False) + "\n")
    write_csv(out_dir / "summary_model_task.csv", mt_rows)
    write_csv(out_dir / "summary_model.csv", model_rows)
    write_csv(out_dir / "strategy_simulation.csv", sim_rows)
    profile = {"table": ctx.table, "source": ctx.source, "n_rows": ctx.n_rows, "samples_mode": ctx.samples_mode,
               "columns": {c: {"dtype": ctx.dtype[c], **ctx.stats[c]} for c in ctx.cols},
               "target": ctx.target, "ids": sorted(ctx.ids), "timestamps": sorted(ctx.timestamps),
               "semantic_source": ctx.sem_source, "semantic_expected": {c: sorted(v) for c, v in ctx.sem_types.items()},
               "numeric_truth": ctx.truth_notes["numeric_truth"], "group_col": ctx.truth_notes["group_col"]}
    (out_dir / "dataset_profile.json").write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(out_dir / "summary.md",
                   dict(when=f"{datetime.now():%Y-%m-%d %H:%M}", repeats=args.repeats, warmup=args.warmup, region=R.OCI_GENAI_REGION),
                   ctx, model_rows, mt_rows, sim_rows)
    log(f"\nGata. Rezultate in {out_dir}\n  summary.md  summary_model.csv  summary_model_task.csv  "
        "strategy_simulation.csv  dataset_profile.json  raw_calls.csv")
    log_f.close()


if __name__ == "__main__":
    main()
