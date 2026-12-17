"""
src/agent/llm_router.py
LakeRoute (LLM Router Agent) — Mecanism de Routing Adaptiv pentru Optimizarea Costurilor LLM
in contextul Autonomous Lakehouse.

Implementeaza 4 strategii de routing (Capitol 10 din teza):
  - STATIC:     lookup direct in Routing Table O(1)
  - COST_AWARE: minimizeaza scorul compozit S(m,t)
  - CASCADE:    escaladare progresiva cu evaluare calitate
  - ADAPTIVE:   actualizeaza CV(m) prin EMA din observatii reale

Utilizare rapida:
    from src.agent.llm_router import get_router, RouterStrategy

    router = get_router(strategy=RouterStrategy.COST_AWARE)
    llm, decision = router.get_llm_for_task("catalog_batch")
    result = llm.invoke([...])
    router.record_result(decision, result.content, tokens_in_real=350)
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env")

from langchain_ollama import ChatOllama
from langchain_core.language_models.chat_models import BaseChatModel
from loguru import logger

# ─────────────────────────────────────────────────────────────────────────────
# Configurare din .env
# ─────────────────────────────────────────────────────────────────────────────

OLLAMA_BASE_URL    = os.getenv("OLLAMA_BASE_URL",    "http://localhost:11434")
OLLAMA_MODEL_FAST  = os.getenv("ROUTER_MODEL_FAST",  "llama3.1")
OLLAMA_MODEL_HEAVY = os.getenv("ROUTER_MODEL_HEAVY", "llama3.3")
ROUTER_STRATEGY    = os.getenv("ROUTER_STRATEGY",    "STATIC")

# Cloud: dezactivat implicit. Se activeaza DOAR cu ROUTER_CLOUD_ENABLED=true
# si o cheie API valida (ANTHROPIC_API_KEY si/sau OPENAI_API_KEY).
ROUTER_CLOUD_ENABLED = os.getenv("ROUTER_CLOUD_ENABLED", "false").strip().lower() == "true"
# Furnizor cloud pentru CLOUD_MODEL_FAST / CLOUD_MODEL_HEAVY: anthropic | openai | oci
CLOUD_PROVIDER     = os.getenv("ROUTER_CLOUD_PROVIDER", "anthropic").strip().lower()
# ID-urile exacte din API (verifica lista curenta de modele a furnizorului)
_DEF_FAST, _DEF_HEAVY = (
    ("meta.llama-3.3-70b-instruct", "meta.llama-3.3-70b-instruct")
    if CLOUD_PROVIDER == "oci" else
    ("claude-haiku-4-5-20251001", "claude-sonnet-5-5")
)
CLOUD_MODEL_FAST   = os.getenv("ROUTER_CLOUD_MODEL_FAST",  _DEF_FAST)
CLOUD_MODEL_HEAVY  = os.getenv("ROUTER_CLOUD_MODEL_HEAVY", _DEF_HEAVY)

# ── OCI Generative AI ────────────────────────────────────────────────────────
# ROUTER_OCI_MODELS: lista (separata prin virgula) de model_id-uri OCI de testat,
# ex: meta.llama-3.3-70b-instruct,cohere.command-a-03-2025,openai.gpt-oss-120b
OCI_COMPARTMENT_ID = os.getenv("OCI_COMPARTMENT_ID", "")
OCI_GENAI_REGION   = os.getenv("OCI_GENAI_REGION",   "eu-frankfurt-1")
OCI_GENAI_ENDPOINT = os.getenv(
    "OCI_GENAI_ENDPOINT",
    f"https://inference.generativeai.{OCI_GENAI_REGION}.oci.oraclecloud.com",
)
# Regiune per model (ex. Grok exista on-demand doar in regiuni US):
# OCI_MODEL_REGIONS=xai.grok-4=us-chicago-1,google.gemini-2.5-flash=us-ashburn-1
OCI_MODEL_REGIONS: dict[str, str] = {
    k.strip(): v.strip()
    for k, _, v in (p.partition("=") for p in os.getenv("OCI_MODEL_REGIONS", "").split(",") if "=" in p)
}
OCI_AUTH_TYPE      = os.getenv("OCI_AUTH_TYPE",    "INSTANCE_PRINCIPAL")  # sau API_KEY
OCI_AUTH_PROFILE   = os.getenv("OCI_AUTH_PROFILE", "DEFAULT")             # doar pt API_KEY
OCI_MAX_TOKENS     = int(os.getenv("OCI_MAX_TOKENS", "2048"))
# Limita de tokeni per model (modelele cu "thinking", ex. Gemini 2.5, consuma din max_tokens si pot returna
# raspuns gol/trunchiat la 2048): OCI_MODEL_MAX_TOKENS=google.gemini-2.5-flash=8192,xai.grok-4.7=4096
OCI_MODEL_MAX_TOKENS: dict[str, int] = {
    k.strip(): int(v)
    for k, _, v in (p.partition("=") for p in os.getenv("OCI_MODEL_MAX_TOKENS", "").split(",") if "=" in p)
}

def oci_max_tokens(model_name: str) -> int:
    if model_name in OCI_MODEL_MAX_TOKENS:
        return OCI_MODEL_MAX_TOKENS[model_name]
    return max(OCI_MAX_TOKENS, 8192) if "gemini-2.5" in model_name else OCI_MAX_TOKENS
OCI_DEFAULT_GAMMA  = float(os.getenv("ROUTER_OCI_DEFAULT_QUALITY", "0.85"))
OCI_MODEL_IDS: set[str] = {
    m.strip() for m in os.getenv("ROUTER_OCI_MODELS", "").split(",") if m.strip()
}
if CLOUD_PROVIDER == "oci":
    OCI_MODEL_IDS |= {CLOUD_MODEL_FAST, CLOUD_MODEL_HEAVY}
ROUTER_DB_PATH     = os.getenv("MONITORING_DB_PATH", "./data/monitoring.db")

# Ponderi formula S(m,t)
W_COMPUTE = float(os.getenv("ROUTER_WEIGHT_COMPUTE", "0.30"))
W_LATENCY = float(os.getenv("ROUTER_WEIGHT_LATENCY", "0.20"))
W_QUALITY = float(os.getenv("ROUTER_WEIGHT_QUALITY", "0.35"))
W_API     = float(os.getenv("ROUTER_WEIGHT_API",     "0.15"))

# Parametri strategii
CASCADE_QUALITY_THRESHOLD = float(os.getenv("ROUTER_CASCADE_THRESHOLD", "0.80"))
ETA                       = float(os.getenv("ROUTER_ETA",               "0.30"))
ADAPTIVE_UPDATE_INTERVAL  = int(os.getenv("ROUTER_ADAPTIVE_INTERVAL",   "20"))


# ─────────────────────────────────────────────────────────────────────────────
# Enumeratii
# ─────────────────────────────────────────────────────────────────────────────

class ModelTier(str, Enum):
    LOCAL_FAST  = "LOCAL_FAST"
    LOCAL_HEAVY = "LOCAL_HEAVY"
    CLOUD       = "CLOUD"

class RouterStrategy(str, Enum):
    STATIC     = "STATIC"
    COST_AWARE = "COST_AWARE"
    CASCADE    = "CASCADE"
    ADAPTIVE   = "ADAPTIVE"

class PrecisionLevel(str, Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"

class LatencyLevel(str, Enum):
    BATCH       = "batch"
    INTERACTIVE = "interactive"
    REALTIME    = "realtime"


# ─────────────────────────────────────────────────────────────────────────────
# Tipuri de date
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TaskProfile:
    """Profilul attr(t) al unei sarcini — Ecuatia 10.2"""
    task_type:   str
    complexity:  float           # c(t) ∈ [0, 10]
    precision:   PrecisionLevel  # p(t)
    latency:     LatencyLevel    # l(t)
    est_in_tok:  int             # n_in estimat
    est_out_tok: int             # n_out estimat
    json_output: bool
    description: str = ""


# ── Cost modele locale (VM OCI): cost = durata apelului x tariful orar al masinii ──────────────────
# Se activeaza daca ROUTER_VM_OCPUS este setat in .env. Valorile implicite sunt tarifele OCI E5 Standard (pay-as-you-go).
#   ROUTER_VM_OCPUS=4  ROUTER_VM_MEM_GB=64  ROUTER_VM_OCPU_USD_H=0.03  ROUTER_VM_MEM_USD_GB_H=0.002
#   GPU (optional): ROUTER_VM_GPUS=1  ROUTER_VM_GPU_USD_H=<USD per GPU-hour>  (pune OCPUS/MEM la 0 daca pretul GPU le include)
#   ROUTER_VM_STORAGE_GB=2048  ROUTER_VM_STORAGE_USD_GB_MONTH=0.0255  ROUTER_VM_INCLUDE_STORAGE=false
def vm_rates() -> dict:
    """Tarife orare ale VM-ului pe care ruleaza Ollama (USD/ora); toate 0 daca nu e configurat."""
    if "ROUTER_VM_OCPUS" not in os.environ:
        return {"enabled": False, "compute_h": 0.0, "storage_h": 0.0, "total_h": 0.0}
    ocpus = float(os.getenv("ROUTER_VM_OCPUS", "0"))
    mem   = float(os.getenv("ROUTER_VM_MEM_GB", "0"))
    gpus  = float(os.getenv("ROUTER_VM_GPUS", "0"))
    compute_h = (ocpus * float(os.getenv("ROUTER_VM_OCPU_USD_H", "0.03"))
                 + mem * float(os.getenv("ROUTER_VM_MEM_USD_GB_H", "0.002"))
                 + gpus * float(os.getenv("ROUTER_VM_GPU_USD_H", "0")))
    storage_h = (float(os.getenv("ROUTER_VM_STORAGE_GB", "0"))
                 * float(os.getenv("ROUTER_VM_STORAGE_USD_GB_MONTH", "0.0255")) / 730.0)
    incl = os.getenv("ROUTER_VM_INCLUDE_STORAGE", "false").lower() in ("1", "true", "yes")
    return {"enabled": True, "compute_h": compute_h, "storage_h": storage_h,
            "total_h": compute_h + (storage_h if incl else 0.0), "storage_included": incl,
            "ocpus": ocpus, "mem_gb": mem, "gpus": gpus}


CHARS_PER_TOKEN = float(os.getenv("ROUTER_CHARS_PER_TOKEN", "4"))   # conversie aproximativa token <-> caractere


@dataclass
class CostVector:
    """Vectorul de costuri CV(m) — Ecuatia 10.3"""
    model_name: str
    tier:       ModelTier
    alpha:      float = 1.0    # cost computational relativ
    beta:       float = 1.0    # factor latenta relativ
    gamma:      float = 0.70   # factor calitate [0,1]
    delta:      float = 1.0    # consum RAM relativ
    epsilon:    float = 0.0    # USD per 1000 tokeni (medie in/out; folosit daca nu sunt setate preturile separate)
    price_in:   float = 0.0    # USD per 1.000.000 tokeni de intrare (optional, din .env)
    price_out:  float = 0.0    # USD per 1.000.000 tokeni de iesire (optional, din .env)
    price_10k_chars: float = 0.0   # USD per 10.000 "transactions" (= caractere prompt+raspuns), model Oracle "Large Meta/Cohere"

    def __post_init__(self):
        # Suprascrierea din .env: ROUTER_COST_LLAMA31_COMPUTE=1.5
        key = (self.model_name.upper()
               .replace(".", "").replace(":", "_").replace("-", "_"))
        self.alpha   = float(os.getenv(f"ROUTER_COST_{key}_COMPUTE",  str(self.alpha)))
        self.beta    = float(os.getenv(f"ROUTER_COST_{key}_LATENCY",  str(self.beta)))
        self.gamma   = float(os.getenv(f"ROUTER_COST_{key}_QUALITY",  str(self.gamma)))
        self.delta   = float(os.getenv(f"ROUTER_COST_{key}_MEMORY",   str(self.delta)))
        self.epsilon = float(os.getenv(f"ROUTER_COST_{key}_API_USD",  str(self.epsilon)))
        # Preturi separate in/out, USD per 1M tokeni: ROUTER_COST_<KEY>_IN_USD / _OUT_USD
        self.price_in  = float(os.getenv(f"ROUTER_COST_{key}_IN_USD",  str(self.price_in)))
        self.price_out = float(os.getenv(f"ROUTER_COST_{key}_OUT_USD", str(self.price_out)))
        self.price_10k_chars = float(os.getenv(f"ROUTER_COST_{key}_CHAR_USD_PER_10K", str(self.price_10k_chars)))
        if f"ROUTER_COST_{key}_API_USD" not in os.environ:
            if self.price_in or self.price_out:
                self.epsilon = (self.price_in + self.price_out) / 2 / 1000   # echivalent USD/1000 tokeni (pt. scorul S)
            elif self.price_10k_chars:
                self.epsilon = self.price_10k_chars * CHARS_PER_TOKEN / 10   # echivalent USD/1000 tokeni

    def cost_usd(self, tokens_in: int, tokens_out: int,
                 chars_in: int | None = None, chars_out: int | None = None,
                 latency_ms: float | None = None) -> float:
        """Costul unui apel in USD.
        - pret per 10.000 caractere (OCI Large Meta/Cohere): foloseste caracterele reale daca sunt date,
          altfel tokeni * CHARS_PER_TOKEN;
        - preturi separate in/out per 1M tokeni, daca sunt setate;
        - modele locale: durata apelului x tariful orar al VM-ului (vm_rates), daca e configurat;
        - altfel epsilon * (in+out)/1000."""
        if self.tier in (ModelTier.LOCAL_FAST, ModelTier.LOCAL_HEAVY):
            rate = vm_rates()["total_h"]
            if rate and latency_ms:
                return latency_ms / 3_600_000.0 * rate
        if self.price_10k_chars:
            chars = ((chars_in + chars_out) if chars_in is not None and chars_out is not None
                     else (tokens_in + tokens_out) * CHARS_PER_TOKEN)
            return chars / 10_000 * self.price_10k_chars
        if self.price_in or self.price_out:
            return (tokens_in * self.price_in + tokens_out * self.price_out) / 1_000_000
        return self.epsilon * (tokens_in + tokens_out) / 1000


@dataclass
class RouterDecision:
    """Decizia de routing pentru un apel LLM"""
    task_type:   str
    model_name:  str
    tier:        ModelTier
    strategy:    RouterStrategy
    cost_score:  float
    rationale:   str
    est_in_tok:  int
    est_out_tok: int
    timestamp:   str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class CallRecord:
    """Inregistrare apel real — pentru strategia ADAPTIVE"""
    task_type:     str
    model_name:    str
    tier:          str
    strategy:      str
    tokens_in:     int
    tokens_out:    int
    latency_ms:    float
    quality_score: float
    cost_usd:      float
    json_valid:    bool
    timestamp:     str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ─────────────────────────────────────────────────────────────────────────────
# ROUTING TABLE — Taxonomia T (Tabelul 10.1)
# ─────────────────────────────────────────────────────────────────────────────

ROUTING_TABLE: dict[str, TaskProfile] = {
    # Catalogare metadate
    "catalog_column_simple": TaskProfile(
        task_type="catalog_column_simple",
        complexity=2.0, precision=PrecisionLevel.MEDIUM,
        latency=LatencyLevel.BATCH, est_in_tok=150, est_out_tok=80,
        json_output=True,
        description="Descriere business pentru 1 coloana, JSON simplu",
    ),
    "catalog_batch": TaskProfile(
        task_type="catalog_batch",
        complexity=4.0, precision=PrecisionLevel.MEDIUM,
        latency=LatencyLevel.BATCH, est_in_tok=600, est_out_tok=400,
        json_output=True,
        description="Imbogatire metadate pentru 6-8 coloane, JSON array",
    ),
    "catalog_full_table": TaskProfile(
        task_type="catalog_full_table",
        complexity=6.0, precision=PrecisionLevel.HIGH,
        latency=LatencyLevel.BATCH, est_in_tok=2000, est_out_tok=1500,
        json_output=True,
        description="Catalogare completa 20+ coloane, context lung",
    ),
    # Calitate date
    "dq_profile_simple": TaskProfile(
        task_type="dq_profile_simple",
        complexity=2.0, precision=PrecisionLevel.LOW,
        latency=LatencyLevel.BATCH, est_in_tok=200, est_out_tok=100,
        json_output=False,
        description="Rezumat statistici calitate, fara rationament complex",
    ),
    "dq_rules_proposal": TaskProfile(
        task_type="dq_rules_proposal",
        complexity=4.0, precision=PrecisionLevel.MEDIUM,
        latency=LatencyLevel.BATCH, est_in_tok=800, est_out_tok=400,
        json_output=True,
        description="Reguli de validare propuse pe baza profilului, JSON array",
    ),
    "dq_report": TaskProfile(
        task_type="dq_report",
        complexity=3.0, precision=PrecisionLevel.MEDIUM,
        latency=LatencyLevel.BATCH, est_in_tok=700, est_out_tok=500,
        json_output=False,
        description="Raport final DQ structurat, text liber",
    ),
    "dq_anomaly_detect": TaskProfile(
        task_type="dq_anomaly_detect",
        complexity=7.0, precision=PrecisionLevel.HIGH,
        latency=LatencyLevel.INTERACTIVE, est_in_tok=800, est_out_tok=300,
        json_output=True,
        description="Detectie pattern-uri anomalii, rationament necesar",
    ),
    "dq_critical_fix": TaskProfile(
        task_type="dq_critical_fix",
        complexity=9.0, precision=PrecisionLevel.CRITICAL,
        latency=LatencyLevel.INTERACTIVE, est_in_tok=1500, est_out_tok=500,
        json_output=True,
        description="Decizie corectie cu impact mare, precizie maxima",
    ),
    # Configurare pipeline
    "schema_analysis": TaskProfile(
        task_type="schema_analysis",
        complexity=3.0, precision=PrecisionLevel.MEDIUM,
        latency=LatencyLevel.BATCH, est_in_tok=400, est_out_tok=200,
        json_output=True,
        description="Analiza structura fisier CSV/Parquet, JSON config",
    ),
    "pipeline_strategy": TaskProfile(
        task_type="pipeline_strategy",
        complexity=7.0, precision=PrecisionLevel.HIGH,
        latency=LatencyLevel.BATCH, est_in_tok=1200, est_out_tok=600,
        json_output=True,
        description="Decidere pipeline Bronze->Silver->Gold",
    ),
    "enrichment_proposal": TaskProfile(
        task_type="enrichment_proposal",
        complexity=6.0, precision=PrecisionLevel.HIGH,
        latency=LatencyLevel.INTERACTIVE, est_in_tok=800, est_out_tok=400,
        json_output=True,
        description="Propunere imbogatiri Gold, intelegere semantica",
    ),
    # ML si analiza
    "ml_strategy_simple": TaskProfile(
        task_type="ml_strategy_simple",
        complexity=4.0, precision=PrecisionLevel.MEDIUM,
        latency=LatencyLevel.INTERACTIVE, est_in_tok=500, est_out_tok=250,
        json_output=True,
        description="Strategie ML pentru schema mica, JSON config simplu",
    ),
    "ml_strategy_complex": TaskProfile(
        task_type="ml_strategy_complex",
        complexity=8.0, precision=PrecisionLevel.HIGH,
        latency=LatencyLevel.INTERACTIVE, est_in_tok=2500, est_out_tok=800,
        json_output=True,
        description="Strategie ML schema larga, dezechilibru clase",
    ),
    "automl_report": TaskProfile(
        task_type="automl_report",
        complexity=3.0, precision=PrecisionLevel.MEDIUM,
        latency=LatencyLevel.BATCH, est_in_tok=600, est_out_tok=400,
        json_output=False,
        description="Raport AutoML text liber",
    ),
    # Analiza date Gold (analysis_agent)
    "analysis_proposal": TaskProfile(
        task_type="analysis_proposal",
        complexity=5.0, precision=PrecisionLevel.MEDIUM,
        latency=LatencyLevel.INTERACTIVE, est_in_tok=1200, est_out_tok=900,
        json_output=True,
        description="Propunere 5-8 analize pe schema Gold, JSON array",
    ),
    "analysis_interpret": TaskProfile(
        task_type="analysis_interpret",
        complexity=3.0, precision=PrecisionLevel.LOW,
        latency=LatencyLevel.INTERACTIVE, est_in_tok=500, est_out_tok=150,
        json_output=False,
        description="Interpretare scurta a rezultatului unei analize",
    ),
    # Monitorizare
    "kpi_summary": TaskProfile(
        task_type="kpi_summary",
        complexity=2.0, precision=PrecisionLevel.LOW,
        latency=LatencyLevel.REALTIME, est_in_tok=300, est_out_tok=150,
        json_output=False,
        description="Rezumat KPI-uri sistem, raspuns rapid",
    ),
    "anomaly_diagnosis": TaskProfile(
        task_type="anomaly_diagnosis",
        complexity=8.0, precision=PrecisionLevel.HIGH,
        latency=LatencyLevel.INTERACTIVE, est_in_tok=1000, est_out_tok=500,
        json_output=False,
        description="Diagnoza anomalie complexa, rationament multi-pas",
    ),
    "incident_critical": TaskProfile(
        task_type="incident_critical",
        complexity=10.0, precision=PrecisionLevel.CRITICAL,
        latency=LatencyLevel.REALTIME, est_in_tok=2000, est_out_tok=800,
        json_output=False,
        description="Incident productie critic, precizie si viteza maxima",
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# COST VECTORS — CV(m) (Tabelul 10.2)
# ─────────────────────────────────────────────────────────────────────────────

COST_VECTORS: dict[str, CostVector] = {
    OLLAMA_MODEL_FAST: CostVector(
        model_name=OLLAMA_MODEL_FAST, tier=ModelTier.LOCAL_FAST,
        alpha=1.0, beta=1.0, gamma=0.70, delta=1.0, epsilon=0.0,
    ),
    OLLAMA_MODEL_HEAVY: CostVector(
        model_name=OLLAMA_MODEL_HEAVY, tier=ModelTier.LOCAL_HEAVY,
        alpha=8.5, beta=8.5, gamma=0.90, delta=5.0, epsilon=0.0,
    ),
    # epsilon = USD per 1000 tokeni (valoare medie in/out, aproximativa).
    # Verifica tarifele curente si suprascrie cu ROUTER_COST_<MODEL>_API_USD.
    CLOUD_MODEL_FAST: CostVector(
        model_name=CLOUD_MODEL_FAST, tier=ModelTier.CLOUD,
        alpha=0.05, beta=1.5, gamma=0.85, delta=0.0, epsilon=0.002,
    ),
    CLOUD_MODEL_HEAVY: CostVector(
        model_name=CLOUD_MODEL_HEAVY, tier=ModelTier.CLOUD,
        alpha=0.10, beta=2.0, gamma=0.98, delta=0.0, epsilon=0.006,
    ),
    "gpt-4o-mini": CostVector(
        model_name="gpt-4o-mini", tier=ModelTier.CLOUD,
        alpha=0.05, beta=1.5, gamma=0.82, delta=0.0, epsilon=0.0004,
    ),
    "gpt-4o": CostVector(
        model_name="gpt-4o", tier=ModelTier.CLOUD,
        alpha=0.10, beta=2.0, gamma=0.95, delta=0.0, epsilon=0.005,
    ),
}

# Modele OCI GenAI: vector implicit, ajustabil cu ROUTER_COST_<MODEL>_QUALITY etc.
# (cheia = nume model MAJUSCULE, fara ".", cu "-" si ":" -> "_",
#  ex: meta.llama-3.3-70b-instruct -> METALLAMA_33_70B_INSTRUCT)
for _mid in OCI_MODEL_IDS:
    COST_VECTORS.setdefault(_mid, CostVector(
        model_name=_mid, tier=ModelTier.CLOUD,
        alpha=0.05, beta=1.5, gamma=OCI_DEFAULT_GAMMA, delta=0.0, epsilon=0.002,
    ))

# γ_min per nivel de precizie — Ecuatia 10.5
GAMMA_MIN: dict[PrecisionLevel, float] = {
    PrecisionLevel.LOW:      0.60,
    PrecisionLevel.MEDIUM:   0.70,
    PrecisionLevel.HIGH:     0.85,
    PrecisionLevel.CRITICAL: 0.95,
}

# Factori λ latenta — Ecuatia 10.9
LAMBDA: dict[LatencyLevel, float] = {
    LatencyLevel.BATCH:       0.5,
    LatencyLevel.INTERACTIVE: 1.0,
    LatencyLevel.REALTIME:    2.0,
}

# Factori π precizie — Ecuatia 10.10
PI: dict[PrecisionLevel, float] = {
    PrecisionLevel.LOW:      0.5,
    PrecisionLevel.MEDIUM:   1.0,
    PrecisionLevel.HIGH:     1.5,
    PrecisionLevel.CRITICAL: 2.5,
}

# Routing static derivat din masuratori (benchmark 20.10.2026, VM.GPU.A10.1 + OCI GenAI; capitolul 10, sectiunea 10.9).
# Regula: pentru fiecare sarcina evaluata, modelul cel mai ieftin cu scor semantic >= 0.95 si schema respectata;
# daca niciun model nu atinge pragul (schema_analysis), modelul cu cel mai mare scor semantic (la egalitate, cel mai ieftin).
# Sarcinile neevaluate folosesc STATIC_DEFAULT_MODEL (implicit gpt-oss-120b, cel mai bun raport masurat).
# Atentie: maparea e calibrata pe aceleasi masuratori pe care e evaluata (5 repetari, un singur set de date).
_M_GPT_OSS = "openai.gpt-oss-120b"
_M_LLAMA33 = "meta.llama-3.3-70b-instruct"
_M_COHERE  = "cohere.command-a-03-2025"
STATIC_DEFAULT_MODEL = os.getenv("ROUTER_STATIC_DEFAULT", _M_GPT_OSS)

STATIC_ROUTING: dict[str, str] = {
    # --- sarcini evaluate (masurate) ---
    "catalog_column_simple":  _M_LLAMA33,
    "catalog_batch":          _M_LLAMA33,
    "dq_rules_proposal":      _M_LLAMA33,
    "analysis_proposal":      _M_COHERE,
    "enrichment_proposal":    _M_LLAMA33,
    "ml_strategy_complex":    OLLAMA_MODEL_FAST,
    "schema_analysis":        _M_GPT_OSS,
    "analysis_interpret":     _M_GPT_OSS,
    "dq_report":              _M_GPT_OSS,
}
# --- sarcini neevaluate: valoare implicita explicita ---
for _t in ("catalog_full_table", "dq_profile_simple", "dq_anomaly_detect", "dq_critical_fix", "pipeline_strategy",
           "ml_strategy_simple", "automl_report", "kpi_summary", "anomaly_diagnosis", "incident_critical"):
    STATIC_ROUTING.setdefault(_t, STATIC_DEFAULT_MODEL)


# ─────────────────────────────────────────────────────────────────────────────
# LLM ROUTER
# ─────────────────────────────────────────────────────────────────────────────

class LLMRouter:
    """
    LakeRoute — mecanism de routing adaptiv pentru LLM (in articol: LakeRoute; in teza: MRA-LLM).

    Selecteaza dinamic modelul LLM optim pentru fiecare tip de sarcina
    din Autonomous Lakehouse, minimizand costul compozit S(m, t).
    """

    def __init__(
        self,
        strategy: RouterStrategy = None,
        cloud_enabled: bool = False,
    ):
        self.strategy      = strategy or RouterStrategy(ROUTER_STRATEGY)
        has_key = bool(
            os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
            or (OCI_MODEL_IDS and OCI_COMPARTMENT_ID)
        )
        self.cloud_enabled = (cloud_enabled or ROUTER_CLOUD_ENABLED) and has_key
        if (cloud_enabled or ROUTER_CLOUD_ENABLED) and not has_key:
            logger.warning("ROUTER_CLOUD_ENABLED=true dar nu exista nicio cheie API / OCI_COMPARTMENT_ID - cloud ramane dezactivat")
        # Copie locala — modificabila de strategia ADAPTIVE
        self.cost_vectors: dict[str, CostVector] = {
            k: CostVector(**asdict(v)) for k, v in COST_VECTORS.items()
        }
        self.call_count    = 0
        self._call_history: list[CallRecord] = []

        self._init_db()
        logger.info(
            "LLMRouter pornit | strategie={} | cloud={} | fast={} | heavy={}",
            self.strategy.value, self.cloud_enabled,
            OLLAMA_MODEL_FAST, OLLAMA_MODEL_HEAVY,
        )

    # ── API PUBLIC ────────────────────────────────────────────────────────────

    def get_llm_for_task(self, task_type: str) -> tuple[BaseChatModel, RouterDecision]:
        """
        Returneaza (llm, decision) pentru task_type dat.

        Exemplu:
            llm, dec = router.get_llm_for_task("catalog_batch")
            result   = llm.invoke([...])
            router.record_result(dec, result.content, tokens_in_real=350)
        """
        profile  = self._get_profile(task_type)
        decision = self._route(profile)
        llm      = self._build_llm(decision.model_name)

        logger.info(
            "Router [{}] {} -> {} ({}) score={:.3f} | {}",
            self.strategy.value, task_type, decision.model_name,
            decision.tier.value, decision.cost_score, decision.rationale,
        )
        return llm, decision

    def invoke(self, task_type: str, messages: list) -> str:
        """
        Punct unic de intrare: alege modelul dupa strategie, executa apelul,
        inregistreaza rezultatul si returneaza textul raspunsului.
        Inlocuieste direct `llm.invoke(messages).content`.
        """
        if self.strategy == RouterStrategy.CASCADE:
            content, _ = self.invoke_with_cascade(task_type, messages)
            return content

        llm, decision = self.get_llm_for_task(task_type)
        t0   = time.time()
        resp = llm.invoke(messages)
        lat  = (time.time() - t0) * 1000
        content = resp.content if hasattr(resp, "content") else str(resp)
        usage = getattr(resp, "usage_metadata", None) or {}
        self.record_result(
            decision, content,
            tokens_in_real=usage.get("input_tokens", 0),
            tokens_out_real=usage.get("output_tokens", 0),
            latency_ms=lat,
        )
        return content

    def get_llm(self, task_type: str) -> BaseChatModel:
        """Shortcut — returneaza doar LLM-ul."""
        llm, _ = self.get_llm_for_task(task_type)
        return llm

    def record_result(
        self,
        decision:        RouterDecision,
        response_content: str,
        tokens_in_real:  int   = 0,
        tokens_out_real: int   = 0,
        latency_ms:      float = 0.0,
    ) -> None:
        """Inregistreaza rezultatul real al unui apel LLM."""
        quality  = self._compute_quality(
            response_content, decision.task_type,
            tokens_out_real, decision.est_out_tok,
        )
        cv       = self.cost_vectors.get(decision.model_name,
                       CostVector(model_name=decision.model_name, tier=decision.tier))
        cost_usd = cv.cost_usd(tokens_in_real, tokens_out_real, latency_ms=latency_ms)

        record = CallRecord(
            task_type=decision.task_type,
            model_name=decision.model_name,
            tier=decision.tier.value,
            strategy=decision.strategy.value,
            tokens_in=tokens_in_real  or decision.est_in_tok,
            tokens_out=tokens_out_real or decision.est_out_tok,
            latency_ms=latency_ms,
            quality_score=quality,
            cost_usd=cost_usd,
            json_valid=self._is_json_valid(response_content),
        )
        self._call_history.append(record)
        self._save_record(record)
        self.call_count += 1

        if (self.strategy == RouterStrategy.ADAPTIVE
                and self.call_count % ADAPTIVE_UPDATE_INTERVAL == 0):
            self._adaptive_update()

    def explain(self, task_type: str) -> str:
        """Explica decizia de routing — util pentru debugging si teza."""
        profile   = self._get_profile(task_type)
        gamma_min = GAMMA_MIN[profile.precision]
        lines = [
            f"Task: {task_type}",
            f"Complexitate={profile.complexity}/10 | Precizie={profile.precision.value}"
            f" | Latenta={profile.latency.value}",
            f"Tokeni est.: in={profile.est_in_tok} out={profile.est_out_tok}",
            f"Strategie: {self.strategy.value}",
            "",
            "Scoruri S(m,t) per model:",
        ]
        for name, cv in self.cost_vectors.items():
            if cv.gamma < gamma_min:
                lines.append(f"  {name}: INELIGIBIL (gamma={cv.gamma:.2f} < {gamma_min:.2f})")
                continue
            if cv.tier == ModelTier.CLOUD and not self.cloud_enabled:
                lines.append(f"  {name}: INELIGIBIL (cloud dezactivat)")
                continue
            score = self._compute_score(cv, profile)
            lines.append(
                f"  {name}: S={score:.4f}"
                f" (α={cv.alpha} β={cv.beta} γ={cv.gamma} ε={cv.epsilon})"
            )
        dec = self._route(profile)
        lines += ["", f"Decizie: {dec.model_name} (score={dec.cost_score:.4f})",
                  f"Rationament: {dec.rationale}"]
        return "\n".join(lines)

    def show_status(self) -> dict:
        return {
            "strategy":     self.strategy.value,
            "cloud_enabled": self.cloud_enabled,
            "call_count":   self.call_count,
            "cost_vectors": {
                name: {"alpha": cv.alpha, "beta": cv.beta,
                       "gamma": cv.gamma, "epsilon": cv.epsilon,
                       "tier": cv.tier.value}
                for name, cv in self.cost_vectors.items()
            },
        }

    # ── CELE 4 STRATEGII ──────────────────────────────────────────────────────

    def _route(self, profile: TaskProfile) -> RouterDecision:
        if self.strategy == RouterStrategy.STATIC:
            return self._route_static(profile)
        # COST_AWARE, CASCADE, ADAPTIVE — toate incep cu minimizarea S(m,t)
        return self._route_cost_aware(profile)

    def _route_static(self, profile: TaskProfile) -> RouterDecision:
        """STATIC — Ecuatia 10.11: m_STATIC(t) = RT[t]"""
        model_name = STATIC_ROUTING.get(profile.task_type, STATIC_DEFAULT_MODEL)
        # Fallback: modelul tinta nu e configurat, sau e cloud iar cloud e dezactivat -> model local rapid
        cv_check = self.cost_vectors.get(model_name)
        if cv_check is None or (cv_check.tier == ModelTier.CLOUD and not self.cloud_enabled):
            model_name = OLLAMA_MODEL_FAST
        cv    = self.cost_vectors.get(model_name,
                    CostVector(model_name=model_name, tier=ModelTier.LOCAL_FAST))
        score = self._compute_score(cv, profile)
        return RouterDecision(
            task_type=profile.task_type, model_name=model_name, tier=cv.tier,
            strategy=RouterStrategy.STATIC, cost_score=score,
            rationale="routing static din Routing Table",
            est_in_tok=profile.est_in_tok, est_out_tok=profile.est_out_tok,
        )

    def _route_cost_aware(self, profile: TaskProfile) -> RouterDecision:
        """COST_AWARE — Ecuatia 10.12: argmin_{m in M_elig(t)} S(m,t)"""
        gamma_min  = GAMMA_MIN[profile.precision]
        best_model = None
        best_score = float("inf")
        best_cv    = None

        for name, cv in self.cost_vectors.items():
            if cv.gamma < gamma_min:
                continue
            if cv.tier == ModelTier.CLOUD and not self.cloud_enabled:
                continue
            score = self._compute_score(cv, profile)
            if score < best_score:
                best_score = score
                best_model = name
                best_cv    = cv

        if best_model is None:
            best_model = OLLAMA_MODEL_HEAVY
            best_cv    = self.cost_vectors[best_model]
            best_score = self._compute_score(best_cv, profile)

        return RouterDecision(
            task_type=profile.task_type, model_name=best_model, tier=best_cv.tier,
            strategy=RouterStrategy.COST_AWARE, cost_score=best_score,
            rationale=f"argmin S(m,t)={best_score:.4f} pe M_elig(γ>={gamma_min})",
            est_in_tok=profile.est_in_tok, est_out_tok=profile.est_out_tok,
        )

    # ── CASCADE — escaladare la nivel de apel ────────────────────────────────

    def invoke_with_cascade(
        self, task_type: str, messages: list
    ) -> tuple[str, RouterDecision]:
        """
        CASCADE — Ecuatii 10.13-10.14.
        Incearca modele in ordinea crescatoare S(m,t), escaladeaza daca
        calitatea < CASCADE_QUALITY_THRESHOLD.
        Returneaza (content, final_decision).
        """
        profile   = self._get_profile(task_type)
        gamma_min = GAMMA_MIN[profile.precision]
        eligible  = [
            (name, cv) for name, cv in self.cost_vectors.items()
            if cv.gamma >= gamma_min
            and (cv.tier != ModelTier.CLOUD or self.cloud_enabled)
        ]
        sorted_models = sorted(eligible,
                               key=lambda x: self._compute_score(x[1], profile))

        if not sorted_models:
            name = OLLAMA_MODEL_HEAVY
            sorted_models = [(name, self.cost_vectors[name])]

        for i, (name, cv) in enumerate(sorted_models):
            t0  = time.time()
            llm = self._build_llm(name)
            try:
                resp    = llm.invoke(messages)
                content = resp.content if hasattr(resp, "content") else str(resp)
                quality = self._compute_quality(
                    content, task_type, 0, profile.est_out_tok)
                lat_ms  = (time.time() - t0) * 1000
                decision = RouterDecision(
                    task_type=task_type, model_name=name, tier=cv.tier,
                    strategy=RouterStrategy.CASCADE,
                    cost_score=self._compute_score(cv, profile),
                    rationale=f"CASCADE pas {i+1}/{len(sorted_models)} quality={quality:.2f}",
                    est_in_tok=profile.est_in_tok, est_out_tok=profile.est_out_tok,
                )
                self.record_result(decision, content, latency_ms=lat_ms)
                if quality >= CASCADE_QUALITY_THRESHOLD:
                    logger.info("CASCADE: {} OK (q={:.2f})", name, quality)
                    return content, decision
                logger.warning(
                    "CASCADE: {} insuficient (q={:.2f} < {:.2f}), escaladare...",
                    name, quality, CASCADE_QUALITY_THRESHOLD)
            except Exception as exc:
                logger.warning("CASCADE: {} esuat ({}), escaladare...", name, exc)

        # Ultimul model — indiferent de calitate
        name, cv = sorted_models[-1]
        resp     = self._build_llm(name).invoke(messages)
        content  = resp.content if hasattr(resp, "content") else str(resp)
        decision = RouterDecision(
            task_type=task_type, model_name=name, tier=cv.tier,
            strategy=RouterStrategy.CASCADE,
            cost_score=self._compute_score(cv, profile),
            rationale="CASCADE: model final (fallback)",
            est_in_tok=profile.est_in_tok, est_out_tok=profile.est_out_tok,
        )
        return content, decision

    # ── FUNCTIA DE SCOR S(m,t) — Ecuatia 10.6 ───────────────────────────────

    def _compute_score(self, cv: CostVector, profile: TaskProfile) -> float:
        """
        S(m,t) = w_c·α·(n_in/1000) + w_l·β·λ(l)
               + w_q·(1-γ)·π(p) + w_a·ε·(n_in+n_out)/1000
        """
        lam = LAMBDA[profile.latency]
        pi  = PI[profile.precision]
        return (
            W_COMPUTE * cv.alpha   * (profile.est_in_tok / 1000)
          + W_LATENCY * cv.beta    * lam
          + W_QUALITY * (1 - cv.gamma) * pi
          + W_API     * cv.epsilon * (profile.est_in_tok + profile.est_out_tok) / 1000
        )

    # ── CALITATE EURISTICA Q(r) — Ecuatia 10.22 ──────────────────────────────

    def _compute_quality(
        self, content: str, task_type: str,
        tokens_out_real: int, tokens_out_est: int,
    ) -> float:
        """Q(r) = w_J·J + w_F·F + w_L·L + w_R·R"""
        profile = self._get_profile(task_type)
        w_J, w_F, w_L, w_R = 0.40, 0.35, 0.15, 0.10

        j = 1.0 if (not profile.json_output or self._is_json_valid(content)) else 0.0
        f = min(1.0, len(content.strip()) / max(tokens_out_est * 3, 50))
        if tokens_out_real > 0 and tokens_out_est > 0:
            ratio   = tokens_out_real / tokens_out_est
            l_score = max(0.0, 1.0 - abs(ratio - 1.0))
        else:
            l_score = 0.8
        return w_J * j + w_F * f + w_L * l_score + w_R * 1.0

    # ── ADAPTIVE UPDATE — Ecuatii 10.16-10.18 ────────────────────────────────

    def _adaptive_update(self) -> None:
        """Actualizeaza CV(m) prin EMA pe baza istoricului H."""
        from collections import defaultdict

        by_model: dict[str, list[CallRecord]] = defaultdict(list)
        for rec in self._call_history[-200:]:
            by_model[rec.model_name].append(rec)

        ref_latency = 1000.0  # ms referinta pentru llama3.1

        for model_name, records in by_model.items():
            if model_name not in self.cost_vectors or len(records) < 3:
                continue
            cv = self.cost_vectors[model_name]

            valid_lat = [r.latency_ms for r in records if r.latency_ms > 0]
            if valid_lat:
                alpha_obs = sum(valid_lat) / len(valid_lat) / ref_latency
                cv.alpha  = round(max(0.01, ETA * alpha_obs + (1 - ETA) * cv.alpha), 3)

            valid_q = [r.quality_score for r in records if r.quality_score > 0]
            if valid_q:
                gamma_obs = sum(valid_q) / len(valid_q)
                cv.gamma  = round(min(1.0, max(0.1, ETA * gamma_obs + (1 - ETA) * cv.gamma)), 3)

        # Actualizeaza estimarile tokeni in ROUTING_TABLE
        by_task: dict[str, list[CallRecord]] = defaultdict(list)
        for rec in self._call_history[-200:]:
            by_task[rec.task_type].append(rec)

        for task_type, records in by_task.items():
            if task_type not in ROUTING_TABLE or len(records) < 3:
                continue
            p = ROUTING_TABLE[task_type]
            vi = [r.tokens_in  for r in records if r.tokens_in  > 0]
            vo = [r.tokens_out for r in records if r.tokens_out > 0]
            if vi:
                p.est_in_tok  = int(sum(vi) / len(vi))
            if vo:
                p.est_out_tok = int(sum(vo) / len(vo))

        logger.info("ADAPTIVE: CV(m) actualizat | {} modele | {} apeluri",
                    len(by_model), len(self._call_history))

    # ── UTILITARE ─────────────────────────────────────────────────────────────

    def _get_profile(self, task_type: str) -> TaskProfile:
        """Returneaza profilul, cu fallback dinamic pe prefix."""
        if task_type in ROUTING_TABLE:
            return ROUTING_TABLE[task_type]
        prefix = task_type.split("_")[0]
        defaults = {
            "catalog":    ROUTING_TABLE["catalog_batch"],
            "dq":         ROUTING_TABLE["dq_profile_simple"],
            "pipeline":   ROUTING_TABLE["pipeline_strategy"],
            "ml":         ROUTING_TABLE["ml_strategy_simple"],
            "automl":     ROUTING_TABLE["automl_report"],
            "kpi":        ROUTING_TABLE["kpi_summary"],
            "anomaly":    ROUTING_TABLE["anomaly_diagnosis"],
            "incident":   ROUTING_TABLE["incident_critical"],
            "analysis":   ROUTING_TABLE["analysis_proposal"],
            "enrichment": ROUTING_TABLE["enrichment_proposal"],
        }
        base = defaults.get(prefix, ROUTING_TABLE["schema_analysis"])
        logger.warning("Task '{}' nu e in Routing Table — prefix fallback '{}'",
                       task_type, prefix)
        return TaskProfile(
            task_type=task_type, complexity=base.complexity,
            precision=base.precision, latency=base.latency,
            est_in_tok=base.est_in_tok, est_out_tok=base.est_out_tok,
            json_output=base.json_output,
            description=f"Task nedefinit (prefix={prefix})",
        )

    def _build_llm(self, model_name: str) -> BaseChatModel:
        cv = self.cost_vectors.get(model_name)
        if cv and cv.tier == ModelTier.CLOUD:
            return self._build_cloud_llm(model_name)
        return ChatOllama(model=model_name, base_url=OLLAMA_BASE_URL, temperature=0)

    def _build_oci_llm(self, model_name: str) -> BaseChatModel:
        try:
            from langchain_oci import ChatOCIGenAI
        except ImportError:
            logger.warning("langchain-oci absent (pip install langchain-oci oci) — fallback local")
            return ChatOllama(model=OLLAMA_MODEL_HEAVY, base_url=OLLAMA_BASE_URL, temperature=0)
        kwargs = dict(
            model_id=model_name,
            service_endpoint=(
                f"https://inference.generativeai.{OCI_MODEL_REGIONS[model_name]}.oci.oraclecloud.com"
                if model_name in OCI_MODEL_REGIONS else OCI_GENAI_ENDPOINT),
            compartment_id=OCI_COMPARTMENT_ID,
            auth_type=OCI_AUTH_TYPE,
            model_kwargs={"temperature": 0, "max_tokens": oci_max_tokens(model_name)},
        )
        if OCI_AUTH_TYPE.upper() == "API_KEY":
            kwargs["auth_profile"] = OCI_AUTH_PROFILE
        return ChatOCIGenAI(**kwargs)

    def _build_cloud_llm(self, model_name: str) -> BaseChatModel:
        if model_name in OCI_MODEL_IDS:
            return self._build_oci_llm(model_name)
        if "claude" in model_name and os.getenv("ANTHROPIC_API_KEY"):
            try:
                from langchain_anthropic import ChatAnthropic
                return ChatAnthropic(model=model_name, temperature=0)
            except ImportError:
                logger.warning("langchain-anthropic absent — fallback local")
        if os.getenv("OPENAI_API_KEY"):
            try:
                from langchain_openai import ChatOpenAI
                return ChatOpenAI(model=model_name, temperature=0)
            except ImportError:
                logger.warning("langchain-openai absent — fallback local")
        logger.warning("Cloud nedisponibil pentru {} — fallback {}",
                       model_name, OLLAMA_MODEL_HEAVY)
        return ChatOllama(model=OLLAMA_MODEL_HEAVY, base_url=OLLAMA_BASE_URL, temperature=0)

    def _is_json_valid(self, content: str) -> bool:
        try:
            m = re.search(r"[\[{].*[\]}]", content, re.DOTALL)
            if m:
                json.loads(m.group())
                return True
        except Exception:
            pass
        return False

    # ── PERSISTENTA SQLite ────────────────────────────────────────────────────

    def _init_db(self) -> None:
        try:
            Path(ROUTER_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(ROUTER_DB_PATH)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS llm_router_calls (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_type     TEXT,
                    model_name    TEXT,
                    tier          TEXT,
                    strategy      TEXT,
                    tokens_in     INTEGER,
                    tokens_out    INTEGER,
                    latency_ms    REAL,
                    quality_score REAL,
                    cost_usd      REAL,
                    json_valid    INTEGER,
                    timestamp     TEXT
                )
            """)
            conn.commit()
            conn.close()
        except Exception as exc:
            logger.warning("Router DB init esuat: {}", exc)

    def _save_record(self, rec: CallRecord) -> None:
        try:
            conn = sqlite3.connect(ROUTER_DB_PATH)
            conn.execute(
                "INSERT INTO llm_router_calls "
                "(task_type,model_name,tier,strategy,tokens_in,tokens_out,"
                "latency_ms,quality_score,cost_usd,json_valid,timestamp) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (rec.task_type, rec.model_name, rec.tier, rec.strategy,
                 rec.tokens_in, rec.tokens_out, rec.latency_ms,
                 rec.quality_score, rec.cost_usd,
                 int(rec.json_valid), rec.timestamp),
            )
            conn.commit()
            conn.close()
        except Exception as exc:
            logger.warning("Router DB save esuat: {}", exc)

    def get_statistics(self) -> dict:
        """Statistici agregate pentru analiza performantei."""
        try:
            conn = sqlite3.connect(ROUTER_DB_PATH)
            rows = conn.execute(
                "SELECT model_name, tier, strategy, COUNT(*) as calls,"
                " AVG(quality_score), AVG(latency_ms),"
                " SUM(cost_usd), AVG(tokens_out)"
                " FROM llm_router_calls"
                " GROUP BY model_name, tier, strategy"
                " ORDER BY calls DESC"
            ).fetchall()
            conn.close()
            return {
                "total_calls": self.call_count,
                "per_model": [
                    {
                        "model": r[0], "tier": r[1], "strategy": r[2],
                        "calls": r[3],
                        "avg_quality":    round(r[4] or 0, 3),
                        "avg_latency_ms": round(r[5] or 0, 1),
                        "total_cost_usd": round(r[6] or 0, 4),
                        "avg_tokens_out": round(r[7] or 0, 1),
                    }
                    for r in rows
                ],
            }
        except Exception as exc:
            logger.warning("Router stats esuat: {}", exc)
            return {"total_calls": self.call_count, "per_model": []}


# ─────────────────────────────────────────────────────────────────────────────
# SINGLETON
# ─────────────────────────────────────────────────────────────────────────────

_router_instance: Optional[LLMRouter] = None


def get_router(strategy: RouterStrategy = None) -> LLMRouter:
    """Returneaza instanta singleton a router-ului."""
    global _router_instance
    if _router_instance is None:
        _router_instance = LLMRouter(strategy=strategy)
    return _router_instance
