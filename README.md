# LakeRoute: adaptive LLM routing for autonomous data lakehouses

This repository contains the source code of **LakeRoute**, an adaptive routing mechanism that selects, for each request issued by the agents of an autonomous data lakehouse, the large language model (LLM) that best balances quality, latency and cost. It also contains the dataset and the benchmark results used in the accompanying article:

> R. C. Necula, S.-V. Oprea, A. Bâra, A.-R. Bologa. *LakeRoute: An Adaptive LLM Routing Mechanism for Cost Optimization in Autonomous Data Lakehouses.* (manuscript under review)

## Repository structure

```
src/agent/llm_router.py          LakeRoute: task taxonomy, cost vectors, composite score, routing strategies
scripts/benchmark_llm_router.py  benchmark of the models on the real agent tasks + routing simulation
data/                            dataset used in the evaluation (see data/README.md)
results/                         raw and aggregated results of the benchmark runs reported in the article
.env.example                     configuration template (models, OCI Generative AI, weights, VM prices)
requirements.txt                 Python dependencies
```

## The mechanism

LakeRoute characterizes every agent task by an attribute vector (complexity, required precision, latency class, expected input and output tokens, structured-output flag) and every model by a cost vector (relative compute, latency, quality, memory and price per 1,000 tokens). For a task *t*, the router selects among the models whose quality meets the precision requirement of the task the one that minimizes the composite score

```
S(m, t) = w_c·α(m)·n_in/1000 + w_l·β(m)·λ(l(t)) + w_q·(1 − γ(m))·π(p(t)) + w_a·ε(m)·(n_in + n_out)/1000
```

with default weights `w_c = 0.30`, `w_l = 0.20`, `w_q = 0.35`, `w_a = 0.15`.

Four strategies are implemented (`RouterStrategy`):

| Strategy | Behaviour |
|---|---|
| `STATIC` | direct lookup in a routing table (task → model) |
| `COST_AWARE` | minimizes the composite score `S(m, t)` |
| `CASCADE` | tries models in increasing order of `S(m, t)` and escalates while the heuristic quality `Q(r)` is below a threshold (default 0.80) |
| `ADAPTIVE` | updates the cost vectors online, by exponential moving average (η = 0.3), from the observed latency and quality |

Local models are served by [Ollama](https://ollama.com); external models are called through OCI Generative AI (`langchain-oci`). Anthropic and OpenAI models are also supported when the corresponding API key is set.

### Usage

```python
from src.agent.llm_router import get_router, RouterStrategy

router = get_router(strategy=RouterStrategy.COST_AWARE)
llm, decision = router.get_llm_for_task("catalog_batch")
result = llm.invoke([...])
router.record_result(decision, result.content, tokens_in_real=350)
```

## Reproducing the benchmark

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # set OLLAMA_BASE_URL and, for cloud models, the OCI variables

# nine agent tasks, five repetitions per (model, task), on the first 100,000 rows of the dataset
python scripts/benchmark_llm_router.py --source csv --csv data/Fraud_Detection_Dataset.csv.gz \
       --max-rows 100000 --repeats 5 --include-heavy
```

For each run the script writes, in `results/benchmark_<timestamp>/`: `raw_calls.csv` (one row per call), `outputs.jsonl` (model responses), `summary_model_task.csv`, `summary_model.csv`, `strategy_simulation.csv`, `dataset_profile.json` and `summary.md`. The ground truth used by the semantic score is derived deterministically from the data profile (target, identifiers, timestamps, numeric columns, accepted semantic types); it can be overridden with `--ground-truth file.json`.

In the article, the data were read from the Bronze layer of the lakehouse with Spark (`--table fraud_detection_dataset`, Delta Lake). Spark's `limit(100000)` does not necessarily return the first 100,000 rows of the file, so a run on the CSV file yields slightly different distinct counts (for example 62,976 instead of 63,230 customers); the derived ground truth (target, identifiers, timestamp and numeric columns) is the same.

## Results

`results/` contains the four runs reported in the article (prompts in Romanian, temperature 0, five repetitions per pair):

| Directory | Date | Models |
|---|---|---|
| `benchmark_gpu_full_20261020_1456` | 20 Oct 2026 | six OCI Generative AI models (gpt-oss-120b, Llama 3.3 70B, Cohere Command A, Gemini 2.5 Flash, Gemini 2.5 Pro, Grok 4.7) and Llama 3.1 8B on one NVIDIA A10 GPU |
| `benchmark_gpu_llama33_20261020_1858` | 20 Oct 2026 | Llama 3.3 70B, local, one A10 GPU (part of the model on CPU) |
| `benchmark_gpu2_llama33_20261021_1651` | 21 Oct 2026 | Llama 3.3 70B, local, two A10 GPUs (entirely in GPU memory) |
| `benchmark_20261006_1709` | 6 Oct 2026 | Llama 3.1 8B on CPU, together with the OCI models of the earlier session |

Costs of the local models are allocated virtual-machine costs at full utilization (USD 0.248/h on CPU, USD 2.00/h per A10 GPU); prices of the OCI models are those of October 2026.

## License

[TO BE COMPLETED BY THE AUTHORS]
