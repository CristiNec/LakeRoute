# Rezultate benchmark LLM Router

- Data rularii: 2026-10-20 19:56
- Set de date: **fraud_detection_dataset** (sursa: bronze (Spark)); 100000 randuri profilate, 17 coloane; exemple in prompt: real
- Adevar-teren: tinta = is_fraud; id-uri = ['ip_address', 'transaction_id']; timestamp = ['timestamp']; tipuri semantice = euristic
- Repetari per (model, sarcina): 5; warmup: 1; regiune OCI: eu-frankfurt-1
- Abaterea standard este populationala (impartire la N). Costul = tarif Oracle (lista de preturi OCI, inferenta on-demand) aplicat consumului masurat: per 1M tokeni (intrare/iesire separat) sau, la modelele taxate per 10.000 de tranzactii (1 tranzactie = 1 caracter), pe caracterele reale din prompt + raspuns. Modelele fara tarif configurat folosesc o valoare implicita (epsilon) si NU sunt comparabile. Modelele locale: cost = durata apelului x tariful orar al VM-ului (15 OCPU, 240 GB RAM, 1 GPU: 2.0000 USD/ora; stocarea nu e inclusa). Costul VM-ului se plateste oricum cat timp masina ruleaza, deci este un cost alocat, nu marginal.

## Tabelul 1. Rezultate agregate per model (media celor 9 sarcini)

| Model | Tier | Succes | JSON lenient | Schema OK | Scor semantic | Q(r) router | Latenta medie (ms) | STDEV (ms) | p95 (ms) | tok/s | USD/1000 apeluri | Cold start (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cohere.command-a-03-2025 | CLOUD | 1.00 | 1.00 | 0.98 | 0.98 | 0.89 | 7632 | 328 | 8099 | 38.7 | 3.992 | 2099 |
| google.gemini-2.5-flash | CLOUD | 1.00 | 1.00 | 1.00 | 0.94 | 0.87 | 8900 | 264 | 9260 | 53.5 | 1.467 | 2456 |
| google.gemini-2.5-pro | CLOUD | 1.00 | 1.00 | 1.00 | 0.94 | 0.87 | 23790 | 2850 | 26406 | 21.1 | 6.020 | 7709 |
| llama3.1 | LOCAL_FAST | 1.00 | 1.00 | 0.89 | 0.96 | 0.88 | 3787 | 189 | 3973 | 80.9 | 2.104 | 936 |
| llama3.3 | LOCAL_HEAVY | 1.00 | 1.00 | 1.00 | 0.95 | 0.86 | 76258 | 3459 | 79435 | 3.7 | 42.366 | 21158 |
| meta.llama-3.3-70b-instruct | CLOUD | 1.00 | 1.00 | 1.00 | 0.95 | 0.87 | 4576 | 452 | 5233 | 58.5 | 0.439 | 1199 |
| openai.gpt-oss-120b | CLOUD | 1.00 | 1.00 | 1.00 | 0.97 | 0.83 | 3674 | 609 | 4410 | 179.9 | 0.490 | 1340 |
| xai.grok-4.7 | CLOUD | 1.00 | 1.00 | 1.00 | 0.95 | 0.88 | 17585 | 3807 | 22580 | 20.2 | 5.647 | 4929 |

## Tabelul 2. Scor semantic per sarcina si model [0-1]

| Sarcina | cohere.command-a-03-2025 | google.gemini-2.5-flash | google.gemini-2.5-pro | llama3.1 | llama3.3 | meta.llama-3.3-70b-instruct | openai.gpt-oss-120b | xai.grok-4.7 |
|---|---|---|---|---|---|---|---|---|
| analysis_interpret | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 | 1.00 | 1.00 | 0.88 |
| analysis_proposal | 1.00 | 0.77 | 0.70 | 1.00 | 0.81 | 0.89 | 0.89 | 0.81 |
| catalog_batch | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| catalog_column_simple | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| dq_report | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.85 | 1.00 | 1.00 |
| dq_rules_proposal | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| enrichment_proposal | 0.96 | 0.83 | 0.93 | 1.00 | 1.00 | 1.00 | 0.97 | 1.00 |
| ml_strategy_complex | 1.00 | 1.00 | 0.94 | 0.96 | 0.96 | 0.96 | 1.00 | 1.00 |
| schema_analysis | 0.83 | 0.86 | 0.86 | 0.68 | 0.84 | 0.83 | 0.90 | 0.90 |

## Tabelul 3. Validitate structurala (schema asteptata de agent) [0-1]

| Sarcina | cohere.command-a-03-2025 | google.gemini-2.5-flash | google.gemini-2.5-pro | llama3.1 | llama3.3 | meta.llama-3.3-70b-instruct | openai.gpt-oss-120b | xai.grok-4.7 |
|---|---|---|---|---|---|---|---|---|
| analysis_interpret | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| analysis_proposal | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| catalog_batch | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| catalog_column_simple | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| dq_report | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| dq_rules_proposal | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| enrichment_proposal | 0.80 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ml_strategy_complex | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| schema_analysis | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Tabelul 4. Latenta medie per sarcina si model (ms)

| Sarcina | cohere.command-a-03-2025 | google.gemini-2.5-flash | google.gemini-2.5-pro | llama3.1 | llama3.3 | meta.llama-3.3-70b-instruct | openai.gpt-oss-120b | xai.grok-4.7 |
|---|---|---|---|---|---|---|---|---|
| analysis_interpret | 2884 | 3549 | 14577 | 1617 | 32026 | 2482 | 1279 | 4411 |
| analysis_proposal | 16231 | 18320 | 40514 | 12957 | 260743 | 16214 | 7055 | 25704 |
| catalog_batch | 12701 | 6839 | 15471 | 4821 | 70382 | 4018 | 4358 | 18628 |
| catalog_column_simple | 2275 | 2254 | 8445 | 943 | 19090 | 1585 | 1468 | 5518 |
| dq_report | 6908 | 5510 | 18164 | 3138 | 35261 | 1799 | 2397 | 8123 |
| dq_rules_proposal | 10630 | 15739 | 60374 | 3687 | 104036 | 5839 | 7298 | 32930 |
| enrichment_proposal | 10690 | 15639 | 26657 | 5417 | 116858 | 6155 | 5747 | 27725 |
| ml_strategy_complex | 3301 | 9550 | 18508 | 452 | 24895 | 1100 | 1725 | 13440 |
| schema_analysis | 3064 | 2696 | 11402 | 1055 | 23036 | 1989 | 1736 | 21782 |

## Tabelul 5. Simularea strategiilor de routing pe datele masurate

Pentru fiecare strategie se alege modelul pe sarcina, apoi se insumeaza valorile masurate (latenta, cost) si se mediaza calitatea. CASCADE include latenta incercarilor esuate sub prag.

| Strategie | Sarcini | Scor semantic | Schema OK | Latenta totala (s) | Cost total (USD) | Apeluri cloud | Modele folosite |
|---|---|---|---|---|---|---|---|
| STATIC | 9 | 0.96 | 0.89 | 170.0 | 0.0944 | 0 | llama3.1,llama3.3 |
| COST_AWARE (modele masurate) | 9 | 0.97 | 1.00 | 33.1 | 0.0044 | 9 | openai.gpt-oss-120b |
| CASCADE (simulat) | 9 | 0.96 | 1.00 | 112.1 | 0.0188 | 8 | google.gemini-2.5-flash,llama3.3,openai.gpt-oss-120b |
| toate pe cohere.command-a-03-2025 | 9 | 0.98 | 0.98 | 68.7 | 0.0359 | 9 | cohere.command-a-03-2025 |
| toate pe google.gemini-2.5-flash | 9 | 0.94 | 1.00 | 80.1 | 0.0132 | 9 | google.gemini-2.5-flash |
| toate pe google.gemini-2.5-pro | 9 | 0.94 | 1.00 | 214.1 | 0.0542 | 9 | google.gemini-2.5-pro |
| toate pe llama3.1 | 9 | 0.96 | 0.89 | 34.1 | 0.0189 | 0 | llama3.1 |
| toate pe llama3.3 | 9 | 0.95 | 1.00 | 686.3 | 0.3813 | 0 | llama3.3 |
| toate pe meta.llama-3.3-70b-instruct | 9 | 0.95 | 1.00 | 41.2 | 0.0040 | 9 | meta.llama-3.3-70b-instruct |
| toate pe openai.gpt-oss-120b | 9 | 0.97 | 1.00 | 33.1 | 0.0044 | 9 | openai.gpt-oss-120b |
| toate pe xai.grok-4.7 | 9 | 0.95 | 1.00 | 158.3 | 0.0508 | 9 | xai.grok-4.7 |

ADAPTIVE nu este simulata aici: necesita invatare online (EMA) pe apeluri reale; rezultatele ei se obtin rulandu-i pe agenti si interogand `llm_router_calls`.
