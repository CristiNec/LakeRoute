# Rezultate benchmark LLM Router

- Data rularii: 2026-10-06 18:34
- Set de date: **fraud_detection_dataset** (sursa: bronze (Spark)); 100000 randuri profilate, 17 coloane; exemple in prompt: real
- Adevar-teren: tinta = is_fraud; id-uri = ['ip_address', 'transaction_id']; timestamp = ['timestamp']; tipuri semantice = euristic
- Repetari per (model, sarcina): 5; warmup: 1; regiune OCI: eu-frankfurt-1
- Abaterea standard este populationala (impartire la N). Costul = tarif Oracle (lista de preturi OCI, inferenta on-demand) aplicat consumului masurat: per 1M tokeni (intrare/iesire separat) sau, la modelele taxate per 10.000 de tranzactii (1 tranzactie = 1 caracter), pe caracterele reale din prompt + raspuns. Modelele fara tarif configurat folosesc o valoare implicita (epsilon) si NU sunt comparabile. Modelele locale: cost = durata apelului x tariful orar al VM-ului (4 OCPU, 64 GB RAM: 0.2480 USD/ora; plus stocare 0.0715 USD/ora). Costul VM-ului se plateste oricum cat timp masina ruleaza, deci este un cost alocat, nu marginal.

## Tabelul 1. Rezultate agregate per model (media celor 9 sarcini)

| Model | Tier | Succes | JSON lenient | Schema OK | Scor semantic | Q(r) router | Latenta medie (ms) | STDEV (ms) | p95 (ms) | tok/s | USD/1000 apeluri | Cold start (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cohere.command-a-03-2025 | CLOUD | 1.00 | 1.00 | 1.00 | 0.98 | 0.89 | 7609 | 387 | 8131 | 39.0 | 4.001 | 2069 |
| google.gemini-2.5-flash | CLOUD | 1.00 | 1.00 | 1.00 | 0.94 | 0.87 | 9626 | 276 | 9989 | 48.6 | 1.467 | 2311 |
| google.gemini-2.5-pro | CLOUD | 1.00 | 1.00 | 1.00 | 0.94 | 0.87 | 21192 | 2702 | 24875 | 23.8 | 6.338 | 7288 |
| llama3.1 | LOCAL_FAST | 1.00 | 0.87 | 0.84 | 0.82 | 0.82 | 45619 | 13309 | 65606 | 6.0 | 4.049 | 19277 |
| meta.llama-3.3-70b-instruct | CLOUD | 1.00 | 1.00 | 1.00 | 0.95 | 0.87 | 4684 | 732 | 5782 | 61.9 | 0.438 | 1172 |
| openai.gpt-oss-120b | CLOUD | 1.00 | 1.00 | 1.00 | 0.98 | 0.82 | 2955 | 379 | 3402 | 227.2 | 0.496 | 1033 |
| xai.grok-4.7 | CLOUD | 1.00 | 1.00 | 1.00 | 0.96 | 0.87 | 21328 | 6285 | 30301 | 17.7 | 5.796 | 6663 |

## Tabelul 2. Scor semantic per sarcina si model [0-1]

| Sarcina | cohere.command-a-03-2025 | google.gemini-2.5-flash | google.gemini-2.5-pro | llama3.1 | meta.llama-3.3-70b-instruct | openai.gpt-oss-120b | xai.grok-4.7 |
|---|---|---|---|---|---|---|---|
| analysis_interpret | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 |
| analysis_proposal | 1.00 | 0.77 | 0.72 | 0.00 | 0.87 | 0.97 | 0.86 |
| catalog_batch | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| catalog_column_simple | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| dq_report | 1.00 | 1.00 | 1.00 | 1.00 | 0.85 | 1.00 | 1.00 |
| dq_rules_proposal | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 |
| enrichment_proposal | 1.00 | 0.83 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 |
| ml_strategy_complex | 1.00 | 1.00 | 0.89 | 1.00 | 0.96 | 1.00 | 1.00 |
| schema_analysis | 0.83 | 0.86 | 0.86 | 0.54 | 0.83 | 0.88 | 0.87 |

## Tabelul 3. Validitate structurala (schema asteptata de agent) [0-1]

| Sarcina | cohere.command-a-03-2025 | google.gemini-2.5-flash | google.gemini-2.5-pro | llama3.1 | meta.llama-3.3-70b-instruct | openai.gpt-oss-120b | xai.grok-4.7 |
|---|---|---|---|---|---|---|---|
| analysis_interpret | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| analysis_proposal | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| catalog_batch | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| catalog_column_simple | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| dq_report | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| dq_rules_proposal | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 |
| enrichment_proposal | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ml_strategy_complex | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| schema_analysis | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 |

## Tabelul 4. Latenta medie per sarcina si model (ms)

| Sarcina | cohere.command-a-03-2025 | google.gemini-2.5-flash | google.gemini-2.5-pro | llama3.1 | meta.llama-3.3-70b-instruct | openai.gpt-oss-120b | xai.grok-4.7 |
|---|---|---|---|---|---|---|---|
| analysis_interpret | 2954 | 4460 | 12511 | 21611 | 2130 | 984 | 4829 |
| analysis_proposal | 16336 | 17596 | 36452 | 141752 | 18276 | 5518 | 48652 |
| catalog_batch | 12359 | 7725 | 15431 | 57810 | 3884 | 3685 | 24784 |
| catalog_column_simple | 2061 | 2284 | 6849 | 10378 | 1186 | 906 | 6495 |
| dq_report | 7098 | 7187 | 16573 | 34808 | 1668 | 1364 | 7480 |
| dq_rules_proposal | 10822 | 16983 | 44548 | 48567 | 5817 | 6051 | 34480 |
| enrichment_proposal | 10346 | 16123 | 29237 | 68679 | 6308 | 4184 | 32558 |
| ml_strategy_complex | 3342 | 11080 | 19117 | 12983 | 1137 | 1980 | 11736 |
| schema_analysis | 3159 | 3199 | 10007 | 13978 | 1745 | 1925 | 20937 |

## Tabelul 5. Simularea strategiilor de routing pe datele masurate

Pentru fiecare strategie se alege modelul pe sarcina, apoi se insumeaza valorile masurate (latenta, cost) si se mediaza calitatea. CASCADE include latenta incercarilor esuate sub prag.

| Strategie | Sarcini | Scor semantic | Schema OK | Latenta totala (s) | Cost total (USD) | Apeluri cloud | Modele folosite |
|---|---|---|---|---|---|---|---|
| STATIC | 7 | 0.76 | 0.80 | 328.9 | 0.0292 | 0 | llama3.1 |
| COST_AWARE (modele masurate) | 9 | 0.98 | 1.00 | 26.6 | 0.0045 | 9 | openai.gpt-oss-120b |
| CASCADE (simulat) | 9 | 0.98 | 1.00 | 83.4 | 0.0054 | 9 | google.gemini-2.5-flash,meta.llama-3.3-70b-instruct,openai.gpt-oss-120b |
| toate pe cohere.command-a-03-2025 | 9 | 0.98 | 1.00 | 68.5 | 0.0360 | 9 | cohere.command-a-03-2025 |
| toate pe google.gemini-2.5-flash | 9 | 0.94 | 1.00 | 86.6 | 0.0132 | 9 | google.gemini-2.5-flash |
| toate pe google.gemini-2.5-pro | 9 | 0.94 | 1.00 | 190.7 | 0.0570 | 9 | google.gemini-2.5-pro |
| toate pe llama3.1 | 9 | 0.82 | 0.84 | 410.6 | 0.0364 | 0 | llama3.1 |
| toate pe meta.llama-3.3-70b-instruct | 9 | 0.95 | 1.00 | 42.2 | 0.0039 | 9 | meta.llama-3.3-70b-instruct |
| toate pe openai.gpt-oss-120b | 9 | 0.98 | 1.00 | 26.6 | 0.0045 | 9 | openai.gpt-oss-120b |
| toate pe xai.grok-4.7 | 9 | 0.96 | 1.00 | 192.0 | 0.0522 | 9 | xai.grok-4.7 |

ADAPTIVE nu este simulata aici: necesita invatare online (EMA) pe apeluri reale; rezultatele ei se obtin rulandu-i pe agenti si interogand `llm_router_calls`.
