# Rezultate benchmark LLM Router

- Data rularii: 2026-10-21 17:10
- Set de date: **fraud_detection_dataset** (sursa: bronze (Spark)); 100000 randuri profilate, 17 coloane; exemple in prompt: real
- Adevar-teren: tinta = is_fraud; id-uri = ['ip_address', 'transaction_id']; timestamp = ['timestamp']; tipuri semantice = euristic
- Repetari per (model, sarcina): 5; warmup: 1; regiune OCI: eu-frankfurt-1
- Abaterea standard este populationala (impartire la N). Costul = tarif Oracle (lista de preturi OCI, inferenta on-demand) aplicat consumului masurat: per 1M tokeni (intrare/iesire separat) sau, la modelele taxate per 10.000 de tranzactii (1 tranzactie = 1 caracter), pe caracterele reale din prompt + raspuns. Modelele fara tarif configurat folosesc o valoare implicita (epsilon) si NU sunt comparabile. Modelele locale: cost = durata apelului x tariful orar al VM-ului (30 OCPU, 480 GB RAM, 2 GPU: 4.0000 USD/ora; stocarea nu e inclusa). Costul VM-ului se plateste oricum cat timp masina ruleaza, deci este un cost alocat, nu marginal.

## Tabelul 1. Rezultate agregate per model (media celor 9 sarcini)

| Model | Tier | Succes | JSON lenient | Schema OK | Scor semantic | Q(r) router | Latenta medie (ms) | STDEV (ms) | p95 (ms) | tok/s | USD/1000 apeluri | Cold start (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3.3 | LOCAL_HEAVY | 1.00 | 1.00 | 1.00 | 0.97 | 0.86 | 24549 | 923 | 25936 | 11.1 | 27.276 | 15303 |

## Tabelul 2. Scor semantic per sarcina si model [0-1]

| Sarcina | llama3.3 |
|---|---|
| analysis_interpret | 1.00 |
| analysis_proposal | 0.94 |
| catalog_batch | 1.00 |
| catalog_column_simple | 1.00 |
| dq_report | 1.00 |
| dq_rules_proposal | 1.00 |
| enrichment_proposal | 1.00 |
| ml_strategy_complex | 0.96 |
| schema_analysis | 0.84 |

## Tabelul 3. Validitate structurala (schema asteptata de agent) [0-1]

| Sarcina | llama3.3 |
|---|---|
| analysis_interpret | 1.00 |
| analysis_proposal | 1.00 |
| catalog_batch | 1.00 |
| catalog_column_simple | 1.00 |
| dq_report | 1.00 |
| dq_rules_proposal | 1.00 |
| enrichment_proposal | 1.00 |
| ml_strategy_complex | 1.00 |
| schema_analysis | 1.00 |

## Tabelul 4. Latenta medie per sarcina si model (ms)

| Sarcina | llama3.3 |
|---|---|
| analysis_interpret | 10600 |
| analysis_proposal | 81478 |
| catalog_batch | 23215 |
| catalog_column_simple | 6357 |
| dq_report | 11177 |
| dq_rules_proposal | 34081 |
| enrichment_proposal | 37556 |
| ml_strategy_complex | 8670 |
| schema_analysis | 7804 |

## Tabelul 5. Simularea strategiilor de routing pe datele masurate

Pentru fiecare strategie se alege modelul pe sarcina, apoi se insumeaza valorile masurate (latenta, cost) si se mediaza calitatea. CASCADE include latenta incercarilor esuate sub prag.

| Strategie | Sarcini | Scor semantic | Schema OK | Latenta totala (s) | Cost total (USD) | Apeluri cloud | Modele folosite |
|---|---|---|---|---|---|---|---|
| STATIC | 2 | 0.98 | 1.00 | 46.2 | 0.0514 | 0 | llama3.3 |
| COST_AWARE (modele masurate) | 9 | 0.97 | 1.00 | 220.9 | 0.2455 | 0 | llama3.3 |
| CASCADE (simulat) | 9 | 0.97 | 1.00 | 220.9 | 0.2455 | 0 | llama3.3 |
| toate pe llama3.3 | 9 | 0.97 | 1.00 | 220.9 | 0.2455 | 0 | llama3.3 |

ADAPTIVE nu este simulata aici: necesita invatare online (EMA) pe apeluri reale; rezultatele ei se obtin rulandu-i pe agenti si interogand `llm_router_calls`.
