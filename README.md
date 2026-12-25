# AML System Design and Modeling

This repository is an open-source reference for transaction monitoring. It pairs a local detector with a modeling benchmark so readers can run an alert workflow and see how different detection signals affect coverage and review workload. The [monitoring runner](monitor/README.md) accepts a normalized transaction feed, evaluates configurable rules, and records alerts with evidence and analyst decisions.

```bash
python3 -m monitor --db .aml-monitor/demo.sqlite3 ingest monitor/examples/transactions.csv --rules monitor/examples/rules.json
python3 -m monitor --db .aml-monitor/demo.sqlite3 alerts
```

The six-transaction example runs locally with the Python standard library and a SQLite database. It demonstrates one complete workflow from ingestion to alert evidence to a recorded review decision. The [reference implementation scope](monitor/README.md#reference-implementation-scope) describes what belongs in the demo. The [bank deployment checklist](docs/BANK_PILOT_CHECKLIST.md) is a separate reference for readers evaluating how this pattern could fit into an institution.

## Modeling benchmark

This project designs and evaluates an anti-money laundering (AML) transaction monitoring workflow on **9.5 million SAML-D transactions**. Fixed rules, anomaly detection, and account-network signals feed a shared set of features. Three classifiers use those features to rank transactions for investigator review.

The central design decision is what belongs in the review queue. The benchmark compares the standalone detection tracks, a model-ranked queue that scores every eligible transaction, and a combined queue that adds standalone alerts to the model’s alerts. The comparison measures how many additional cases each approach catches and how much review work it creates.

## Design decision

Compare three ways to use detection signals: inspect each track’s alerts on its own, score every transaction with a shared set of features, and measure what happens when the standalone alerts are added to the selected model’s queue.

| Review decision | Evidence from the benchmark |
| --- | --- |
| Which model should anchor the queue? | XGBoost led the training time folds. On the later test, it reached **0.9900 average precision** and **98.0% recall**, catching 1,650 of 1,683 positive labels with 58 false alerts. |
| What did the full feature design add? | On the same test rows, current transaction inputs reached **0.1000 AP** and caught **132 positives**. The full design reached **0.9900 AP** and caught **1,650**. |
| Should the standalone alerts be added wholesale? | Adding all three tracks recovered **11 additional positives** and added **71,076 false alerts**. Keep the XGBoost queue as the benchmark and investigate the misses by payment type and typology. |
| What evidence would a live rollout require? | Validate against documented investigation outcomes, measure coverage across segments and time periods, and set thresholds against actual investigator capacity. |

These results come from the notebook benchmark. The local runner evaluates its own configurable rules and records their evidence.

## Feature design comparison

A controlled XGBoost comparison on the same chronological split found test **average precision of 0.1000** using current transaction inputs, compared with **0.9900** using the full feature design. At each model's validation-selected F1 threshold, the baseline caught **132 of 1,683 positives** with **1 false alert**, while the full design caught **1,650** with **58 false alerts**. The baseline produced 133 alerts and the full design produced 1,708.

The full design adds history, detection-track signals, and current-transaction match indicators together. The baseline uses the current amount, time-derived fields, payment type, currencies, and bank locations. Each model uses its own validation-selected threshold. This comparison measures the combined difference between the feature sets; individual contributions require ablation. The test has been inspected during development, so confirm the comparison on unused data. See the [technical report](docs/TECHNICAL_REPORT.md#current-transaction-inputs-versus-full-feature-design) for the setup and results.

## Repository guide

| File | Purpose |
| --- | --- |
| [Monitoring runner](monitor/README.md) | Run a local alert queue, import a normalized feed, and record review decisions. |
| [Bank deployment checklist](docs/BANK_PILOT_CHECKLIST.md) | See the additional work an institution would need to evaluate this design. |
| [Architecture and workflow](docs/PROJECT_GUIDE.md) | Walk through the scoring path, alert logic, and validation decisions with an engineering or model review team. |
| [Modeling notebook](aml_modeling.ipynb) | Reproduce the analysis or inspect the saved results, diagnostics, and model explanations. |
| [Technical report](docs/TECHNICAL_REPORT.md) | Review the evidence behind the model choice and the tradeoff between coverage and workload. |
| [Technical briefing](docs/AML_Transaction_Monitoring_Expert_Briefing.pdf) | Present the operating patterns, benchmark results, and deployment considerations. |

**Rules, anomaly detection, and network fan-in/out supply signals.** Logistic regression, XGBoost, and EBM each use those signals alongside transaction and account history features. The classifiers score every eligible transaction independently of whether a track raised an alert. See the [architecture diagram](docs/PROJECT_GUIDE.md#architecture-at-a-glance) for the scoring and alert paths.

## Set up the modeling notebook

Use Python 3.11 or newer from the repository folder:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name aml-project --display-name 'Python (AML project .venv)'
```

On macOS, XGBoost may need OpenMP (`brew install libomp`). In VS Code, select **Python (AML project .venv)** as the notebook kernel and run cells from top to bottom. The native EBM explanation graphs use Plotly and are interactive in the notebook. The full-data run needs substantial memory and time because it scores 9.5 million rows with the anomaly model, fits three classifiers in three time folds, and then fits each classifier again.

## Get the data

Download the author's [SAML-D dataset on Kaggle](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml), extract `SAML-D.csv`, and place it at `data/raw/SAML-D.csv`. The author's [dataset repository](https://github.com/BOztasUK/Anti_Money_Laundering_Transaction_Data_SAML-D) describes the fields and cites the original paper. A [public SAML-D mirror](https://huggingface.co/datasets/LordNR/AMLGraphX-SAML-D) is also available; the notebook run in this repository used that mirror's archive. To fetch the same archive without Kaggle sign-in:

```bash
mkdir -p data/raw
curl -L --fail --output data/raw/SAML-D.zip 'https://huggingface.co/datasets/LordNR/AMLGraphX-SAML-D/resolve/main/SAML-D.zip?download=true'
unzip -p data/raw/SAML-D.zip SAML-D.csv > data/raw/SAML-D.csv
```

The downloaded archive used for this project has SHA-256 `3abd02c11143e395f7f0f12224001530ce612f8e3c94db4e49ec11c764ee5e96`; the extracted CSV has SHA-256 `5b71ce2ea7b47fe6f19da1aa151776b04ec74560a852c2c077df91d20b8b4ef9`. The CSV and ZIP are excluded from Git. The raw CSV is about 950 MiB.

## Read the notebook

| Sections | What happens |
| --- | --- |
| **1–4** | Load and explore SAML-D, build past-only transaction and relationship features, then split by time. |
| **5–7** | Run fixed rules, an unsupervised anomaly score, and account-network fan-in/out signals. |
| **8–10** | Combine track signals with base features and compare three models in expanding time folds. |
| **11–13** | Fit final models, select thresholds on validation, evaluate the later test, compare XGBoost with a current-transaction-input baseline, and compare standalone and consolidated track alerts. |
| **14–16** | Audit missed labels, inspect each model’s explanation (including native EBM views), and summarize the result. |

`Laundering_type` describes a scenario and is **excluded from all detection and model inputs** to prevent target leakage. Raw account IDs are used to calculate prior activity, then excluded from model inputs. The benchmark uses fixed rules and direct counterparty counts to evaluate detection signals. Scores rank dataset labels for review; they are neither calibrated crime probabilities nor evidence of actual laundering.
