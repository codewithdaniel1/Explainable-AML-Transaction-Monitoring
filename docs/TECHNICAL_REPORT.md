# Explainable AML Transaction Monitoring Technical Report

## Recommendation

Use **XGBoost alone as the benchmark review queue**. It led the chronological model comparison and caught **1,650 of 1,683** positive labels on the later test. Adding all standalone track alerts recovered **11 more positives** and added **71,076 false alerts**. Review where those misses concentrate before considering a targeted change to the queue.

The analysis compares logistic regression, XGBoost, and an Explainable Boosting Machine (EBM) on shared inputs, then measures alert overlap to quantify additional coverage and review workload. The recommendation applies to this evaluation. The [architecture diagram](PROJECT_GUIDE.md#architecture-at-a-glance) shows which signals enter the models and where the standalone alert comparison occurs.

## Stage 1: Data profile, features, and time split

The [SAML-D dataset](https://github.com/BOztasUK/Anti_Money_Laundering_Transaction_Data_SAML-D) contains **9,504,852 transactions**, with **9,873 positive labels (0.1039%)**, from October 7, 2022 through August 23, 2023. It includes payment type, amount, currencies, bank locations, account IDs, and a laundering typology. The notebook's EDA shows different positive-label rates across payment methods: 0.6239% for Cash Deposit and 0.0577% for ACH. Within UK-pound payments, the median positive-label amount is about 5,091, below the negative-label median of about 6,047. These observations describe the SAML-D dataset.

Features include current payment facts and counts or averages from **strictly earlier** account activity. Earlier distinct counterparties provide simple fan-in and fan-out network features. Raw account IDs establish relationships but are not direct classifier inputs. `Laundering_type` is reserved for the final coverage audit and is never used to flag or train a transaction.

The notebook uses every row and splits complete days chronologically:

| Period | Dates | Transactions | Positive labels | Positive rate |
| --- | --- | ---: | ---: | ---: |
| Training | Oct 7, 2022–May 18, 2023 | 6,661,223 | 6,774 | 0.1017% |
| Validation | May 19–Jul 5, 2023 | 1,430,805 | 1,416 | 0.0990% |
| Testing | Jul 6–Aug 23, 2023 | 1,412,824 | 1,683 | 0.1191% |

## Stage 2: Three parallel detection tracks

The tracks create **signals for the models** and also produce their own yes/no alerts for a separate evaluation. Their alerts do not filter transactions before modeling: each classifier scores every validation and test row.

### Track 1: Fixed rules

Three readable flags identify cash deposits into accounts with many earlier distinct senders, changed cash-withdrawal amounts, and new cross-border currency-mismatched account pairs. Their thresholds are illustrative and use no outcome labels.

### Track 2: Isolation Forest anomaly score

Two Isolation Forests fit without labels on the first 10% of training days. The original broad `anomaly_score` remains a classifier feature. A second forest uses amount, change from the sender’s earlier usual amount, time, and same-location/currency behavior for standalone alerts. We selected that compact feature set using validation labels. Its alert cutoff is the 99.9th percentile of validation scores, computed without labels.

### Track 3: Account-network fan-in/out

Earlier distinct counterparties yield one-hop network features. The original largest-degree `network_score` remains a classifier feature. The standalone alert score divides the sum of log prior distinct counterparties by one plus the log prior sender–receiver pair count, so repeated activity within one pair is less prominent. We chose this formula using validation labels and set its cutoff at the unlabeled validation 99.9th percentile. This is simple relationship analysis, not multi-hop graph analytics.

The standalone alerts from all three tracks were evaluated on the same later test period. **Caught** means alerted positive dataset labels; **false alerts** means alerted negative labels.

| Track | Alerts | Caught | False alerts | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed rules | 69,708 | 648 | 69,060 | 0.93% | 38.5% | 4.894% |
| Isolation Forest | 1,323 | 45 | 1,278 | 3.40% | 2.67% | 0.0906% |
| Network fan-in/out | 2,075 | 792 | 1,283 | 38.17% | 47.06% | 0.0909% |

Before this alert redesign, Isolation Forest caught 5 positives with 2,340 false alerts (0.21% precision, 0.30% recall, 0.1658% FPR); the network alert caught none with 2,112 false alerts. Both revised tracks improve precision, recall, and FPR on the later test. **The classifier features were held fixed**, so this is an improvement to the standalone alert tracks, not a new XGBoost model.

## Stage 3: Compare three risk-prioritization models

**The three tracks are not the three classifiers.** Logistic regression, XGBoost, and EBM each use the same base transaction features, individual rule flags, the original anomaly score, and the original network features. The alert-focused anomaly and network scores are not model inputs, so the revised track alerts leave all three classifier inputs and metrics unchanged. Three expanding training-time folds select the model family by mean average precision (AP). All three models then fit on the full training period. Each model's validation threshold maximizes F1; the later test period supplies final metrics.

XGBoost won the time-fold comparison with mean AP **0.9127**, versus **0.4636** for EBM and **0.1401** for logistic regression. On the later test period, each model used its own validation-selected threshold:

| Model | Test AP | Precision | Recall | F1 | FPR | Alerts | Caught | False alerts | Missed of 1,683 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.3176 | 44.2% | 29.8% | 0.3557 | 0.0449% | 1,134 | 501 | 633 | 1,182 |
| **XGBoost** | **0.9900** | **96.6%** | **98.0%** | **0.9732** | **0.0041%** | 1,708 | **1,650** | **58** | **33** |
| EBM | 0.7815 | 81.5% | 65.9% | 0.7286 | 0.0179% | 1,361 | 1,109 | 252 | 574 |

## Current transaction inputs versus full feature design

Section 12.1 fits a second XGBoost model using current amount, hour, weekday, payment type, currencies, and bank locations. Both runs use the same chronological train, validation, and test rows, XGBoost settings and class weight. Each selects its own threshold by maximizing validation F1. Direct account identifiers, the target, and laundering typology are excluded from both.

| Test result | Current transaction inputs | Full feature design |
| --- | ---: | ---: |
| Average precision | 0.1000 | 0.9900 |
| Precision | 99.2% | 96.6% |
| Recall | 7.8% | 98.0% |
| F1 | 0.1454 | 0.9732 |
| Alerts | 133 | 1,708 |
| Positive labels caught | 132 | 1,650 |
| False alerts | 1 | 58 |
| Positive labels missed | 1,551 | 33 |

The full design adds account history, detection-track signals, and current-transaction match indicators together. On this test it improves AP by **0.8900** and catches **1,518 more positives**, while producing **57 more false alerts**. The baseline's precision is higher at its validation-selected threshold, with substantially lower recall. This comparison does not isolate the contribution of individual feature groups. The test has already been inspected during development, so it is exploratory and should be confirmed on a fresh period or independent dataset.

## Stage 4: Diagnostic alert comparison

**XGBoost is the selected model and produces 1,708 test alerts.** This section asks what would happen if the standalone track alerts were added to its queue; it does not propose doing so. The **three-track union** alerts when **fixed rules OR Isolation Forest OR network fan-in/out** alerts for a transaction. A transaction flagged by multiple tracks counts once. This union contains **only track alerts**, not XGBoost alerts.

| Combined track alerts | Alerts | Caught | False alerts | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Three-track union** | **72,328** | **1,196** | **71,132** | **1.65%** | **71.1%** | **5.041%** |

The three individual track rows total 73,106 alerts; removing 778 duplicate counts leaves **72,328 unique alerted transactions**. Of those, 1,196 have positive dataset labels and 71,132 have negative labels. Precision is `1,196 / 72,328 = 1.65%`; recall is `1,196 / 1,683 = 71.1%`; FPR is `71,132 / 1,411,141 = 5.041%`.

We then compare track alerts with **XGBoost's own alerts**. Rules find **11 positive labels** that XGBoost missed but add **69,004 false alerts**. Isolation Forest and network fan-in/out each find **zero additional positives** beyond XGBoost, even though their standalone results improved substantially; their true-positive alerts overlap XGBoost’s. Combining all three tracks with XGBoost catches **1,661/1,683 positives (98.7% recall)** but expands the queue to **72,795 alerts** with only **2.28% precision**. This combined queue illustrates the coverage and workload tradeoff; it is not a recommended alert policy.

## Stage 5: Audit misses and explain model scores

XGBoost's **33 missed positive labels** include 10 Cash Deposits, 9 Cross-border transactions, and 4 each of ACH and Credit card. The largest generated-typology gaps are Smurfing (10 misses) and Layered_Fan_Out (8). `Laundering_type` was used only for this post-score audit.

The [notebook](../aml_modeling.ipynb) shows separate model scorecards and explanation charts: logistic regression coefficients and one-row contributions, global and local Tree SHAP for XGBoost, and InterpretML's native EBM global importance, feature effect, and local explanations. These show how each model formed its score; they do not establish whether laundering occurred.

## How to read the metrics

An **alert** is a transaction whose model score or track signal crosses its threshold. A **true positive** is an alerted positive *dataset label*; a **false positive** is an alerted negative label; a **missed positive** is a positive-label transaction without an alert. These terms do not establish criminal activity.

- **AP** summarizes ranking over many thresholds. The test label rate, 0.1191%, is an approximate random-ranking baseline.
- **Precision** is true positives divided by alerts. **Recall** is true positives divided by all 1,683 test positive labels.
- **F1** balances precision and recall at the validation-selected threshold.
- **False positive rate (FPR)** is false positives divided by the 1,411,141 negative-label test transactions. It should be read alongside the absolute alert workload.
- **Additional positives** from a track are labels XGBoost missed but the track flagged. **Additional false alerts** measure the corresponding extra workload.

## Limits and conclusion

XGBoost's 0.9900 test AP reflects the combined inputs and evaluation design in this run. The current-input baseline reaches 0.1000 AP, while the full design reaches 0.9900. The relative contribution of transaction history, rule flags, anomaly scores, network features, and current-transaction match indicators has not yet been isolated. The inputs contain neither the target nor the typology field. The alert redesign improved standalone track detection but did not change the classifiers’ feature values or their scores. Its improvement was selected on validation labels and evaluated on this one later test split; assessment on an unused period would strengthen the evidence. The result applies to this dataset and time split.

## Evaluation priorities

1. **Compare current transaction inputs with the full feature design.** Section 12.1 of the notebook fits a baseline using the current amount, time-derived fields, payment type, currencies, and bank locations. It compares both models using the same rows, XGBoost settings, validation F1 threshold procedure, and metrics. The full design additionally uses current-transaction match indicators, account history, and track signals, so the comparison measures their combined contribution. The test has already been inspected; confirm findings on unused data. The saved comparison reports test AP of 0.1000 for current inputs and 0.9900 for the full design.
2. **Ablate feature groups.** Remove history, rule, anomaly, and network features in turn to measure their incremental contribution. Preserve point-in-time feature construction and report alert counts as well as AP, precision, recall, F1, and FPR.
3. **Evaluate a stronger EBM.** Compare the additive baseline with pairwise interactions, more boosting rounds, and multiple outer bags using the same time folds and evaluation procedure.
4. **Quantify uncertainty and repeat on unused data.** Add day-level and, where appropriate, consecutive-day block bootstrap intervals for AP and recall, and evaluate the frozen designs on a fresh period or independent dataset.
5. **Explore temporal multi-hop features.** Compare past-only path and cycle features with the direct-counterparty baseline before considering a graph neural network.

The workflow benchmarks detection and prioritization on transactions. It does not implement Actimize, Mantas, multi-hop graph analytics, an analyst console, case disposition, or a feedback loop. Real monitoring also needs customer context, investigation outcomes, risk-coverage review, capacity planning, independent validation, data quality controls, and ongoing monitoring. No universal U.S. AML rule prescribes a precision, recall, F1, or FPR target; the [FFIEC BSA/AML Examination Manual](https://bsaaml.ffiec.gov/manual/AssessingComplianceWithBSARegulatoryRequirements/04) describes risk-based monitoring.

**Dataset citation:** Oztas et al., “Enhancing Anti-Money Laundering: Development of a Synthetic Transaction Monitoring Dataset,” *2023 IEEE International Conference on e-Business Engineering*, DOI [10.1109/ICEBE59045.2023.00028](https://doi.org/10.1109/ICEBE59045.2023.00028). The author notes that the distributed dataset is an updated version of the one used in the paper.
