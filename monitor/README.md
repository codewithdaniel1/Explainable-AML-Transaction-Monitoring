# Local AML transaction monitoring reference

The runner takes a normalized transaction feed, evaluates configured rules and writes an alert queue with the evidence behind each result. Analysts can close or escalate alerts and inspect the recorded review decisions. Run it from the repository root with Python 3.11 or newer. The runner uses Python's standard library and SQLite.

## Run the example

```bash
python3 -m monitor --db .aml-monitor/demo.sqlite3 ingest monitor/examples/transactions.csv --rules monitor/examples/rules.json
python3 -m monitor --db .aml-monitor/demo.sqlite3 alerts
python3 -m monitor --db .aml-monitor/demo.sqlite3 review 1 --status escalated --actor analyst-demo --note "Review requested for demo case"
python3 -m monitor --db .aml-monitor/demo.sqlite3 history 1
```

A new database produces six accepted transactions and three alerts. The alert listing emits one JSON object per line, ordered by alert ID. Use `--status closed` or `--status escalated` to list reviewed alerts and `--limit` to change the default batch size of 100. Replaying the example reports six replayed transactions and zero new alerts. Choose a fresh database to repeat the full exercise.

## Bring your own feed

Supply a UTF-8 CSV with these six columns. Use a single chronological feed per database and stable identifiers across deliveries.

| Column | Format |
| --- | --- |
| `transaction_id` | Unique, stable transaction identifier in this database. Use an opaque ID. |
| `occurred_at` | ISO 8601 datetime with explicit offset, for example `2026-12-01T09:00:00Z`. Optional precision up to microseconds. Converted to UTC. |
| `sender_id`, `receiver_id` | Stable opaque account identifiers. Use the same namespace for both. |
| `amount_minor` | Positive integer in the currency's minor units. Normalize the unit in the source adapter before importing. |
| `currency` | Three uppercase letters. Map your source currency codes to a consistent convention. |

This feed describes posted transfers. Map reversals, corrections, and other payment event types before onboarding a feed. The runner checks the input format and matches replayed IDs against their stored values. A conflicting ID, malformed row, or new transaction earlier than the latest stored timestamp rolls back the batch. Exact duplicates are skipped. Rows at the same timestamp may arrive in separate batches and never contribute to each other's history. For a historical correction or rule backtest, rebuild a separate database from a reconciled, sorted export.

## Detection rules and review

Pass a JSON object containing any combination of these rules. The sample thresholds are for demonstration.

| Key | Configuration | Evidence |
| --- | --- | --- |
| `large_payment` | Map currency codes to minimum amounts in minor units. | Observed amount, currency, and threshold. Currencies absent from the map do not trigger this rule. |
| `fan_in` | `lookback_hours` and `min_counterparties` | How many distinct senders paid the current receiver earlier in the window. |
| `fan_out` | `lookback_hours` and `min_counterparties` | How many distinct receivers the current sender paid earlier in the window. |

All comparisons are inclusive at the threshold. Network windows start at the event time minus the configured lookback and stop strictly before the event time. The example settings produce separate alerts when more than one rule matches a transaction. Each alert retains the matching evidence, the rule configuration used at ingestion and the engine version. Changes to a rules file apply to newly accepted transactions.

An open alert can be closed or escalated once. The database records the operation and its review event in the same transaction. Use an internal case reference in the note. The actor is an operator supplied label. An institutional integration needs authenticated identities and access controls for review and export.

## Reference implementation scope

The goal is a walkthrough someone can run locally and understand from the evidence. The current workflow covers a normalized CSV, configurable rules, a persistent alert queue, and recorded review decisions. The example data and rule settings ship with the repo.

| Area | What we build toward |
| --- | --- |
| Reproducible demo | The quickstart takes a reader from an empty database to known alert counts, a recorded review decision, and a replay that generates zero additional alerts. |
| Explainable detection | Show what triggered each alert, which rule settings were used, and how a threshold change affects the queue on the same sample. |
| Clear evaluation | Keep the notebook as the place to compare ranking and alert workload on SAML-D. A scoring integration can follow if it demonstrates the same feature logic in training and inference. |

The next useful improvement is a repeatable comparison of two rule configurations on the same demo feed. Use separate local databases so both configurations score every transaction in the same order, then compare their alert counts and evidence.

Use the local runner with demo data. Its SQLite database is a single-operator store and can be edited by filesystem users. The example directory `.aml-monitor/` is ignored by Git. Production integrations, access controls, and institutional validation are discussed in the [bank deployment checklist](../docs/BANK_PILOT_CHECKLIST.md).

The [MIT license](LICENSE) covers the runner, its documentation and the example fixtures in this directory.
