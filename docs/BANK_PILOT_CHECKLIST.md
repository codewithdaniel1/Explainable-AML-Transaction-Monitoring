# Bank deployment reference checklist

This checklist is a reference for a hypothetical bank integration. The repository's build scope is a local demo and benchmark. A bank evaluating a similar system could start with **one posted payment rail** and run the detector alongside its existing monitoring. The detector would create a separate queue for evaluation while the existing controls remained in operation.

The [local runner](../monitor/README.md) demonstrates CSV ingestion, duplicate and conflict checks, configurable rules, and review decisions. The items below show what an institution would add to that workflow and how it would evaluate effectiveness on its own activity.

## 1. Get the pilot inputs from the bank

- [ ] **Scope and owners.** Name the financial crime sponsor, data owner, technical owner, and investigator lead. Agree on the payment rail, transaction types, customer segments, historical dates, expected volume, and risks the pilot should cover.
- [ ] **A data dictionary and an approved sample export.** Get stable transaction and account identifiers, event timestamps and time zones, amount, currency and minor units, rail and event status, and control totals for reconciling the feed. Ask how reversals, returns and corrections appear. The six fields required by today's runner are listed in the [input contract](../monitor/README.md#bring-your-own-feed).
- [ ] **Historical coverage and review outcomes.** Request enough earlier transactions to build account history, plus approved historical alert and case outcomes, their decision dates, and the dates when those outcomes became available. Confirm which accounts can be linked and which results are missing or still under review.
- [ ] **Current monitoring baseline.** Obtain the incumbent alert counts, coverage by rail or segment, review and escalation workflow, and investigator capacity. Agree on the metrics and decision criteria before running the comparison.
- [ ] **An approved environment and data handling rules.** Agree with the bank on where processing takes place, who can access the feed and results, and how long each is kept. Start development with demo data and the schema. Process bank records only through the approved environment.

## 2. Build the first bank integration

- [ ] **One source adapter and reconciliation report.** Map the selected feed into the runner's format. Reconcile source, accepted, duplicate and rejected counts, and compare amounts by currency. Record feed IDs and processing checkpoints so the bank can account for missing or duplicate deliveries.
- [ ] **Handle lifecycle events and late data.** Agree on how returns, reversals, corrections, and delayed arrivals affect features and alerts. Support quarantine and controlled replay. Today's runner rejects a new transaction older than its watermark and rolls back the batch.
- [ ] **Version and approve detection scenarios.** Document what each rule monitors, which rows it covers, threshold units and lookback, source fields, owner, approval date, and test cases. The sample thresholds are for the demo. Agree on any product or customer segmentation with financial crime staff.
- [ ] **Connect to the bank's review workflow.** Send an alert ID, reason, observed values and threshold, transaction references, and rule version to a separate pilot queue or existing case platform. Agree on grouping, assignment, closure and escalation. Route any filing decision through the bank's existing authorized process. [FFIEC guidance on alert management and suspicious activity reporting](https://bsaaml.ffiec.gov/manual/AssessingComplianceWithBSARegulatoryRequirements/04).

## 3. Evaluate in a parallel run

- [ ] **Freeze the configuration and evaluation plan.** Tune settings on earlier data, then compare on a later period. Run the detector beside the incumbent over the same eligible feed. Track known coverage gaps and handle investigation outcomes whose labels arrive later.
- [ ] **Measure coverage and workload together.** Report alerts per day, overlapping and unique alerts, cases found per review, investigator time, and outcomes by rail, segment, and detection scenario. Compare at a similar review workload where possible. Report recall only where the outcome coverage supports it.
- [ ] **Review samples from both sides.** Ask investigators to inspect pilot-only alerts and a sample of transactions neither system flagged. Document how cases were chosen and what remains unknown. Historical dispositions alone cannot establish the outcome of every transaction.
- [ ] **Obtain independent review and a pilot decision.** Assign reviewers outside the implementation team to verify the feed mappings, rule settings, replay behavior, and evidence behind the observed results. Capture gaps, owners and follow-up dates. Agree whether to continue the pilot, revise it, or move to a live rollout. [FFIEC examination procedures for monitoring and transaction testing](https://bsaaml.ffiec.gov/manual/AssessingComplianceWithBSARegulatoryRequirements/04_ep).

## 4. Prepare for live operation

- [ ] **Deploy storage and access controls for the actual workload.** Replace or explicitly size the local SQLite setup against the bank's throughput and concurrency needs. Establish authenticated users and service identities, role-based access, encryption, retention and deletion, and an audit log protected from application operators.
- [ ] **Schedule ingestion and monitor the pipeline.** Alert operators on late or missing feeds, reconciliation failures, growing processing lag, and unusual changes in alert volume. Assign an on-call owner and document how to resume processing and reconcile after an outage.
- [ ] **Exercise recovery and change control.** Verify peak-volume processing, backup restoration, safe replay, and rollback of both the software and rule configuration. Document the fallback for monitoring and case review if the detector is unavailable.
- [ ] **Get sign-off before it becomes a relied-on control.** Have the bank's financial crime, technology, security and applicable risk owners approve coverage, review capacity, outstanding limitations, the support plan and release criteria. Schedule ongoing checks and changes through the bank's governance process.

## Add model scoring after the feed and review workflow are established

- [ ] **Start with the current rules as the bank baseline.** If XGBoost or another model improves the outcome at comparable review workload, add a versioned scorer. Reuse point-in-time feature definitions in training and inference, preserve inputs and versions needed to explain a score, and monitor data and alert drift. Have the bank determine which model governance requirements apply. [Federal Reserve, OCC and FDIC model risk guidance](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm).
