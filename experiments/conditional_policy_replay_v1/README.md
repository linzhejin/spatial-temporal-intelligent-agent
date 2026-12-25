# Conditional policy replay v1

This is an algorithm diagnostic over a fixed synthetic directed fork. It is not
a supplier-data, campus-event, field-truth, or user-behavior evaluation.

## Reproduce

From the repository root:

```powershell
python experiments/conditional_policy_replay_v1/run_replay.py
```

The runner calls the production `agents.conditional_execution.synthesize_policy`
for every case that passes the modeled upstream checks. It writes
`paired_rows.csv` and `summary.json` beside this file. The JSON case set fixes
15 tasks, route edge sequences, objective labels, ETA and distance inputs,
shared-prefix time, one synthetic information event per case, location
reliability, and route-version state before the replay runs. `summary.json`
records SHA-256 fingerprints for the scenario file, this replay script, and
the production scheduler implementation used in that run.

## Paired policies

Every policy sees the same case and event clock. The configured manual check
budget is one attempt per case.

- `adopted_events_only`: the existing confirmed-event route at departure; a
  pending scene report does not change the route.
- `event_driven_baseline`: consume the exact same synthetic report,
  outcome/time, GPS, and version state as both manual-query policies, then
  recompute from the current location. It uses the same response cutoff and
  rejects late reports. The adopted-event-known-at-start baseline is separate
  because its evidence is already available at departure.
- `fixed_manual_query`: ask once in every eligible case, without a materiality
  gate.
- `production_scheduler`: use the production deterministic scheduler, then
  apply the same modeled response, GPS, cutoff, and version gates. Its cutoff
  comes from the production policy's absolute response deadline relative to
  departure, with the production common-prefix cutoff used when no query is
  scheduled.
- `ablation_thresholds_zero`: production scheduler with the distance threshold
  set to zero.
- `ablation_budget_zero`: production scheduler with no manual attempt budget.

`paired_rows.csv` keeps every case for every policy, including conflict and
unreachable cases. `reason_code` and `event_timeline` retain the modeled reason,
response time, outcome, chosen action, and denominator row. `unsafe_open_routes`
counts a synthetic open-branch selection when the JSON ground truth says closed;
`fallback_when_truth_open` counts a synthetic conservative fallback when the
JSON ground truth says open. These are diagnostic counts over constructed
cases, not estimated real-world rates.

The distance threshold sensitivity sweep runs 0, 60, 100, 150, and 250 metres.
The 60-second ETA and 100-metre distance defaults are engineering parameters,
not calibrated scientific thresholds. The scheduler does not assign event
probabilities or subtract query cost/latency from route benefit. The event-
driven baseline consumes no query attempt, and query costs and delays are not
modeled. These policy rows are therefore not a fair efficiency comparison and
must not be used to claim that one policy is superior.

## What this can and cannot show

The replay checks that production scheduling rules can change whether the
manual query is offered under counterexamples for route equivalence, missing
metrics, non-shortest strategy, no shared prefix, late evidence, poor GPS,
version changes, source conflict, and unreachable fallback. A deliberately
incorrect manual open report remains capable of selecting the open branch; the
UI records that as an unverified user report and this replay counts its
synthetic unsafe case.

The route profiles, event times, response, truth, and location states are
hand-authored. The event-driven baseline, route choice, and route-from-current
outcome are abstractions; movement, route search, browser timing, provider
adapters, and independent source lineage are not exercised. Although the
production scheduler is called, this file does not exercise the production
router or full navigation state machine and cannot prove route quality, safe
field behavior, active source acquisition, supplier coverage, or a scientific
performance gain. The adopted-event baseline and user-report policies do not
share an evidence source in cases where a confirmed event is already present,
so those rows describe behavior classes rather than a head-to-head estimate.
Real same-road observations, frozen source provenance, independent field truth,
and database-backed cross-worker token races remain separate evaluation gates.
