# Conditional policy replay v2

This is a paired synthetic diagnostic for the `finite_scenario_worst_case_fallback_gap_v2` rule. It compares the production scheduler with a frozen local copy of the prior 60-second/100-metre threshold decision. It is not an online value-of-information method, a probability model, or a performance claim.

## Reproduce

From the repository root:

```powershell
python experiments/conditional_policy_replay_v2/run_replay.py
```

The v2 file preserves the 15 case IDs and values from `conditional_policy_replay_v1/scenarios.json`, then adds two fixed v2-only diagnostic cases: a 50-metre open-branch gap below the old 100-metre threshold and a case where only the closed branch improves on the unknown fallback. The v1 directory and outputs are not read for rewriting and are not modified by this runner.

Each of 17 cases contributes one row for each policy, including upstream-blocked cases, so the paired denominator is 17 cases / 34 policy rows. The production `synthesize_policy` function generates v2 decisions. The v1 baseline is a traceable implementation of the prior 60-second/100-metre decision rule; route generation, observation arrival, GPS reliability, truth, and replan outcomes remain synthetic abstractions shared by each pair.

`summary.json` records case counts, paired query-offer changes, failure rows, outcome counters, and SHA-256 fingerprints of the v2 input, original v1 input, runner, and production scheduler. Query cost, response latency, observation reliability, and scenario probabilities are not modeled. Therefore the replay describes rule behavior only; it cannot show that more queries are better, that v2 is more efficient, or that field navigation improves.

## Rule

For each modeled outcome `s` in `{verified_open, verified_closed}`, let `d_u` be the shortest-target distance of the unknown fallback. Let `d_s` be the distance of the deadline-feasible, server-verified branch selected under that outcome; if its deadline is infeasible, the policy already uses fallback and its gap is zero. The rule computes:

```text
gap_s = d_u - d_s
G = max_s(max(0, gap_s))
```

Only with complete nonnegative route-distance metrics, shortest objective, and verified candidate routes does `G > 1e-6 m` schedule one manual observation. The `1e-6 m` tolerance is a numeric equality guard, not a calibrated behavioral threshold. A missing/invalid metric or unsupported objective yields `manual_optional`. ETA remains a hard feasibility check against the user-provided deadline; the scheduler does not combine ETA and distance into a weighted goal. No common positive shared prefix means predeparture-only selection. Unknown, late, or invalid reports retain the fallback and server-issued branch credentials still gate route changes.

`G` is a finite-scenario fallback-gap trigger. It is not classical minmax-regret shortest-path optimization: it does not optimize a route over a scenario set against each scenario's ex-post optimum. It also does not estimate expected information value or subtract query cost, latency, or reliability.
