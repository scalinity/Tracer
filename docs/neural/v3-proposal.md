# Tracer v3: a calibrated world, a budgeted alert protocol, and TracerNet v3

Draft 2 for external review. Written November 16, 2026 against `main` at `7ac7ca1`.

- Status: designed, not built. Training it needs more GPU hours than the course had, so TracerNet v2 (`docs/neural/spec.md`, `artifacts/tracernet/v2`) is what runs. `docs/neural/spec.md` stays the source of truth for v2 and is not edited. This file governs v3 work and wins where the two disagree about it.
- Owner: Daniel Escalante. Policy table: Karissa Kocourek (read, never changed).
- Deadlines: deck frozen Sunday, December 6, 6 PM ET. Talk Wednesday, December 9.
- Scope: sections 1 to 16 are the talk version, sized to finish before the freeze without cutting anything. Section 17 lists what waits for the paper. Three things wait from the start: a learned decision head, size L, and retraining v3 on the legacy world.
- Spend: OpenAI at most $120.00 after November 16, 2026, authorized by Daniel on that date and enforced by the existing ledger. No other paid API.
- Compute: HiPerGator, 8 or more GPUs at once. The Mac orchestrates and runs nothing heavy.
- Local files: `AGENTS.md`, `CLAUDE.md` and `notes/` exist only in Daniel's Mac clone. They are not on `main`, and nothing in this file depends on them.
- Every number comes from synthetic data: laboratory weeks designed by a language model and simulated by this project's code, with no clinical review. Every output says so.

## 0. Summary

v3 is three changes, each frozen before the next is judged, then one look at data that does not exist yet.

1. World v3: a calibrated simulator, in which late specimens are meant to be mostly exceptions, not schedule arithmetic.
2. Protocol v3: a staff-scaled alert budget enforced by a token bucket, alerts only while there is time to act, and one measure every method is tuned for.
3. TracerNet v3: a network that reads the laboratory's event stream and scores all outstanding specimens of a laboratory jointly. Its alert priority is the expected warning computed from its calibrated probability.

Daniel signs twice: before the rule is fixed (stage 1) and before the fresh set exists (stage 2).

| ID | Decision | Why |
|---|---|---|
| D1 | Fix the world before training | A scratch analysis (section 1.3, unverified) found that 78% of late specimens in a sample of the v2 world had no cause but the schedule. If task V0 confirms it, a model trained there learns timetables. |
| D2 | Budget = alerts per scheduled receiving staff-hour, enforced by a token bucket | A flat 6 per shift gives a 30-specimen-a-day laboratory and a 900-a-day laboratory the same allowance. 65% of late specimens sit in the top volume third, where v2 catches 23.5%. |
| D3 | No alert with under 15 minutes left | An alert at the window's close warns nobody, yet 9.0% of v2's alerts (21.1% at equal weights) fire there. The report's own section on scenarios with no in-budget knob describes how the tie at the close leaves methods silent in busy laboratories. |
| D4 | Knob tuned for the measure on local history, by one procedure for every method | The bucket enforces volume, so the knob no longer has to. Whether one history week is enough is an open question (appendix A). |
| D5 | Primary measure stays the capped mean warning per late specimen, now urgency-weighted | Continuity with preregistration v2. At equal weights it is the same quantity. |
| D6 | Ten comparators, all must be beaten | v2's analytic baselines never saw route or unit. Boosted trees were cut from v2. v2 is compared both frozen and retrained. |
| D7 | One calibrated probability head. The alert priority is expected warning computed from it | The simplest decision rule that matches the measure. A learned decision head is the riskiest piece to build and waits for the paper. |
| D8 | Size is measured: S against M for the talk, L after it | v2's ablations did not show capacity helping. Each arm ran only 733 steps, and Phase 2's members were still improving at epoch 20, so that evidence is weak in both directions. |
| D9 | Two fresh sets planned from the start | The talk spends set A. A paper that changes anything needs set B. |
| D10 | A pre-registered relevance margin | With about 800 laboratories a half-minute gain is "significant". A clear gain is at least 2.0 minutes and 5%. |
| D11 | A home-ground guardrail: v3 must be no worse than v2 frozen under World v2 and v2's own rule | So a win cannot be read as an easier test. It is a pass or fail condition. |
| D12 | Daniel signs before stage 1 merges and again before fresh set A exists | Stage 1 fixes the measure, the budget level, the 15-minute floor, the margin and the world constants: the choices most likely to look tuned. |
| D13 | Benchmark first. Training and scoring budgets follow from it by rule | v2's ablations used 73.7 compute-hours against a 6-hour box, most of it CPU scoring. |

## 1. What the repository shows

### 1.1 Committed results (`results/neural/test_fresh/evaluation.json`, `docs/neural/results-v2.md`)

- Fresh set: 776 laboratory weeks, 3,980,516 scored specimens, 299,827 late (7.56% of those with a clock), 17,853 never received (0.45%), 48,888 shifts, 6.13 late per shift. The 6.4 often quoted is the spent `test` set's (316,182 in 49,266 shifts).
- TracerNet v2 at 6 alerts per shift: capped mean warning 23.3 min at 3-2-1 weights and 12.8 at equal weights, against 13.6 and 8.3 for the local analytic refit and 7.6 for the window rule. Every median is 0.
- Where v2's alerts went, by arithmetic on the committed counts (alerts, false alerts, caught). 3-2-1 weights: 281,763 alerts, 141,794 on on-time specimens (50.3%), 114,523 on late specimens with warning (40.6%), 25,446 on late specimens with no warning (9.0%). Equal weights: 245,263 alerts, 49.5% on-time, 29.4% with warning, 21.1% with none. By the code's definitions an alert on a late specimen that is not counted as caught fired at the tick the window closed. v2 catches 38.2% of late specimens at 3-2-1 and 24.0% at equal weights.
- Laboratories with no in-budget knob at 6 per shift: TracerNet 1 (3-2-1) and 133 (equal) of 776. Analytic refits 18 and 265. Window rule 265. At 1 per shift: TracerNet 104 and 541, analytic 222 and 637, quantile rules 0 to 3.
- By volume third, 3-2-1 weights: low 26,100 late, 98.9% caught. Middle 77,730, 54.8%. High 195,997 (65.4% of all late), 23.5% caught, and 7.7% at equal weights.
- 288,635 of 299,827 late specimens (96.3%) have windows of 2 hours or less. 236,734 (79.0%) are on courier routes.
- AUROC at 30 minutes 0.955. Brier 0.0456 and 0.0311 at 30 and 60 minutes.

### 1.2 Code, ablation and cost facts

- TracerNet v2: rung C, width 128, three seeds, about 0.42 million parameters each (5.08 MB for three members). Inputs are hand-built aggregates, three 36-lag count series through a small temporal convolution, and 16 batch-mate tokens.
- Ablations on validation (`results/neural/REPORT.md` section 6, a quarter of validation): linear model 20.94 min, rung A 22.06, B 22.18, C 22.25. No context 20.71. Encoders without aggregates 22.09. Scenario count against replicate count: 21.99 to 22.18 across four designs. Every arm took the same 733 gradient steps, and `results/neural/limits.md` says the arms compare designs under a short, equal budget, not at convergence.
- Phase 2 (`docs/neural/phase2-log.md`): 20 epochs of 20 million samples moved the validation mean from 16.48 to 16.78. The shift ranking term added 0.06 and two more seeds 0.01. The log says most members were still improving at epoch 20.
- Read together: capacity, context encoders, more scenarios and longer training were not shown to help in the v2 world. None was shown not to.
- Compute on record: the ablations used 73.7 hours against a 6-hour box, most of it CPU scoring. A v2 member trained 20 epochs of 20 million samples in 95 to 101 minutes on one B200. v2's one look took 4 hours 45 minutes on 32 CPUs for 776 laboratories.
- The analytic baselines group by specimen type, six-hour block and priority (`src/pipeline/intervals.py`). Neither sees route or unit.
- The alert rule (`src/pipeline/neural_eval.py`): one alert per specimen at the first tick its harm crosses a per-laboratory threshold. The threshold is set by bisection on the history replicate from alert volume alone. Ticks run 5, 10, ... up to and including the window. Every probabilistic method's risk is 1 at the window.
- Scheduled disruptions are realized at the configured weekday and clock time in every replicate (`src/sim/disruptions.py`, `_scheduled`), so the history replicate and every scored replicate share them to the minute. Only instrument downtimes are drawn per replicate. Whether any model exploits this is untested.
- HiPerGator scripts (`docs/neural/hpg/`) use account `cai6734`, QOS `cai6734-b` for CPU jobs, partition `hpg-b200`, project folder `/blue/cai6734/daniel.escalante/tracer`, and Python at `/blue/cai6734/daniel.escalante/envs/tracer314/bin/python`. No other account appears in the repository.
- OpenAI ledger: $73.22 spent of a $136.43 cap. T1 cost $6.81 for 950 briefs ($0.00717 each) and kept 776 (81.7%). The pilot (`results/neural/generation/pilot.md`) measured $0.0072 per accepted scenario for `terra-low` and $0.0175 for `sol-medium`.

### 1.3 Unverified scratch analysis

Everything in this subsection is scratch analysis by Claude in the drafting session of November 16, 2026: uncommitted scripts and a re-implementation of the alert rule, run on a seeded sample of 300 train scenarios from the Mac clone's `data/sim/train` (history replicate 0, scored replicates 1 and 2, 1,124,112 scored specimens, 83,093 late). No test, out-of-distribution or fresh data was read. Treat every number and every causal reading here as a hypothesis. Task V0 reproduces each one with committed code over the whole train split, and this section is corrected where one does not reproduce. Nothing here may be quoted in the talk, the README or the report until then.

Measured in the sample:

- Cause of lateness (the simulator's own field): none 78.0%, independent fault 12.1%, congestion 7.7%, disruption 2.2%.
- 60-minute-window specimens on courier routes were 65.5% of all late specimens and were late 59.5% of the time (median transit 72.5 min). The same windows by tube were late 6.0% of the time.
- Unit, route, window and priority cells whose undisrupted on-time rate was below 90% held 28% of short-window specimens and 76% of all late specimens. Cells below 50% held 57%.
- 35.7% of laboratories had more than 6 late specimens per shift, and they held 75.8% of all late specimens.
- Perfect foresight at a flat 6 per shift: capped mean 42.0 min with 56.7% of late specimens caught. If every late specimen were alerted at its first tick: 66.2 min.
- A local empirical survival table (unit, route, type, priority, six-hour block, from the history replicate) under the re-implemented rule: 14.3 min at 3-2-1 weights and 8.0 at equal. With route-blind groups: 11.8 and 6.5. With no alert at the window's close: 17.0 and 16.9. With the score p_miss times capped remaining warning: 19.5 and 21.8.
- Scheduled receiving staff-hours per week: median 320, mean 401, correlation with volume 0.72. One alert per eight staff-hours gave a mean of 2.4 alerts per 8-hour shift (10th percentile 1.2, 90th 4.5).

Projected, not measured:

- Rule W1 below with a 90% floor and a 10% residual would bring the late share to about 2.3% and late specimens per shift to about 2.1 (median 1.5, 90th percentile 4.6), with 2% of laboratories above 6 per shift.

Inferred, not tested:

- The no-knob effect of section 1.1 is why v2 trails the quantile rules at 1 alert per shift: the quantile rules are the only methods still alerting in most laboratories there.
- A richer history encoder than v2's could learn disruption times from the history replicate.
- Most of the room to improve the measure lies in the rule and the world, not in the network.

## 2. Goal, claim, non-goals, and how the talk shows it

Goal. A v3 that is measurably better than TracerNet v2 and every baseline at warning staff about late specimens under a fixed interruption budget, on laboratory weeks none of them has seen, by a rule fixed in advance.

The claim, if earned: "On a fresh set of synthetic laboratory weeks, at one alert per receiving staff member per shift, v3 warned about late specimens N minutes earlier on average than the best alternative, which was X. On v2's own test it was no worse than v2."

How the talk shows it (default, open for review): two slides, one idea each.

1. v2's own test rerun on new laboratories (World v2, v2's rule): the analytic refit, v2 and v3. This is guardrail G6. Its numbers sit on the old axis beside 13.6 and 23.3.
2. The corrected test (World v3, Protocol v3): the same three methods. One line says the scale differs because the test changed.

The two axes are never merged, and v2's old 23.3 is never placed on the new one.

Non-goals: no change to the policy table. No real or workplace data. No live system. No new paid API. The demo stays static.

## 3. World v3 (`src/sim/world_v3.py`, `config/world_v3.yaml`)

A deterministic transform of a scenario, applied at simulation time, plus one change to how disruptions are realized. The frozen library file is untouched. A scenario without `world: 3` simulates byte for byte as today, and a test holds that. The constants chosen in 3.4 are part of stage 1 and need Daniel's sign-off.

### 3.1 W1: mix feasibility

A laboratory does not send a 60-minute specimen down a route that takes 100 minutes as routine practice. Its collection manual says to refrigerate or preserve. The scratch analysis suggests the v2 library often does not respect this.

- Clean transit. For each scenario build a clean copy: no disruptions, no instrument downtime, every fault rate and `missed_round_rate` at 0. Simulate replicates 95 to 98 (reserved) for 7 days each with the existing engine. For unit u and window W in {60, 120}, q_u(W) is the share of the unit's clean specimens received within W minutes, over all its routes and priorities. With fewer than 50 clean specimens, pool over units sharing the unit's route.
- Rule. If q_u(60) < q_min, move a share (1 - eta_u) of the unit's weight on `urine_room_temp` and `body_fluid_room_temp` to their counterparts. If q_u(120) < q_min, do the same for `bal_room_temp`, and mark `tissue` as always stat for that unit when the laboratory has an on-call runner and the unit's courier route is not an off-site van.
- Counterparts: `urine_room_temp` to `urine_boric_acid` for clinic units and `urine_refrigerated` otherwise. `body_fluid_room_temp` to `body_fluid_refrigerated`. `bal_room_temp` to `bal_refrigerated`. Tissue has none.
- Residual. eta_u is the unit's non-compliance share, Beta(2, 18) with mean 0.10, from `SeedSequence([master_seed, scenario_index, 97, unit_index])`. It is fixed per scenario, so chronic non-compliance is a stable trait a method may learn from history.
- Simulator support, gated on `world: 3`: `units[].mix_override` (12 absolute weights) replaces base times tilt, and `units[].stat_keys` forces stat priority for listed mix keys.

### 3.2 W2: fault rates

`not_dispatched_rate`, tube `lost_rate` and courier `lost_rate` are multiplied by kappa_loss. `stalled_rate` and `misroute_rate` by kappa_delay. The v1 configuration says its fault rates were inflated so a 12,000-specimen dataset held enough examples. v2 inherited that scale.

### 3.3 W3: disruptions are drawn per replicate

For a scenario disruption with `recurs_daily: false`: it occurs in a replicate with probability 0.7. Its day is drawn uniformly from scored days of the same class (weekday or weekend) as the configured day. Its start is the configured clock time plus Uniform(-90, +90) minutes. Its duration is multiplied by a lognormal with sigma 0.25. A `recurs_daily: true` disruption stays daily with a start jitter of plus or minus 15 minutes. Draws come from a new named stream of `SeedSequence([master_seed, scenario_index, replicate])`. After this, the history week no longer shares one-off disruption times with the scored weeks.

### 3.4 Calibration, once, on train scenarios only

`python -m src.sim.world_v3 calibrate` runs a seeded 600-scenario sample of train on replicate 99 over the grid q_min in {0.85, 0.90, 0.95}, eta mean in {0.05, 0.10, 0.15}, kappa_loss in {0.15, 0.25, 0.40}, kappa_delay in {0.5, 1.0}. It picks the cell with the smallest sum of squared log distances to the three target midpoints below, writes the whole grid to `results/neural/v3/world/calibration.md`, and fixes the values in `config/world_v3.yaml`. It reads label statistics only. No model output enters.

| Target on train plus validation, replicates 1 and 2 | Band | Midpoint | Source |
|---|---|---|---|
| Never-received share of specimens with a clock | 0.05% to 0.20% | 0.10% | assumed, bounded by cited anchors (appendix B: Messinger 2017, 2019) |
| Late share of specimens with a clock | 1.5% to 3.5% | 2.5% | assumed. No published rate for transit-window breaches was found |
| Share of late specimens that are schedule-only in units below q_min | at most 30% | 20% | assumed |
| Late specimens per 8-hour shift, pooled | 1.0 to 3.0 | reported | follows from the above |
| Scenarios passing spec section 5.10's KPIs, breach-share floors removed | at least 97% | reported | existing KPIs |

If the chosen cell misses a band, extend each grid axis by one step once. If it still misses, proceed with the closest cell and mark the miss in red at the top of the stage 1 pull request, where Daniel decides.

### 3.5 What World v3 does not fix

Windows, tiers and the clock are Karissa's. Lognormal durations, the 5-minute scoring clock and the absence of any scan between collection and receipt stay. A robustness panel after the talk varies the tail, pace and disruption strength (section 17).

## 4. Protocol v3 (`src/pipeline/protocol_v3.py`, binding on every method)

### 4.1 Clock and eligibility

- Ticks are the laboratory's 5-minute clock: T_j = day 0 00:00 plus 5j minutes. A specimen's first tick is the first clock tick at least 5 minutes after its collection.
- Specimen i, collected at c_i with window W_i, is eligible at T_j when c_i + 5 <= T_j <= c_i + W_i - 15, it has no receipt scan at or before T_j, and it has not been alerted. The 15 minutes is the repository's `GOOD_WARNING_MIN`, fixed in the v1 evaluation.
- At most one alert per specimen. Only scored specimens with a clock are dispatched and counted.

### 4.2 Budget: a token bucket per laboratory

- s(T) is the scheduled receiving staff at T from the roster (shift pattern, weekday or weekend, shift). It is the schedule a laboratory knows, never the realized staffing.
- Tokens accrue at rho times s(T) per hour. Capacity C(T) = max(1, 8 times rho times s(T)): one shift's allowance. The bucket starts at C/2 at day 0 00:00 and is clipped to capacity when staffing drops.
- An alert costs one token. No token, no alert.
- Levels reported: rho in {0.0625, 0.125, 0.25, 0.5} per staff-hour, and for continuity a flat bucket of 0.75 tokens per hour with capacity 6 (the old 6 per shift).
- Primary level rho*: the value in {0.0625, 0.125, 0.25} whose pooled ratio of tokens issued to late specimens on validation under World v3 is closest to 1.25 on a log scale. It uses labels and the roster only, is computed once in Phase 0 before any model is trained on World v3, and is signed in stage 1. Expected: 0.125, one alert per staff member per 8 hours.

### 4.3 Dispatch

At each tick in time order: add the accrual. The armed set is every eligible specimen whose priority is at least the knob theta. Sort by priority descending, then earlier window close, then specimen id. Alert down the list while a whole token remains. The alert time is the tick. Every method supplies a priority for each eligible specimen and tick, using only scans stamped at or before the tick, the roster, the history replicate and the policy.

### 4.4 The knob

One knob theta per method, laboratory, weighting and rho. It is chosen on the laboratory's history replicate, with scan-derived outcomes, to maximize the primary measure under the dispatcher. Grid: no alerts, plus the 0th to 100th percentiles in steps of 2.5 of the method's history priorities over eligible ticks. Ties take the larger theta. A history replicate with fewer than 20 late specimens uses a global percentile level per method, weighting and rho, chosen on the train laboratories' history replicates and frozen in preregistration section 6. The procedure is identical for every method.

### 4.5 Measures

- Primary: urgency-weighted capped mean warning. For a late specimen with tier weight w, g = min(c + W - alert time, 120) if alerted, else 0. U = sum(w g) / sum(w) over all late scored specimens of the set, pooled. Co-primary weightings: 3-2-1 and equal. At equal weights this is preregistration v2's measure under the new eligibility and budget.
- Beside it: share of late specimens alerted. Share of alerts on specimens that end late (PPV). False alerts per staff-hour. Never-received specimens alerted. Median warning over all late. The unweighted capped mean under the 3-2-1 policy. The mean over laboratories with at least 5 late specimens. Results by tier, cause class, route kind, archetype and volume third. Every rho. AUROC, AUPRC, Brier and expected calibration error at 15, 30, 60 and 90 minutes of silence.

### 4.6 Intervals

Paired cluster bootstrap over scenario families: 10,000 resamples, seed 0, 95% percentile intervals, every method on the same draws. Pre-registered sensitivity checks, reported and never deciding: resampling stratified by archetype and volume third, and the laboratory-mean form of the primary.

### 4.7 Continuity test

With legacy flags (per-specimen ticks up to the window, volume-only knob, flat 6 per shift, no bucket) the new harness reproduces every baseline number of the committed `results/neural/val/evaluation.json` at 6 per shift to 1e-9. No committed output changes.

### 4.8 The legacy protocol, used only for guardrail G6

Preregistration v2's rule exactly as `src/pipeline/neural_eval.py` implements it for `test_fresh`: per-specimen ticks every 5 minutes through the window; one alert at the first tick where the running maximum of a method's score reaches its knob; the knob set by bisection on the history replicate from alert volume alone, at 6 alerts per 8-hour shift; the capped mean warning per late specimen, a miss counting 0, capped at 120 minutes; the 3-2-1 and equal weightings; the paired bootstrap over scenarios with 2,000 resamples and seed 0. A new split name carries fresh set A simulated under World v2. v3 enters as one more risk method. Its score at a specimen's tick is its frozen priority at the latest laboratory clock tick at or before it, so it is never ahead of the tick and at most 5 minutes behind.

## 5. Methods compared

All run under Protocol v3 with the same history, knob procedure and data.

| # | Method | Fitted on |
|---|---|---|
| B1 | Window rule | nothing |
| B2, B3 | Quantile rule, local and global | history replicate; train |
| B4, B5 | Analytic model, global and local refit, v2's groups | train; history replicate |
| B6 | Analytic model, local, route-aware: type, route id, six-hour block, priority, falling back to type, route kind, priority, then type | history replicate |
| B7 | Empirical survival table, local: unit, route, type, priority, block with the same style of fallback, add-2 smoothing | history replicate |
| B8 | Gradient-boosted trees (XGBoost, histogram method) on v2's rung-A inputs with fingerprint and roster, isotonic calibration on validation | train under World v3, at most 80 million sampled ticks |
| B9 | TracerNet v2, frozen (`artifacts/tracernet/v2`) | as shipped |
| B10 | TracerNet v2r: v2's architecture and Phase 2 recipe C1, three seeds, retrained on the laboratory clock's ticks | train under World v3 |

B8 and B10 train only after stage 1 is signed.

Decision transform. Each probabilistic method (B4 to B10, and v3) uses either risk (w times p_miss) or expected warning (w times p_miss times min(c + W - T, 120) / 120) as its priority, whichever scores higher on validation averaged over both weightings. The choice per method is frozen in preregistration section 6.

## 6. TracerNet v3, talk version (`src/models/tracernet3/`, `src/neural/v3/`)

### 6.1 Idea

v2 scores one specimen at a time from summary features. v3 treats the laboratory at a tick as the unit of computation: it encodes what the laboratory's scans say about its hidden state, then scores every outstanding specimen in one pass, letting them see each other. Everything v2 reads, v3 also reads, so v3 cannot lose for lack of an input.

```mermaid
flowchart LR
  EV["Recent scan events, up to 512, last 8 h"] --> ENC["Context encoder"]
  EN["Entity tokens: units, routes, tube lines, station, desk, laboratory"] --> ENC
  SER["Count series, 5-min and 30-min"] --> EN
  Q["Every outstanding specimen, up to 256, with v2's features"] --> DEC["Specimen decoder: self-attention among specimens, cross-attention to context"]
  ENC --> DEC
  DEC --> H1["Probability head: 125 bins, calibrated p_miss"]
  H1 --> PR["Alert priority: weight x p_miss x capped remaining warning"]
  ENC --> H3["Auxiliary heads: next receipt per route (training only)"]
```

### 6.2 Inputs for one laboratory tick (run r, clock tick T)

- Event tokens: the latest 512 collected, received and accessioned scans with T - 480 min < time <= T. Each carries activity; age (log and linear); unit slot and route slot (indices into this laboratory's roster); unit kind; route kind; specimen variant; window class; tier; priority; for a receipt its transit time and the ratio to the route's history median; for a collection whether the specimen is still silent at T and elapsed over window.
- Entity tokens, at most 40: one per unit, tube line and courier route, plus walk-in, the laboratory tube station, the receiving desk and the laboratory. Each carries roster facts (kind, scheduled round interval this shift, scheduled staff, minutes to the next shift change), live aggregates at that scope (outstanding count, oldest age, receipts in the last 15 and 60 minutes, minutes since the last receipt, recent transit median and 90th percentile), history statistics for that entity from the history replicate, and its 36-lag count series through a shared temporal encoder (v2's `TemporalEncoder`).
- Laboratory series: v2's 6 by 36 five-minute series and a new 4 by 96 thirty-minute series covering 48 hours.
- History fingerprint: v2's 30 numbers as one token.
- Specimen queries: every specimen with a clock that is silent at T, up to 256 per pass (more are chunked against the same context). Each is v2's categorical ids, tests, the full numeric vector and batch-mate tokens, plus its unit and route slots, elapsed minutes and tier weight.
- Leakage rules. Nothing stamped after T, nothing from the truth store, nothing from another scored replicate. No history input is resolved finer than shift and day type, so nothing can memorize a clock-time pattern from the history week.

### 6.3 Network and sizes

| Part | S | M | L (after the talk) |
|---|---|---|---|
| Width, feed-forward | 128, 512 | 256, 1,024 | 384, 1,536 |
| Context encoder layers | 3 | 6 | 8 |
| Specimen decoder layers (self, cross, feed-forward) | 2 | 4 | 6 |
| Heads per attention | 4 | 8 | 8 |
| Parameters, about | 1.4 million | 9.5 million | 29 million |

Pre-norm transformer blocks, GELU, dropout from the search. A specimen's query has its own unit and route entity embeddings added so it can find its entities. Heads:

- H1, probability: v2's 125-bin receipt-time distribution with bins ending at or before the elapsed time masked. p_miss, p_late, p_never and quantiles as in v2.
- H3, auxiliary, training only: per route and tube line, the time to its next receipt (24 bins to 8 hours, plus none) and the receipt count in the next 30 minutes (Poisson). Both targets come from scans.

v3-lite is size M without event tokens. It is a ladder arm and a ready candidate.

### 6.4 Loss

L = NLL(H1) + 2.0 BCE(p_miss) + lambda_aux L_aux, with lambda_aux from the search. NLL and BCE are v2's, per query, weighted by min(1, 60 / elapsed) to the power 0.5 so long-window specimens with hundreds of ticks do not dominate.

### 6.5 Training

- AdamW, weight decay 0.05, 2,000 warmup steps, cosine decay, gradient clipping 1.0, bfloat16 autocast, an exponential moving average of weights (0.999) for evaluation. 48 laboratory ticks per GPU per step. One seed per GPU.
- Sampling: uniform over train (run, tick) pairs with at least one silent specimen.
- Budget: set by the benchmark and the rule of section 9. Arms compared with each other see the same number of laboratory ticks.
- Checkpoints: v2's selection metric, the miss log loss on the `val_sel` laboratories over eligible ticks, every epoch. The best epoch's averaged weights are kept. The Protocol v3 measure is computed once per finished candidate, on full validation.
- Search, on size S at the search budget: learning rate in {1e-4, 3e-4, 6e-4} by dropout in {0.0, 0.1} by lambda_aux in {0, 0.2}. Twelve runs, chosen by the checkpoint metric. S, v3-lite and M then train at the chosen cell.
- Runs: S three seeds, v3-lite three seeds, M five seeds, and one S run on permuted outcomes for guardrail G5.
- Calibration: one temperature on H1 by tick-weighted NLL on at most 3 million validation ticks. Isotonic only if expected calibration error stays above 0.02. The site map follows preregistration v2 section 7's rule.
- Ensemble: the chosen candidate's seeds, averaged distributions.

### 6.6 Scoring for evaluation

GPU, float32, deterministic settings. Probabilities and priorities are rounded to 1e-4 before dispatch, written to hashed Parquet risk tables, and every metric is computed from those tables on CPU. A rerun on the same GPU type must reproduce at least 99.99% of alert decisions.

### 6.7 Choosing the model under test

Validation only. Candidates are the runs finished and scored by gate V1.

- Rule. The candidate with the highest primary at rho*, averaged over both weightings, wins. Within 0.3 minutes of the best, the simpler wins, in this order: v2r; v3-lite; v3 at S; v3 at M; then fewer members.
- Home-ground screen. A candidate is eligible only if, on validation under World v2 and the legacy protocol, its capped mean warning is no more than 1.0 minute below v2 frozen's at both weightings. If no candidate is eligible, the best by the rule is frozen anyway and the stage 2 pull request says in its first line that G6 is expected to fail.
- Whatever wins is frozen as `artifacts/tracernet/v3`. If that is v2r, the report says in its first paragraph that the network is v2's and the gain is the decision rule and the protocol.

## 7. Headroom (`src/pipeline/headroom.py`, validation only)

O1, hindsight bounds under the bucket. Upper: with the week's total tokens, alert the highest-value late specimens at their first eligible tick, ignoring token timing. Lower: the greedy feasible schedule. Every method is reported as a share of the distance from the best baseline to O1.

## 8. Data plan

| Set | Scenarios | Replicates | World | Use |
|---|---|---|---|---|
| Train | the 5,825 train scenarios of `datasets/scenarios-v2.splits.json` | 0 history, 1 to 4 scored | v3 | fitting |
| Validation | the 1,091 validation scenarios | 0, 1 to 3 | v3, and the existing v2 store for the legacy protocol | selection, calibration, Phase 0, the home-ground screen |
| Fresh A | job T2, planner seed 601 | 0, 1 to 3 | v3 for the primary, v2 for G6 | the one look |
| Canary | job T2c, seed 699, 25 briefs | 0, 1 | v3 and v2 | rehearsing the look end to end. Never part of A |
| Fresh B | job T3, seed 701 | | | reserved for the paper. Not generated before its own preregistration |

- `test`, `test_ood` and T1 are spent and are neither read nor simulated.
- Fresh sets use T1's generator settings unchanged (`gpt-6.1-terra`, low effort, Flex, prompt hash `5876a443517f72a4`, six validation layers, one repair) and T1's exclusions against the whole library plus T1 (near duplicates below delta 1.4946, anything within 1.5 delta). The existing signature code is unchanged, so the exclusion is comparable. Simulator indices start at 30001.
- Size of fresh A. Phase 0 measures, on validation under World v3 with no model trained on World v3, the bootstrap half-width h of the difference between the two best of B1 to B7 and B9 at 1,091 scenarios. Required scenarios n = 1,091 (h / 0.75) squared, rounded up to the next 100, at least 800 and at most the ceiling section 9 sets (2,000 unless the benchmark lowers it). Briefs = n / 0.80. Fewer than 600 kept triggers a top-up with seed 603 before anything is scored.

## 9. Compute: benchmark first, budgets by rule

### 9.1 Allocation

The Liu laboratory account Daniel names in the kickoff. If none is named, the account with at least 8 GPUs that `sacctmgr` shows. Fallback: `cai6734` for GPUs with QOS `cai6734-b` for CPU, the only account in the repository. HiPerGator checkouts are clones of `main`, so they never contain the local files.

### 9.2 The benchmark (task in gate V0, before stage 1)

Run on the existing v2 training store named in `docs/neural/phase2-log.md` (confirm it is still on the cluster, else rebuild it from the frozen library). It keeps no weights and computes no outcome metric. It measures and writes to `results/neural/v3/benchmark.md`:

- the batch builder alone: laboratory ticks per second per worker, and at 8 and 16 workers;
- the GPU step alone: forward and backward at S and M, bfloat16, with peak memory;
- end to end: laboratory ticks per second for 20 minutes at each size;
- scoring: GPU laboratory ticks per second forward only; CPU core-hours per laboratory for the v2-style scoring path on clock ticks, over 20 validation laboratories; dispatcher and knob seconds per laboratory.

### 9.3 Rules that turn the benchmark into budgets

- Target: 24 epochs of 1.0 million laboratory ticks for S, v3-lite and M.
- Caps: one M or v3-lite seed at most 12 GPU-hours, one S seed at most 6, one search run at most 1.5.
- If the measured rate would break a cap, the epoch size shrinks to fit, never below 0.25 million. If M cannot fit at that floor, M is not a candidate for the talk and the stage 1 pull request says so.
- v2r keeps its own recipe (20 epochs of 20 million samples, about 1.7 GPU-hours a seed in Phase 2).
- The look's four CPU scoring passes (v2 frozen, v2r and tree features under World v3, v2 frozen under World v2) must finish within 24 hours of wall-clock at the measured rate and the QOS's core limit. If 2,000 laboratories would not, the ceiling of section 8's size rule drops to what fits.
- Each derived number goes into the stage 1 pull request beside the measurement that produced it.

### 9.4 What that bounds

| Work | GPU-hours, at most |
|---|---|
| Benchmark | 3 |
| Search, 12 runs | 18 |
| S, three seeds, plus the permuted control | 24 |
| v3-lite, three seeds | 36 |
| M, five seeds | 60 |
| v2r, three seeds | 5 |
| Boosted trees | 3 |
| GPU scoring: validation, screen, rehearsals, the look in both worlds | 20 |
| Total | about 170 |

On 8 GPUs the M and v3-lite seeds run together in half a day. CPU: at v2's recorded rate of about 0.2 core-hours per laboratory, each validation pass is about 215 core-hours and the look's four passes about 1,000 at 1,300 laboratories. The benchmark replaces these estimates before stage 1.

Every job is submitted with dependencies so chains keep running while the SSH connection is down.

## 10. Preregistration v3 (`docs/neural/preregistration-v3.md`)

Two stages, each signed by Daniel.

Stage 1 fixes the rule. It opens as a pull request at gate V0 and merges only after Daniel signs. It fixes:

- the measure and both weightings;
- Protocol v3 in full, including the 15-minute floor;
- rho* and the ratio that chose it;
- the margin;
- the comparator list;
- guardrails G1 to G6 with their margins;
- World v3's constants, with every target against its band;
- the size of fresh set A and the half-width that chose it;
- the training budget from the benchmark.

Each value that comes from Phase 0 is produced by a rule written in this spec, and the pull request shows the rule beside the value. If Daniel changes a value at sign-off, the change, his reason and the Phase 0 numbers visible at that time go into section 10.4. Before signing he may put four plain-language questions to Karissa, from general practice only: whether one alert per staff member per shift is a tolerable load, whether 15 minutes is the least useful warning, whether units on slow courier loops send unpreserved urine as routine, and how rare a never-found specimen is. The run never waits on her answers.

No model is trained on World v3 before stage 1 merges: not v3, not v2r, not the boosted trees. The benchmark is exempt for the reasons in section 9.2.

Stage 2 names the model. It opens at gate V2 and fills section 6: artifact hashes for v3 and for every fitted comparator (B8, B10), each method's decision transform, the global knob levels, the site-map choice, and the validation table including the home-ground screen. Daniel signs. Fresh set A is planned and generated only after it merges.

### 10.1 The rule

1. Measure: the urgency-weighted capped mean warning per late specimen at rho*, under Protocol v3 and World v3, on fresh set A.
2. Verdict, at both the 3-2-1 and the equal weights:
   - Clear win: the lower end of the 95% interval of v3 minus each of B1 to B10 is above 0, the gain over the best comparator is at least 2.0 minutes and at least 5% of that comparator's value, and every guardrail holds.
   - Small win: every interval is above 0 and every guardrail holds, but the gain over the best comparator is under the margin at either weighting.
   - No win: anything else, including any failed guardrail.
3. Guardrails. G1 to G4 use the 95% interval's unfavorable end, on fresh A under World v3:
   - G1 calibration: Brier at 30 and 60 minutes no worse than the best probabilistic comparator's by more than 0.005.
   - G2 losses: never-received specimens alerted not lower than any comparator's by more than 2 points.
   - G3 urgent tier: tier-1 capped mean warning not lower than the best comparator's by more than 2.0 minutes.
   - G4 precision: PPV not lower than any comparator's by more than 0.02.
   - G5 integrity, checked before the look and blocking: on 200 validation laboratory weeks, deleting every scan after a tick changes no v3 score at or before it. The size-S model trained on outcomes permuted within laboratory scores inside the window rule's interval. The isolation tests pass.
   - G6 home ground: fresh A is also simulated under World v2 and scored by the legacy protocol of section 4.8, with v3 added as one more method. At both weightings, the lower end of the 95% interval of v3 minus TracerNet v2 frozen, in capped mean warning at 6 alerts per shift, is above -1.0 minute. v3 runs as frozen: the weights trained on World v3 and its frozen priority. v2 runs as shipped.
4. Consequences. Clear win: v3 becomes Tracer's primary model. Small win: reported as better by less than the margin, and Daniel decides which model the demo runs. No win: the best existing method stays, v3 is a challenger, and the report names the comparator or guardrail that decided it.
5. All conditions must hold together, so no multiplicity correction is applied.

### 10.2 Beside the decision, never deciding

Every rho and the flat legacy bucket. Results by cause class, tier, route, archetype and volume. Single-seed members of v3. Share alerted, PPV, median. The sensitivity intervals of section 4.6. On the home-ground set: preregistration v2's five baselines, and v2 frozen with the expected-warning transform, which shows what the transform alone does under the old rule.

### 10.3 The seal

- Fresh A does not exist until stage 2 merges.
- Truth sits in a separate store that only `evaluate.py` opens.
- The first scoring writes a lock with the hashes of every artifact, calibration, decision-transform table, `config/world_v3.yaml`, the fresh library and both stores, and the git blob SHAs of `protocol_v3.py`, `neural_eval.py` and `evaluate.py`.
- One look, covering every method, both worlds and every rho in one pass. `looked.json` then refuses another. A crashed run may resume on unchanged inputs, and each attempt is logged.
- Before the look, the identical command runs on the canary and on validation.

### 10.4 What was known when this was written

- v2's fresh-set results, including slices, were read to design Protocol v3. That is why T1 is not reused.
- Section 1.3's scratch analysis came from train scenarios and was unverified when the design was drafted.
- The primary's weighting, the 15-minute floor, the bucket, both margins and G6 were chosen before any v3 model existed.
- World v3's constants were fitted to label statistics of train scenarios.
- Phase 0's comparator numbers on validation were visible when Daniel signed stage 1.
- G6 tests a model trained on World v3 against data from World v2, so it is conservative for v3. A failure there cannot separate that shift from a worse model.

## 11. Ablations: where the gain comes from

On validation, three seeds per arm, equal laboratory ticks where arms train. Descriptive on fresh A after the lock.

| Step | Arm | Isolates |
|---|---|---|
| A0 | v2r, risk priority | the starting point in the new world |
| A1 | v2r, expected-warning priority | the decision rule |
| A2 | v3-lite, its better priority | joint scoring and entity tokens |
| A3 | v3 at M, its better priority | the event stream |
| Size | v3 at S against v3 at M | capacity |

Phase 0's protocol decomposition, on validation in the legacy world, for v2 frozen and every baseline fitted on history: the rule as written, then no alert in the last 15 minutes, then the flat bucket, then the staff-scaled bucket, then the measure-tuned knob, then the expected-warning priority. This shows how much of any gain is the rule.

## 12. Failure modes and what we do

| If | Then |
|---|---|
| v3 beats the baselines but not v2r by the margin | Report that the network added little and the decision rule and protocol did the work. The third bar is "v2 with a budget-aware alert rule". |
| Boosted trees or the route-aware table tie v3 | Report tabular or statistical parity. That is a finding. The demo keeps whichever is simplest. |
| G6 fails | No win. Report both numbers and say that shift and model cannot be told apart until the retraining arm of section 17. |
| Another guardrail fails | No win. Name the guardrail. No repair after the look. |
| The event encoder is not ahead of v3-lite | The rule of section 6.7 picks v3-lite. Nothing is cut. |
| M does not fit the cap | S and v3-lite carry the talk, per section 9.3. |
| World calibration misses its bands | Flagged at the top of stage 1, where Daniel decides. |
| A sign-off is late | Training or generation waits. Code, tests and rehearsals continue. Section 13 gives the latest safe dates. |
| The look crashes | Resume on locked inputs, logged. Never rerun with a change. |
| Spend would pass a job cap | Stop and ask Daniel. |

## 13. Milestones

| Gate | Planned | Done when |
|---|---|---|
| Spec final | Tue Nov 17 | external review folded in, final spec and kickoff issued |
| Build starts | Wed Nov 18 | |
| V0 | Sat Nov 21, 6 PM | World v3 calibrated and simulated; Protocol v3 with its continuity test; the benchmark and its budgets; B1 to B7 and B9 scored on validation; Phase 0 report with section 1.3 reproduced or corrected; stage 1 pull request open |
| Sign-off 1 | Sun Nov 22 (latest Wed Nov 25) | Daniel signs, stage 1 merges |
| V1 | Wed Nov 25, 6 PM | v2r, boosted trees, the search, S, v3-lite and M trained and scored on validation, including the home-ground screen |
| V2 | Fri Nov 27, 6 PM | ladder table; model chosen and frozen; G5 passes; canary and validation rehearsals pass; stage 2 pull request open |
| Sign-off 2 | Sat Nov 28 (latest Tue Dec 1) | Daniel signs, stage 2 merges |
| V3 | Tue Dec 1, 6 PM | fresh A generated, simulated in both worlds and scored once; `docs/neural/results-v3.md` merged |
| Surfaces | Dec 2 to 4 | the two slides, README, demo export if the verdict is a clear win |
| Buffer | Dec 5 | |
| Freeze | Sun Dec 6, 6 PM | nothing after this |

The critical path is three days from sign-off 1 to V1, two to V2, three from sign-off 2 to V3, and two for surfaces. The planned dates leave three days of slack, none of it from cutting scope. The December 2 prototype deadline does not depend on v3: the demo stays on v2's alerts unless V3 has merged.

## 14. Implementation order

One branch and one pull request per row, squash-merged when its checks pass.

1. `spec-v3`: this file, `config/world_v3.yaml` and job entries (unreleased), and `python -m src.pipeline.diagnose_v2`, which reproduces section 1.3 over the train split.
2. `world-v3`: transform, simulator gates, per-replicate disruptions, calibration, tests (World v2 byte-identical; feasibility moves weight only below q_min; history and scored replicates no longer share one-off windows).
3. `protocol-v3`: clock, eligibility, bucket, dispatcher, knob, measures, family bootstrap, continuity test, `rule_v3.py`, and the legacy protocol's new split.
4. `tracernet3-bench`: the batch builder and the network at S and M, enough to time them, and the `bench` command of section 9.2.
5. `baselines-v3`: B6, B7, clock-tick scoring for B9, headroom O1, the Phase 0 report (`results/neural/v3/phase0.md`).
6. `prereg-v3-stage1`: stop for Daniel's sign-off.
7. `tracernet3-model`: losses, training, calibration, ensemble, scoring, HiPerGator scripts, leakage tests. The code may be written while stage 1 waits. Nothing trains.
8. `v3-candidates`: B8, B10, the search, S, v3-lite, M, the ladder, the selection record, the frozen artifact and model card.
9. `prereg-v3-stage2`: stop for Daniel's sign-off.
10. `fresh-a`: plan, dry run, generate and freeze T2 and T2c.
11. `look-v3`: the look, `results-v3.md`, the verdict.
12. `v3-surfaces` and close-out.

## 15. Acceptance criteria

1. No key value in any tracked file. The key tests pass.
2. OpenAI spend after November 16 is at most $120.00 by the ledger. Every job had a dry run.
3. A scenario without `world: 3` simulates byte for byte as before. `scripts/clean_clone.sh` passes and no committed v1 or v2 output changed.
4. `results/neural/v3/world/calibration.md` shows each target against its band, with the grid.
5. One-off disruption windows differ between the history and scored replicates of a scenario. Chronic ones persist.
6. The continuity test reproduces the committed validation baselines to 1e-9.
7. The bucket never issues more alerts than tokens. A property test holds on random inputs.
8. No Protocol v3 alert has under 15 minutes of warning.
9. Every item of section 1.3 is reproduced by committed code or corrected, and the section's banner is updated to say which.
10. `results/neural/v3/benchmark.md` exists, and each training and scoring budget in stage 1 cites the measurement and rule that produced it.
11. Phase 0 reports B1 to B7 and B9 on validation in both worlds, with the protocol decomposition and O1.
12. Stage 1 carries Daniel's sign-off and merged before the start time of the first training job on World v3 data. Benchmark jobs are listed separately.
13. The truth scanners pass on `src/models/tracernet3/` and `src/neural/v3/`. Training reads the observed store only.
14. G5's three checks pass and are logged with hashes.
15. Every ladder arm has three seeds, validation numbers and intervals in `docs/neural/v3-log.md`, including arms not chosen.
16. The model under test follows from section 6.7's rule, its screen and the logged numbers.
17. Stage 2 carries Daniel's sign-off before T2 is planned.
18. The canary and validation rehearsals ran the look's exact command in both worlds.
19. The lock precedes the first fresh inference. `looked.json` exists. One attempt, or logged resumes.
20. `rule_v3.py` reproduces the committed verdict, G6 included, from the committed evaluations. A test checks it.
21. `results-v3.md` opens with the verdict, the synthetic-data notice, and the model's identity in one sentence.
22. Every pull request is merged, with a teaming-log entry, with no agent attribution anywhere.

## 16. Spend

Authorized by Daniel on November 16, 2026: $120.00 for v3 generated data. One dated raise takes the account cap to $193.22, which is $73.22 spent plus $120.00. The margin stays $2.43.

| Job | Cap | Expected | Phase |
|---|---|---|---|
| T2 fresh A, 1,000 to 2,500 briefs | $20 | $7 to $18 | talk |
| T2c canary, 25 briefs | $1 | $0.20 | talk |
| T3 fresh B | $20 | $7 to $18 | paper |
| T2o fresh out-of-distribution set, 350 briefs | $4 | $2.50 | paper |
| W1 second-writer evaluation set, 600 briefs, `gpt-6.1-sol` medium at the pilot's $0.0175 | $15 | $10.50 | paper |
| O5 train expansion, 6,000 briefs, unreleased until section 17's rule fires | $45 | $43 | paper, conditional |

Job caps sum to $105. The other $15 of the allowance is assigned to nothing. Worst case with every job at its top: $92.07.

## 17. After the talk, and a contingency that the plan does not rely on

Paper-grade, under `preregistration-v3b.md` and fresh set B:

- A learned decision head: a second head trained as a budgeted stopping problem, with a token price as an input.
- Size L, completing the S, M, L ladder, and the scaling curves.
- v3's architecture retrained on World v2, which separates shift from model in G6's comparison.
- The fresh out-of-distribution set.
- A robustness panel: the frozen models on re-simulated fresh scenarios with heavier tails, pace 0.8 and 1.25, disruption strength 0.5 and 2 (the designs of spec section 8.11).
- The second-writer and code-random evaluation sets.
- Five independent training runs of v3 and v2r for method-level variance.
- A privileged ceiling: boosted trees given truth-side state, trained on train truth only, never shipped.
- The remaining ablations: no auxiliary heads, no self-attention among specimens, event context 128 to 1,024, no history inputs, train scenarios 1,456 to 5,825.
- More training scenarios (job O5), bought only if that last curve still rises by at least 0.5 minutes from half the train scenarios to all of them.
- Whether v2 exploits the repeated disruption times: v2 frozen on validation with only W3 applied.
- Incident-level alerts, where one alert names a route and covers its specimens.
- A blinded face-validity rating by Karissa, as spec section 8.11 designed it.
- A benchmark release of the simulator, library and harness.

Contingency. The plan above fits its dates as scoped. If a gate still slips past its latest date, drop in this order: the S against M comparison (M alone), then v3 at M (v3-lite carries the talk). Never dropped: World v3, Protocol v3, B6 to B10, both stages and both sign-offs, the seal, G5 and G6.

## Appendix A. Assumptions register

Every item is `source: assumed` unless a citation is given.

- q_min 0.90, the residual Beta(2, 18), and the counterpart map.
- kappa_loss, kappa_delay, and every band in section 3.4.
- Disruption occurrence 0.7, start jitter 90 minutes, duration sigma 0.25.
- The 15-minute floor (the repository's own constant).
- Capacity of one shift and the half-full start.
- The rho levels and the 1.25 target ratio.
- The knob: tuned on one history week's outcomes, with a floor of 20 late specimens for a local knob. At about 2 late specimens per shift a history week holds about 40, so its stability is open.
- The 2.0-minute and 5% margin, and G6's 1.0-minute margin.
- Every architecture size and optimizer value. The search runs on S and its best cell is reused for M.
- The 0.3-minute selection tolerance.
- The caps of 12 and 6 GPU-hours per seed and the 24-hour ceiling on the look's CPU passes.

## Appendix B. References

- Romero-Brufau S, et al. Why the C-statistic is not informative to evaluate early warning scores and what metrics to use. Critical Care 2015;19:285. Basis for reporting alert rate and predictive value with sensitivity.
- Ancker JS, et al. Effects of workload, work complexity, and repeated alerts on alert fatigue in a clinical decision support system. BMC Med Inform Decis Mak 2017;17:36.
- Wong A, et al. External validation of a widely implemented proprietary sepsis prediction model in hospitalized patients. JAMA Intern Med 2021.
- Drew BJ, et al. Insights into the problem of alarm fatigue with physiologic monitor devices. PLoS One 2014;9(10):e110274.
- Messinger BL, Rogers DN, Hawker CD. J Appl Lab Med 2017;2(1):86-91, and Lab Med 2019. Lost-specimen rates in a reference laboratory.
- Ben-David R, et al. Eur J Clin Microbiol Infect Dis 2024;43(8):1639-1644. Processing delay of unpreserved urine cultures.
- No source was found for a tolerable alert rate at a laboratory receiving bench, or for a per-specimen rate of transit-window breaches. Both are assumptions here.
