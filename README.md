# Tracer

Predictive specimen tracking for the clinical microbiology laboratory. Between the collection scan
and the laboratory receipt scan a specimen has no recorded state. Tracer estimates how likely each
in-flight specimen is to miss its stability window, and where it most likely is. It raises a routed
alert while the specimen can still be recovered.

Course project for CAI 5724, AI in Health Design Studio I (University of Florida).
Team: Daniel Escalante and Karissa Kocourek.

The demo is a static phone page on GitHub Pages, <https://scalinity.github.io/Tracer/demo/> (the QR code is `docs/demo/qr.png`):
a link to the 3D demo, the Beat Tracer game, TracerNet's minutes of warning at 1, 2, 4 or 6 alerts a shift, and the
limits. It shows TracerNet's stored results and runs no model. It reads two small data files in the browser and makes
no other request, so it needs no key and no server.

A self-playing version of the 3D bench for the projector, four specimens on time, stalled, lost and never sent, with TracerNet's risk and alerts on held-out specimens like them, is at <https://scalinity.github.io/Tracer/demo/play/> (`docs/demo/play/`, built from `visuals/exhibit-3d` with `npm run build:play`).

How Tracer works, who built which part and the likely questions are explained in one page at
<https://scalinity.github.io/Tracer/explained/> (`docs/explained/index.html`, a single self-contained file that also opens from disk).

Events come from a Claude-generated synthetic dataset, because no public dataset records where a specimen
is mid-transit, when it was received, or that one never arrived at all. Seeded code draws each specimen's
brief and every timing, `claude-haiku-5-5` writes the scan events and the hidden true path, a nine-check
validator accepts or rejects each trail, and the accepted output is frozen with a manifest in `datasets/`.
The dataset is synthetic and had no clinical review. Calibrating against MIMIC-IV was tested and
rejected — it describes a critical-care population whose specimen mix and collection
hours differ systematically from the general laboratory this models, and more data from the same hospital
would not change that. Every parameter is therefore an assumption, drawn from published laboratory
literature and marked as such. The check is in `docs/mimic-demo-findings.md`; no workplace data is used
anywhere.

## Running it

Everything below runs from the frozen dataset, with no API key and no network.

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-neural.txt   # the second file pins the v2 neural pipeline's packages
python -m src.pipeline.store              # load datasets/ into data/store/: an observed file and a truth file
pytest                                    # the unit and integration tests, all offline; many read the store, so it comes first

python -m src.pipeline.intervals          # fit the transit-time distributions -> results/interval_params.json
python -m src.pipeline.recovery           # does the fit recover what the generator planted?
python -m src.pipeline.evaluate           # baselines against the analytic model on the held-out runs, and the alert list
python -m src.pipeline.location_eval      # score the location filter against the hidden truth
python -m src.api.export --run test       # write docs/demo/bundle.json for the demo
python -m src.pipeline.sensitivity      # reweight the held-out runs for other volumes, hours and mixes

node visuals/plan.check.cjs               # the plan's data is consistent
(cd visuals/exhibit-3d && npm install && npm test)   # the 3D exhibit's tests; `npm run dev` serves it
scripts/clean_clone.sh                    # all of this from a fresh clone, failing on a test or a changed output (about 5 minutes)
```

Generating a dataset needs `ANTHROPIC_API_KEY` in `.env` and spends money. The first command prints a table
of briefs and calls nothing; the second prices the full job and stops, and a real run requires `--budget-usd`:

```sh
python -m src.generator.briefs --seed 0 --run 0 --n 200
python -m src.generator.run --seed 1 --runs 30 --n 400 --batch --dry-run --budget-usd 5
```

The first end-to-end results are saved in `results/mvp-nov8.json` (tag `v0.1-mvp`) and are never edited.

Everything regenerates from a seed; no external dataset is required. `notebooks/` holds the one-off
feasibility check that ruled calibration out, which needs the MIMIC-IV demo extract in `data/mimic-demo/`
if you want to re-run it.

The system map opens directly from disk and needs no server: `open visuals/architecture.html`.

## TracerNet, the primary risk model

TracerNet is Tracer's primary risk model: an ensemble of three neural networks in `artifacts/tracernet/v2/`
(`tracernet-v2`). Every 5 minutes while a specimen is unreceived, it estimates the probability that the specimen
misses its window, reading the whole laboratory as well as the specimen: how busy it is, what is waiting and what
traveled together. Alerts go to the specimens with the highest expected harm (that probability times the urgency
tier's weight) within a budget of alerts per shift. The analytic mixture-survival model it replaced is now a
baseline, and its browser code is kept in `docs/demo/survival.js` (tested, not loaded by the demo page); the location
filter is unchanged.

It learns from a second dataset: OpenAI models wrote laboratory-week configurations, frozen in
`datasets/scenarios-v2.jsonl.gz`, and seeded code in `src/sim/` plays each week out into scan events and labels under
the same policy table.

**How it became primary.** The first rule (`docs/neural/spec.md` §8.6) asked for a longer median warning. No method
can pass that here: a missed breach counts as 0 minutes and no method catches half the breaches at 6 alerts per
8-hour shift, so every median is 0, and after the first test look TracerNet stayed a challenger
(`results/neural/REPORT.md`). A second rule, fixed in `docs/neural/preregistration-v2.md` before any new data existed,
measures the capped mean warning at 6 alerts per shift and adds four guardrails: calibration, ranking, false alerts
per alert sent, and never-received specimens alerted. The model was improved on training and validation data only
(`docs/neural/phase2-log.md`), frozen, and scored once on 776 fresh laboratory weeks. It passed every condition. Its
capped mean warning was 23.3 minutes at 3-2-1 weights against 6.3 to 13.6 for the five baselines, and 12.8 at equal
weights against 6.3 to 8.3, with every 95% interval of the difference above 0. The numbers, intervals and surprises
are in `docs/neural/results-v2.md`. It still misses most late specimens at this budget, about half its alerts go to
specimens that arrive in time, and at 1 alert per shift a simple quantile rule warns earlier. This data is synthetic
too: laboratory weeks designed by language models and simulated by this project's code, with no clinical review.

These run offline with the committed artifact. The v2 store in `data/store-v2/` comes from the frozen library
through the pipeline's `simulate` and `store` commands; `export --source legacy_v1` reads the v1 store instead.

```sh
python -m src.neural.pipeline evaluate --split val --artifact artifacts/tracernet/v2   # every baseline and TracerNet on a set -> results/neural/val/
python -m src.neural.pipeline explain --split test --matched   # the explanation checks on the test alerts at 6 alerts per 8-hour shift, from the locked look's risk table -> results/neural/explanations.json
python -m src.neural.pipeline export --source legacy_v1 --artifact artifacts/tracernet/v2   # TracerNet's demo file, docs/demo/neural.json, beside the unchanged bundle
python -m src.pipeline.rule_v2 results/neural/test_fresh/evaluation.json --site-map   # the second rule's verdict on the fresh set's one look
python -m src.pipeline.beside_v2 results/neural/test_fresh/evaluation.json            # the tables reported beside it
python -m src.models.tracernet.predict --split val --budget 6 --explain --out results/neural/predictions/val   # predictions, and alerts with their factors
python -m src.neural.pipeline report                  # results/neural/REPORT.md
```

The test sets are scored under a hash lock; every rerun is listed in `results/neural/test_runs.jsonl`.
`results/neural/test_lock.json` holds the hashes of the look, which ran with `--matched`. A later `evaluate` or
`explain` of `test` or `test_ood` runs only when every hash matches, so it takes `--matched` too. `explain` never
starts a look of its own. The fresh set's one look keeps its lock, run log and evaluation in
`results/neural/test_fresh/`, where `looked.json` refuses a second look.

## Where things live

| Path | Contents |
|---|---|
| `docs/project-spec.md` | Problem, scope, evaluation plan, division of labor |
| `docs/architecture.md` | Components, data model, models, generator, interfaces, build order |
| `docs/submissions/` | Each course milestone as `Milestone N - Title`, in `.docx` and `.pdf`; Milestones 2 and 3 also have a Markdown mirror. Milestone 4 is a LaTeX-built `.pdf` with its `.tex` source and a Markdown mirror |
| `docs/ai-teaming-log.md` | How Claude Code and the Claude API were used: one dated entry per pull request, the API jobs with their costs, and what worked |
| `docs/course/` | Course guidelines and blank templates, unmodified. Only `ai-design-project-guidelines.pdf` (the revised project guidelines) is in the repository; the rest stays local |
| `visuals/architecture.html` | Interactive system map; seed of the Week 15 demo |
| `visuals/exhibit-3d/` | The 3D bench, "The Silent Specimen", with its built `dist/` |
| `config/` | Karissa's policy table as exported (`policy_table.csv`), sources we added (`policy_sources.csv`), the compiled `breach_policy.yaml`, the workflow graph and the generator parameters (`config.yaml`) |
| `datasets/` | The frozen synthetic dataset and its manifest (model, hashes, seed, counts, cost) |
| `src/` | `generator/` (briefs, prompt, validator, batch runs), `pipeline/` (store, fit, evaluate, triage), `models/` (risk, location), `api/` |
| `tests/` | `pytest`: the policy and config loaders, the generator and its validator, the store, the fit, the models, the evaluation and the midterm snapshot |
| `docs/demo/` | The public demo, published by GitHub Pages from `docs/`: `index.html` (the phone page: a link to the 3D demo in `play/`, Beat Tracer, TracerNet's warning at four alert budgets and the limits), `qr.png` (the QR code for the address, written by `python -m src.api.qr`), the two files the page reads, `results.json` (TracerNet's minutes of warning and false alarms at 1, 2, 4 and 6 alerts a shift, from `results/neural/test_fresh/evaluation.json`, written by `python scripts/build_demo_results.py`) and `game.json` (Beat Tracer's specimens and TracerNet's stored alerts, written by `python scripts/build_demo_game.py`), `survival.js` (the survival model's browser code, which the page no longer runs), the 3D bench copy in `exhibit/`, and the data behind them: `bundle.json` (the held-out specimens with their risk, alerts and truth, and a grid of 20 operating points) with its `bundle.schema.json`, `briefs.json` (a template and a Claude search brief for each alert) and `heroes.json` (the showcase stories); `python -m src.api.export`, `python -m src.api.search_briefs` and `python -m src.api.heroes` write them |
| `docs/talk/` | The talk on December 9: the run of show, both speakers' lines in `README.md`, the slide deck `index.html` with its 3D video in `media/`, and the script page `script.html`, published at <https://scalinity.github.io/Tracer/talk/> |
| `results/` | Fitted parameters, the evaluation, the alert list, the location scores, the recovery plot and the midterm snapshot `mvp-nov8.json` |
| `notes/` | Working notes, questions, meeting capture; kept local, not in the repository |
| `data/` | Claude output, the two-file store in `data/store/` and MIMIC extracts (gitignored) |
