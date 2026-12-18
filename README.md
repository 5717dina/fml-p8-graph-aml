# P8 · Graph-based AML on the Elliptic Bitcoin transaction graph

Financial Machine Learning (QRM3007.01-00) final project.
Question: does transaction-graph information help detect illicit Bitcoin transactions, and does detection hold after the dark-market shutdown (step 43)?

## Live app
**App URL:** https://forfml.streamlit.app (Streamlit Community Cloud, entrypoint `app/streamlit_app.py`).
**Retraining loop.** The console starts on the frozen model. Under *Model version* the analyst can switch to a retrained version: for step *t*, a random forest with the main model's settings is refit on the training labels (1-34), the investigation outcomes of steps up to *t − d* (they come back *d* steps late; *d* = 1, 2 or 4) and the analyst's Escalate/Dismiss decisions, and the threshold is re-tuned out of sample on the most recent labelled steps (`app/retrain.py`). A scheduled job (`src/build_app_retrain.py`) precomputes this for every test step without analyst decisions; *Retrain now* refits live with them. This is the label-delay scenario of `src/ext_rolling.py`; its threshold rule is simpler, so the app's figures differ slightly (step 43-49 F1 with *d* = 1: 0.60 in the app, 0.635 in the report).

Without an API key the app opens in demo mode: the Report agent uses a fixed template and four demo scenarios (two of them hostile) can be run with one click.

## Layout
| Path | Content |
|---|---|
| `src/config.py` | splits (fit 1-29, validation 30-34, train 1-34, test 35-49), seeds, paths |
| `src/data.py` | loads the three Elliptic CSVs, builds node/edge tables, counts by step |
| `src/models.py` | threshold rule, logistic regression, random forest, 2-layer GCN (undirected, degree-normalised) |
| `src/evaluate.py` | P/R/F1/PR-AUC, F1 by step, step-block bootstrap, top-50 alert precision |
| `src/run_experiment.py` | full experiment, writes `report/results_all_runs.csv`, `report/trials.csv` |
| `src/analysis.py` | main table, H1-H4 tests, PSI drift, figures |
| `src/freeze.py` | picks the app model by validation PR-AUC and writes `app/data/` |
| `src/build_app_retrain.py` | writes the retraining data for the app and runs the scheduled retraining job |
| `app/` | Streamlit AML Investigation Console + LangGraph agents (`agents.md`, `agents.py`, `tools.py`) |
| `figures/`, `report/` | PNG figures (150 dpi) and CSV result tables |
| `tests/` | agent scenarios: `scenarios.md` (7 ordinary, 3 hostile) and `test_scenarios.py` (10/10 pass) |
| `report/prompt_log.md` | prompts used during the project |
| `report/leakage_audit.md` | leakage-auditor review of the results |
| `.claude/` | development team (data-engineer, ml-modeler, leakage-auditor, agent-engineer, app-builder, report-writer) and a `reproduce` skill |

## Reproduce
```bash
pip install -r requirements.txt
# put elliptic_txs_{features,edgelist,classes}.csv.zip in data/raw/elliptic/raw/
#   (from https://data.pyg.org/datasets/elliptic/ or torch_geometric EllipticBitcoinDataset)
cd src
python data.py            # ~1 min
python run_experiment.py  # ~55 min on 4 CPU cores (GCN: 5 seeds x 2 feature sets)
python analysis.py
python freeze.py
python build_app_retrain.py   # ~13 min: retraining data + scheduled job for the app
cd .. && streamlit run app/streamlit_app.py
```
The app reads only `app/data/` and `models/frozen_model.joblib`. It never changes the frozen model; a retrained version is made only when the analyst asks for it.
With `ANTHROPIC_API_KEY` set in `.env`, the Report agent words the draft with Claude from tool facts only; without a key it uses a fixed template. Either way the Drift critic checks every number against the tool outputs.

## Leakage guards
- Split by time step only; no random split, no cross-validation mixing time.
- Hyper-parameters, GCN epochs and every decision threshold are chosen on steps 30-34 with models fitted on 1-29; final models are refit on 1-34. Test steps 35-49 are never used for a choice.
- The time-step column is excluded from the features. Scaling statistics come from the training period only.
- The GCN is trained on a graph that contains only training-period nodes and edges (no edge crosses steps, which is checked: 0 cross-step edges). Unknown-label nodes are used as links only, never in the loss or the metrics.
- The app's graph investigator counts model flags of neighbours, never their true labels.
