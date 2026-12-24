# Changelog

## [Unreleased]

- Runs survive a restart (#1): on startup the API continues every interrupted run from its first unfinished stage, using the state already saved in SQLite. A stage that takes the server down four times in a row fails the run instead of looping.
- Removed Redis. The checkpointer was written to but never resumed from: an answered run always restarted from the Supervisor. Existing `REDIS_URL` settings are ignored.
- Fixed: answering an escalated run replaced its message log or, with Redis running, listed its artifacts twice.
- Rare positive class (#2): the decision threshold is tuned on out-of-fold training predictions, for F1 or for `FALSE_NEGATIVE_COST`, and saved with the model. On the sample churn data, holdout recall goes from 0.10 to 0.50 and precision from 0.75 to 0.37.
- Leakage audit (#3): each column is scored alone by cross-validation and dropped above 0.995. The correlation check never ran on text targets such as "Yes"/"No"; this one does.
- Fixed: precision, recall and F1 failed on two-class text targets.
- Drift baseline on export (#4): each run writes `reference_profile.json` (decile bins / category shares of the training features, no raw rows), the model card names it, and `python -m src.tools.drift <run_dir> <csv>` scores new data by per-feature PSI (flag above 0.2).

Baseline snapshot as of the portfolio hygiene pass (2026-08-04):

- 11-agent LangGraph pipeline (cleaning -> EDA -> features -> model selection -> tuning -> evaluation -> narrative -> report -> reviewer, with human escalation) taking a CSV + goal to a cleaned dataset, tuned model, PowerPoint report, and Q&A.
- 65 tests across 5 files (agents, API, graph, persistence, sandbox) — solid pre-existing coverage, no gaps found in this pass.
- Real metrics from an actual run are already committed in the README (not invented) — see Results.
