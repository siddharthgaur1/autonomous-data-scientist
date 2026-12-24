"""Feature engineering: propose features with reasoning, build them, drop the bad ones.

Leakage is the failure mode that matters here. A model that gets `total_charges`
to predict churn when `total_charges` is computed from tenure is not a model, it's
a lookup — and it scores beautifully right up until production. So the prompt
names leakage explicitly, and two deterministic checks afterwards drop features
regardless of what the LLM claimed: one for columns that correlate with the target
above 0.98, one for columns that predict it almost perfectly on their own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..state.schema import EngineeredFeature, RunState, TaskType
from ..tools import ml
from ..tools.codegen import generate_and_run, run_dir_for
from .common import describe_frame, load_active_df, log

NODE = "features"

#: Above this |correlation| with the target, a feature is treated as leakage.
#: Genuine predictors essentially never reach it on real data; derived copies of
#: the target always do.
LEAKAGE_THRESHOLD = 0.98

#: A column that reaches this cross-validated score alone is treated as leakage.
#: On scikit-learn's bundled data sets the best honest column scores 0.984 (iris
#: petal width); a column that encodes the target scores 1.0.
SOLO_THRESHOLD = 0.995

#: Rows used to score each column. Plenty to tell 0.98 from 1.0.
SOLO_MAX_ROWS = 5000

_TASK = """Engineer features for this modelling task.

Rules:
- Read the cleaned CSV from the path given below.
- Propose and create features that plausibly help predict the target: ratios,
  interactions, date parts, aggregations, binned versions of skewed columns.
  For timeseries, lag and rolling features are appropriate — but they must only
  use PAST values (shift before rolling), never future ones.
- NEVER create a feature computed from the target column. That is leakage and it
  invalidates the whole run.
- Drop identifier-like columns (unique per row) and constant columns.
- Keep the target column in the output, unchanged.
- Save the result to 'featured.csv' in the working directory (index=False).
- Set `result` to:
  {"features": [{"name": str, "reasoning": str, "kept": bool,
                 "drop_reason": str}, ...]}
  Include both features you created and columns you dropped (kept=false, with a
  drop_reason).

"reasoning" must say why the feature should predict the target. It is shown to a
human who will ask."""


def _leaky_columns(df: pd.DataFrame, target: str) -> list[str]:
    """Columns suspiciously correlated with the target — the leakage backstop."""
    numeric = df.select_dtypes(include=np.number)
    if target not in numeric.columns or numeric.shape[1] < 2:
        return []
    corr = numeric.corr(numeric_only=True)[target].drop(labels=[target], errors="ignore")
    return [str(c) for c in corr[corr.abs() > LEAKAGE_THRESHOLD].dropna().index]


def _solo_predictors(df: pd.DataFrame, target: str, task: TaskType) -> dict[str, float]:
    """Columns that predict the target almost perfectly by themselves.

    Catches what correlation cannot: a category that encodes the target, a group key
    whose rows all share one outcome, a numeric code with no linear trend. Scores are
    cross-validated, so a unique ID, which only memorises, is not flagged.

    Skipped for timeseries, where yesterday's value honestly predicts today's.
    """
    if task not in (TaskType.CLASSIFICATION, TaskType.REGRESSION):
        return {}
    data = df.dropna(subset=[target])
    if len(data) > SOLO_MAX_ROWS:
        data = data.sample(SOLO_MAX_ROWS, random_state=42)
    scores = {
        str(col): ml.solo_score(data[col], data[target], task)
        for col in data.columns
        if col != target
    }
    return {col: score for col, score in scores.items() if score > SOLO_THRESHOLD}


def features_agent(state: RunState) -> RunState:
    """Build engineered features, then enforce the leakage rule independently."""
    df = load_active_df(state)
    run_dir = run_dir_for(state)
    target = state.get("target_column") or ""

    context = (
        f"Cleaned CSV path: {state['clean_df_path']!r}\n"
        f"Target column: {target!r}\n"
        f"Task type: {state.get('task_type')}\n"
        f"Time column: {state.get('time_column')!r}\n\n"
        f"{describe_frame(df)}"
    )

    result, code, messages = generate_and_run(state, NODE, _TASK, context)
    (run_dir / "features_code.py").write_text(code, encoding="utf-8")

    featured_path = run_dir / "featured.csv"
    if not result.ok or not featured_path.exists():
        # Feature engineering is an enhancement, not a prerequisite. The clean
        # data is still modellable, so the run continues on it rather than dying.
        messages.append(
            log(NODE, "Feature engineering failed; continuing with cleaned data.",
                "warning")
        )
        return RunState(current_stage=NODE, messages=messages)

    featured = pd.read_csv(featured_path)
    payload = result.result if isinstance(result.result, dict) else {}

    features = [
        EngineeredFeature(
            name=str(f.get("name", "?")),
            reasoning=str(f.get("reasoning", "")),
            kept=bool(f.get("kept", True)),
            drop_reason=str(f.get("drop_reason", "")),
        )
        for f in payload.get("features", [])
        if isinstance(f, dict)
    ]

    if target not in featured.columns:
        messages.append(
            log(NODE, f"Target '{target}' missing from engineered data; "
                      "keeping cleaned data instead.", "error")
        )
        return RunState(current_stage=NODE, messages=messages)

    leaky = {
        col: f"|correlation| with '{target}' exceeded {LEAKAGE_THRESHOLD}, "
             "which means it encodes the answer."
        for col in _leaky_columns(featured, target)
    }
    task = TaskType(state.get("task_type") or TaskType.UNKNOWN)
    for col, score in _solo_predictors(featured.drop(columns=list(leaky)), target, task).items():
        leaky[col] = (
            f"On its own it predicts '{target}' with a cross-validated "
            f"{ml.primary_metric(task)} of {score:.3f}, which means it encodes the answer."
        )
    if leaky:
        featured = featured.drop(columns=list(leaky))
        featured.to_csv(featured_path, index=False)
        for col, reason in leaky.items():
            # The LLM may have listed it as kept.
            features = [f for f in features if f.name != col]
            features.append(
                EngineeredFeature(
                    name=col,
                    reasoning="Flagged by the automatic leakage check.",
                    kept=False,
                    drop_reason=reason,
                )
            )
        messages.append(
            log(NODE, f"Dropped {len(leaky)} leaking column(s): {', '.join(leaky)}",
                "warning")
        )

    kept = [f.name for f in features if f.kept]
    messages.append(
        log(NODE, f"Engineered dataset has {featured.shape[1]} columns; "
                  f"{len(kept)} features kept, "
                  f"{len(features) - len(kept)} dropped.")
    )

    return RunState(
        clean_df_path=str(featured_path),
        engineered_features=features,
        current_stage=NODE,
        messages=messages,
    )
