"""Start, resume and recover runs.

SQLite is the only record of a run. Every stage writes the full state to the
transition log before the next one starts, so after a crash the log says which
stage finished last and what it left behind. That is all recovery needs.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterable
from pathlib import Path

from ..config import get_settings
from ..persistence.store import RunStore
from ..state.schema import AgentMessage, RunState, RunStatus, new_run_state
from .build import build_graph, merged, next_stage

logger = logging.getLogger(__name__)

#: Transition-log marker written each time a run is picked up after a restart.
RECOVERED = "recovered"

#: Restarts allowed without one stage finishing in between. A stage that kills the
#: process (out of memory, say) would otherwise crash the API again on every boot.
MAX_RECOVERIES = 3


def new_run_id() -> str:
    """Short, readable, and unique enough for a run directory name."""
    return uuid.uuid4().hex[:12]


def _invoke(state: RunState, store: RunStore, entry: str = "supervisor") -> RunState:
    """Run the graph from `entry` until it finishes, fails, or pauses for a human."""
    graph = build_graph(store=store, entry=entry)
    final = graph.invoke(state, {"recursion_limit": 50})
    store.record_transition(final, stage="final")
    return final


def prepare_run(
    user_goal: str, csv_path: str | Path, store: RunStore | None = None
) -> RunState:
    """Register a run and stage its data, without executing it.

    Split from `execute_run` so the API can hand back a real run_id immediately
    and let the work happen in the background — a caller that polls the moment it
    gets a 202 finds a real run, not a 404.
    """
    settings = get_settings()
    store = store or RunStore(settings.db_path)

    run_id = new_run_id()
    run_dir = settings.run_dir(run_id)

    # Copy the input in, so the run directory is self-contained and the data hash
    # in the model card refers to something that still exists next month.
    local_csv = run_dir / "raw.csv"
    local_csv.write_bytes(Path(csv_path).read_bytes())

    state = new_run_state(run_id, user_goal, str(local_csv))
    store.create_run(state)
    return state


def execute_run(state: RunState, store: RunStore | None = None) -> RunState:
    """Run the graph over a prepared run to completion (or to a human pause)."""
    return _invoke(state, store or RunStore(get_settings().db_path))


def start_run(
    user_goal: str, csv_path: str | Path, store: RunStore | None = None
) -> RunState:
    """Prepare and execute a run, blocking until it finishes."""
    store = store or RunStore(get_settings().db_path)
    return execute_run(prepare_run(user_goal, csv_path, store), store)


def resume_run(run_id: str, human_answer: str, store: RunStore | None = None) -> RunState:
    """Answer a paused run's question and let it continue.

    It goes back to the Supervisor, with the answer folded into the goal: an answer
    can change the target or the task type, and everything after depends on those.
    """
    settings = get_settings()
    store = store or RunStore(settings.db_path)

    state = store.get_run(run_id)
    if state is None:
        raise KeyError(f"Unknown run: {run_id}")
    if state.get("status") != RunStatus.AWAITING_HUMAN:
        raise ValueError(f"Run {run_id} is not waiting for input (status: {state['status']}).")

    from ..agents.human import resume_after_human

    state["human_answer"] = human_answer
    state = merged(state, resume_after_human(state))
    store.record_transition(state, stage="human_answered")

    return _invoke(state, store)


def recover_run(run_id: str, store: RunStore | None = None) -> RunState:
    """Continue a run whose process died, from the first stage it had not finished.

    The interrupted stage starts over; finished ones do not. Stages read their
    input from the state and overwrite their own files, so repeating one is safe.
    """
    store = store or RunStore(get_settings().db_path)
    state = store.get_run(run_id)
    if state is None:
        raise KeyError(f"Unknown run: {run_id}")
    if state.get("status") != RunStatus.RUNNING:
        raise ValueError(f"Run {run_id} is not interrupted (status: {state['status']}).")

    stages = [stage for _, stage, _ in store.history(run_id)]
    attempts = 0
    while stages and stages[-1] == RECOVERED:
        stages.pop()
        attempts += 1
    entry = next_stage(stages[-1] if stages else "created", state)

    if attempts >= MAX_RECOVERIES:
        error = (f"The server stopped {attempts + 1} times while running '{entry}'. "
                 "Giving up instead of trying it again.")
        state = merged(state, RunState(
            status=RunStatus.FAILED,
            error=error,
            messages=[AgentMessage(agent="graph", content=error, level="error")],
        ))
        store.record_transition(state, stage="fail")
        return state

    state = merged(state, RunState(messages=[AgentMessage(
        agent="graph",
        content=f"The server restarted. Continuing from '{entry}'.",
        level="warning",
    )]))
    store.record_transition(state, stage=RECOVERED)
    return _invoke(state, store, entry)


def recover_runs(run_ids: Iterable[str], store: RunStore | None = None) -> None:
    """Recover runs one at a time, so a restart doesn't start them all at once."""
    for run_id in run_ids:
        try:
            recover_run(run_id, store)
        except Exception:
            logger.exception("Could not recover run %s", run_id)
