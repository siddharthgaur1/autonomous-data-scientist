"""Runs outlive the process that started them.

The agents are stand-ins that only log that they ran, because the subject is which
stages run again after a crash. The crash itself is real: a separate process kills
itself in the middle of a stage.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading

import pytest
from fastapi.testclient import TestClient

from src.graph import build, runner
from src.state.schema import AgentMessage, Artifact, RunState, RunStatus, new_run_state

STAGES = ["supervisor", *build.PIPELINE, "reviewer"]


def fake_agents(crash_in: str | None = None) -> dict:
    """Every agent logs its name; `crash_in` kills the process instead of returning."""

    def make(name):
        def agent(state):
            if name == crash_in:
                os.kill(os.getpid(), signal.SIGKILL)
            update = RunState(messages=[AgentMessage(agent=name, content="ran")])
            if name == "eda":
                update["artifacts"] = [Artifact(path="p.png", kind="plot")]
            if name == "reviewer":
                update["reviewer_verdict"] = "approve"
            return update

        return agent

    return {**build._AGENTS, **{name: make(name) for name in STAGES}}


def ran(state: RunState) -> list[str]:
    return [m.agent for m in state["messages"] if m.content == "ran"]


@pytest.fixture
def agents(monkeypatch):
    monkeypatch.setattr(build, "_AGENTS", fake_agents())


@pytest.fixture
def new_run(store, tiny_csv):
    def make(run_id: str, *stages: str, **fields) -> RunState:
        """A run whose log says `stages` finished, still marked as running."""
        state = new_run_state(run_id, "predict churn", str(tiny_csv))
        store.create_run(state)
        state.update(fields)  # type: ignore[typeddict-item]
        for stage in stages:
            store.record_transition(state, stage=stage)
        return state

    return make


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL")
@pytest.mark.parametrize("crash_in", ["supervisor", "tuning", "reviewer"])
def test_a_killed_run_continues_at_the_unfinished_stage(agents, store, new_run, crash_in):
    new_run("killed")
    crash = (
        "from src.config import get_settings\n"
        "from src.graph import build, runner\n"
        "from src.persistence.store import RunStore\n"
        "from tests.test_recovery import fake_agents\n"
        f"build._AGENTS = fake_agents({crash_in!r})\n"
        "store = RunStore(get_settings().db_path)\n"
        "runner.execute_run(store.get_run('killed'), store)\n"
    )
    died = subprocess.run([sys.executable, "-c", crash], timeout=60, check=False)
    assert died.returncode == -signal.SIGKILL
    assert store.interrupted() == ["killed"]

    final = runner.recover_run("killed", store)

    assert final["status"] is RunStatus.COMPLETED
    # Each stage ran exactly once in all: nothing was lost and nothing repeated.
    assert ran(final) == STAGES
    assert len(final["artifacts"]) == 1
    assert any(crash_in in m.content for m in final["messages"] if m.agent == "graph")
    assert store.interrupted() == []


@pytest.mark.parametrize(
    ("completed", "fields", "expected"),
    [
        ("created", {}, "supervisor"),
        ("human_answered", {}, "supervisor"),
        ("supervisor", {"needs_human": True}, "human_escalation"),
        ("cleaning", {}, "eda"),
        ("reviewer", {"reviewer_verdict": "approve"}, "done"),
        ("reviewer", {"reviewer_verdict": "revise", "retry_stage": "features"}, "features"),
        ("tuning", {"error": "boom"}, "fail"),
    ],
)
def test_next_stage_follows_the_graph(completed, fields, expected):
    assert build.next_stage(completed, RunState(**fields)) == expected


def test_a_stage_that_keeps_killing_the_server_is_given_up_on(agents, store, new_run):
    new_run("poison", "supervisor", "cleaning", *[runner.RECOVERED] * runner.MAX_RECOVERIES)

    final = runner.recover_run("poison", store)

    assert final["status"] is RunStatus.FAILED
    assert "'eda'" in final["error"]
    assert ran(final) == []
    assert store.interrupted() == []


def test_progress_resets_the_restart_count(agents, store, new_run):
    new_run("slow", "supervisor", *[runner.RECOVERED] * runner.MAX_RECOVERIES, "cleaning")
    assert runner.recover_run("slow", store)["status"] is RunStatus.COMPLETED


def test_only_a_running_run_can_be_recovered(store, new_run):
    new_run("paused", "human_escalation", status=RunStatus.AWAITING_HUMAN)
    assert store.interrupted() == []
    with pytest.raises(ValueError, match="not interrupted"):
        runner.recover_run("paused", store)


def test_one_broken_run_does_not_block_the_next(agents, store, new_run):
    new_run("good")
    runner.recover_runs(["missing", "good"], store)
    assert store.get_run("good")["status"] is RunStatus.COMPLETED


def test_the_api_recovers_runs_when_it_starts(monkeypatch, store, new_run):
    from src.api import app as api_module

    new_run("left-behind", "supervisor")
    recovered, seen = threading.Event(), []

    def fake_recover(run_ids, store=None):
        seen.extend(run_ids)
        recovered.set()

    monkeypatch.setattr(api_module, "_store", store)
    monkeypatch.setattr(api_module, "recover_runs", fake_recover)
    with TestClient(api_module.app):
        assert recovered.wait(5)
    assert seen == ["left-behind"]


def test_answering_a_question_keeps_the_log_and_the_artifacts(agents, store, new_run):
    """The answer used to replace the log, and a checkpointer duplicated the artifacts."""
    new_run(
        "asked", "human_escalation", status=RunStatus.AWAITING_HUMAN,
        messages=[AgentMessage(agent="supervisor", content="before the pause")],
        artifacts=[Artifact(path="old.png", kind="plot")],
    )
    final = runner.resume_run("asked", "the churned column", store)

    assert final["status"] is RunStatus.COMPLETED
    assert final["messages"][0].content == "before the pause"
    assert [a.path for a in final["artifacts"]] == ["old.png", "p.png"]
    assert "the churned column" in final["user_goal"]
