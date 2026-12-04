"""A run left open by a crashed process is marked failed before this process's first run."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from agent_stack.core.run import Run, RunStatus
from agent_stack.persistence.sqlite import SqliteRunStore
from tests.fakes import FakeChatModel, ai
from tests.integration.test_changes import _world
from tests.integration.test_timeline import _say

pytestmark = pytest.mark.integration


async def test_the_first_run_marks_a_crashed_processs_runs_failed(tmp_path: Path) -> None:
    w = _world(tmp_path, FakeChatModel([ai("hi")]))
    store = SqliteRunStore(w.db)  # what bootstrap builds
    w.app.run_manager._run_store = store
    await store.save(Run(id="stale", session_id="old", status=RunStatus.RUNNING))
    await store.save(Run(id="live", session_id="old2", status=RunStatus.RUNNING))
    dead = subprocess.Popen(["true"])
    dead.wait()
    await w.db.execute(
        "UPDATE runs SET metadata_json = ? WHERE id = 'stale'", (json.dumps({"pid": dead.pid}),)
    )

    await _say(w, "s1", "hello")

    stale, live = await store.get("stale"), await store.get("live")
    assert stale is not None and stale.status is RunStatus.FAILED
    assert live is not None and live.status is RunStatus.RUNNING  # its process (this one) lives
