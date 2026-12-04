"""Unit tests for :mod:`agent_stack.artifacts`."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_stack.artifacts import LocalArtifactStore
from agent_stack.core.errors import ArtifactError

PAYLOAD = b"\x00\x01binary\xffpayload"


async def test_put_get_round_trip(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    ref = await store.put(data=PAYLOAD, name="blob.bin")

    assert await store.get(ref.id) == PAYLOAD
    assert ref.id.endswith(".bin")
    assert ref.uri == f"artifact://{ref.id}"
    assert ref.uri.startswith("artifact://")


async def test_two_puts_same_name_get_distinct_ids(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    first = await store.put(data=b"first", name="same.txt")
    second = await store.put(data=b"second", name="same.txt")

    assert first.id != second.id
    # Both payloads survive: no overwrite.
    assert await store.get(first.id) == b"first"
    assert await store.get(second.id) == b"second"
    stored = {path.name for path in tmp_path.iterdir()}
    assert {first.id, second.id} <= stored


async def test_malicious_name_does_not_escape_root(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    store = LocalArtifactStore(root)

    ref = await store.put(data=b"evil", name="../evil.txt")

    # The id — not the name — is authoritative; only a safe extension is kept.
    assert ref.id.endswith(".txt")
    assert "/" not in ref.id
    stored_root = root.resolve()
    for path in stored_root.iterdir():
        assert path.resolve().is_relative_to(stored_root)
    # Nothing was written into the parent of root.
    assert not (tmp_path / "evil.txt").exists()


async def test_get_unknown_ref_raises_artifact_error(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    with pytest.raises(ArtifactError):
        await store.get("does-not-exist")
    with pytest.raises(ArtifactError):
        await store.get("../escape.txt")
