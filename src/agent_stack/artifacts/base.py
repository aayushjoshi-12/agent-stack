"""Artifact definitions and the store protocol.

An :class:`ArtifactRef` is the compact pointer the runtime hands to the model instead of the
(potentially huge) payload itself. The bytes live behind an :class:`ArtifactStore`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ArtifactRef:
    """A pointer to a stored artifact, by its id."""

    id: str

    @property
    def uri(self) -> str:
        return f"artifact://{self.id}"


@runtime_checkable
class ArtifactStore(Protocol):
    """Store large payloads and return compact references to them."""

    async def put(self, *, data: bytes, name: str) -> ArtifactRef:
        """Persist ``data`` (``name`` only lends its extension) and return a reference to it."""
        ...

    async def get(self, artifact_id: str) -> bytes:
        """Return the bytes of an artifact; raise :class:`ArtifactError` if missing."""
        ...
