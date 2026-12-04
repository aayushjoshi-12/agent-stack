"""Filesystem-backed artifact store.

Bytes are written under ``root/<id>`` where ``id`` is a fresh UUID plus the name's extension.
The stored id — never the caller-supplied ``name`` — determines the on-disk path, so a
malicious name cannot escape ``root``.
"""

from __future__ import annotations

import os
import re
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from agent_stack.artifacts.base import ArtifactRef
from agent_stack.core.errors import ArtifactError

_SAFE_EXTENSION = re.compile(r"^\.[A-Za-z0-9]{1,10}$")


def _safe_extension(name: str) -> str:
    """A leading-dot extension of ``name`` safe to append to a UUID, or ``""``."""
    extension = PurePosixPath(name.replace("\\", "/")).suffix
    return extension if _SAFE_EXTENSION.match(extension) else ""


class LocalArtifactStore:
    """Store artifacts as files beneath ``root``."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        """The directory artifacts are stored under."""
        return self._root

    def _path_for_id(self, artifact_id: str) -> Path:
        """Resolve ``artifact_id`` to a path, rejecting anything escaping root."""
        # ids are UUIDs we generate, but an id may be caller-supplied: never
        # trust it to be a simple filename.
        resolved = (self._root / artifact_id).resolve()
        root = self._root.resolve()
        if not resolved.is_relative_to(root) or resolved == root:
            raise ArtifactError(f"Invalid artifact id: {artifact_id!r}")
        return resolved

    async def put(self, *, data: bytes, name: str) -> ArtifactRef:
        """Write ``data`` to a UUID-named file and return its reference."""
        artifact_id = f"{uuid.uuid4().hex}{_safe_extension(name)}"
        target = self._path_for_id(artifact_id)

        self._root.mkdir(parents=True, exist_ok=True)
        file_descriptor, temp_path = tempfile.mkstemp(dir=self._root, prefix=".tmp-")
        try:
            with os.fdopen(file_descriptor, "wb") as handle:
                handle.write(data)
            os.replace(temp_path, target)
        except OSError as exc:
            Path(temp_path).unlink(missing_ok=True)
            raise ArtifactError(f"Failed to store artifact {artifact_id!r}: {exc}") from exc
        return ArtifactRef(artifact_id)

    async def get(self, artifact_id: str) -> bytes:
        """Return the stored bytes; raise :class:`ArtifactError` if absent."""
        path = self._path_for_id(artifact_id)
        try:
            return path.read_bytes()
        except FileNotFoundError as exc:
            raise ArtifactError(f"Artifact not found: {artifact_id!r}") from exc
