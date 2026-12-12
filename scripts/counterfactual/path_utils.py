from __future__ import annotations

from pathlib import Path


def resolve_stored_path(root: Path, stored: str) -> Path:
    """Resolve portable protocol paths without overriding valid absolute paths."""
    path = Path(stored)
    if path.is_absolute() and path.exists():
        return path
    return root / str(path).lstrip("/")
