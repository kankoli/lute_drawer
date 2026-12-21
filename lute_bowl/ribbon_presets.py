"""JSON persistence for named ribbon bowl presets."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def load_presets(path: Path) -> dict[str, dict]:
    try:
        with path.open(encoding="utf-8") as handle:
            presets = json.load(handle)
    except FileNotFoundError:
        return {}
    if not isinstance(presets, dict) or not all(isinstance(value, dict) for value in presets.values()):
        raise ValueError("Expected a JSON object mapping preset names to settings objects")
    return presets


def save_preset(path: Path, name: str, settings: dict) -> dict[str, dict]:
    """Update one preset and return the collection committed to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Lock a stable sibling because replacing the JSON file changes its inode.
    # Closing the handle releases the OS lock, including on process exit.
    with path.with_suffix(path.suffix + ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        presets = load_presets(path)
        presets[name] = settings
        contents = json.dumps(presets, indent=2, sort_keys=True)
        handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                handle.write(contents)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return presets
