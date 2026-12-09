"""Private staged file bundles for explicitly enabled offline research entrypoints."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def staged_bundle(destination: Path, completion: str) -> Iterator[Path]:
    """Publish complete files without replacement; link the completion marker last.

    All writes finish in a temporary sibling first. Atomic mkdir reserves a fresh destination,
    and same-filesystem hard links publish complete files without overwriting another file.
    Readers must require the completion report. Failed staging leaves no destination; failed
    publication attempts to remove only links belonging to this invocation. Cleanup is
    best-effort: cleanup failure or process termination can leave an incomplete destination,
    requiring a fresh output path or manual recovery. Unsupported filesystems fail closed.
    This utility grants no evidence, training eligibility or execution authority.
    """
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".exposure-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        yield stage
        files = tuple(stage.iterdir())
        if (
            not 1 <= len(files) <= 16
            or completion not in {p.name for p in files}
            or any(not p.is_file() or p.is_symlink() for p in files)
        ):
            raise ValueError("a bounded regular-file bundle and completion report are required")
        destination.mkdir(exist_ok=False)
        owned = []
        try:
            for source in sorted(files, key=lambda p: (p.name == completion, p.name)):
                target = destination / source.name
                identity = source.stat()
                owned.append((target, identity.st_dev, identity.st_ino))
                os.link(source, target)
        except BaseException:
            for target, device, inode in reversed(owned):
                try:
                    current = target.lstat()
                    if (current.st_dev, current.st_ino) == (device, inode):
                        target.unlink()
                except OSError:
                    pass
            try:
                destination.rmdir()
            except OSError:
                pass
            raise
