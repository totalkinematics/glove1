"""Shared output-path validation and atomic file-writing helpers for app CLI and recorder."""

from __future__ import annotations

import contextlib
import os
import stat
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

_UMASK_LOCK = threading.Lock()


def _current_umask() -> int:
    """Read the process umask safely without momentarily widening permissions."""
    with _UMASK_LOCK:
        mask = os.umask(0o077)
        try:
            return mask
        finally:
            os.umask(mask)


def _resolve_write_dest(path: Path, *, label: str = "output path") -> Path:
    """Resolve a live symlink to its canonical target so atomic saves update the target in place
    without replacing the symlink; refuse broken symlinks (including symlink loops)."""
    if path.is_symlink():
        if not path.exists():
            raise ValueError(f"{label} {path} is a broken symlink")
        return Path(os.path.realpath(path))
    return path


def validate_output_path(path: str | Path, *, label: str, suffix: str | None = None) -> Path:
    """Validate an output file path (structure, regular-file type, symlink target, and writability)
    before opening any hardware link. When `suffix` is given, normalize the returned path to end with it."""
    raw = str(path)
    if "\x00" in raw:
        raise ValueError(f"{label} {raw!r} contains embedded NUL byte")
    if not raw or raw.endswith(("/", "\\")) or raw in (".", "..") or raw.endswith(("/.", "\\.", "/..", "\\..")):
        raise ValueError(f"{label} {raw!r} must be a file path, not a directory")
    p = Path(path)
    if p.name in ("", ".", ".."):
        raise ValueError(f"{label} {p} is a directory")
    if suffix is not None:
        if p.exists() and p.is_dir():
            raise ValueError(f"{label} {p} is a directory")
        out = p if p.name.endswith(suffix) else p.with_name(p.name + suffix)
    else:
        out = p
    if out.exists():
        dest = _resolve_write_dest(out, label=label)
        st = os.stat(dest)
        if stat.S_ISDIR(st.st_mode):
            raise ValueError(f"{label} {out} is a directory")
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} {out} is not a regular file")
        if not os.access(dest, os.W_OK):
            raise PermissionError(f"{label} {out} is not writable")
        if not os.access(dest.parent, os.W_OK | os.X_OK):
            raise PermissionError(f"{label} {out}: directory {dest.parent} is not writable")
        return out
    if out.is_symlink():
        raise ValueError(f"{label} {out} is a broken symlink")
    ancestor: Path | None = None
    for parent in out.parents:
        if parent.exists():
            if not parent.is_dir():
                raise ValueError(f"{label} {out} has non-directory ancestor {parent}")
            ancestor = parent
            break
        if parent.is_symlink():
            raise ValueError(f"{label} {out} has broken symlink ancestor {parent}")
    if ancestor is None or not os.access(ancestor, os.W_OK | os.X_OK):
        raise PermissionError(f"{label} {out}: directory {ancestor} is not writable")
    return out


def atomic_write(
    path: str | Path,
    writer: Callable[[IO[Any]], None],
    *,
    mode: str = "wb",
    encoding: str | None = None,
    suffix: str = ".tmp",
    label: str = "output path",
) -> None:
    """Write `path` atomically via a sibling temp file, preserving an existing target's mode or applying
    `0o666 & ~umask` for new files, writing through live symlinks to their canonical target, fsyncing,
    and committing with `os.replace`. Cleans up the temp file on any `BaseException`."""
    p = Path(path)
    dest = _resolve_write_dest(p, label=label)
    try:
        st = os.stat(dest)
    except FileNotFoundError:
        file_mode = 0o666 & ~_current_umask()
    else:
        if stat.S_ISDIR(st.st_mode):
            raise ValueError(f"{label} {p} is a directory")
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} {p} is not a regular file")
        file_mode = stat.S_IMODE(st.st_mode)
    if not dest.parent.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_raw = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=suffix)
    tmp = Path(tmp_raw)
    fh: IO[Any] | None = None
    try:
        os.fchmod(fd, file_mode)
        fh = os.fdopen(fd, mode, encoding=encoding) if encoding is not None else os.fdopen(fd, mode)
        with fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except BaseException:
        if fh is not None:
            with contextlib.suppress(OSError):
                fh.close()
        else:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
