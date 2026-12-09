"""Shared output-path validation and atomic file-writing helpers for app CLI and recorder."""

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

_DEFAULT_NAME_MAX = 255
_TEMP_CREATE_ATTEMPTS = 64


def _dir_name_max(directory: Path) -> int:
    """Return the filesystem NAME_MAX for an existing directory, defaulting to 255 bytes."""
    try:
        limit = os.pathconf(directory, "PC_NAME_MAX")
    except (AttributeError, OSError, ValueError):
        return _DEFAULT_NAME_MAX
    return limit if limit > 0 else _DEFAULT_NAME_MAX


def _check_name_length(name: str, *, name_max: int, label: str, out: Path) -> None:
    if len(os.fsencode(name)) > name_max:
        raise ValueError(f"{label} {out}: path component {name!r} exceeds filesystem name limit ({name_max} bytes)")


def _validate_and_resolve(path: str | Path, *, label: str, suffix: str | None = None) -> tuple[Path, Path, int | None]:
    """Validate an output file path in POSIX component order and resolve its write destination.

    Returns `(normalized_out, resolved_dest, existing_mode)` where `normalized_out` preserves the caller's
    path (with `suffix` appended if requested), `resolved_dest` is the canonical target path for atomic
    replacement (resolving live leaf symlinks and any existing-ancestor `..` traversal), and `existing_mode`
    is `stat.S_IMODE` when the target already exists or `None` for a new file.
    """
    raw = str(path)
    if "\x00" in raw:
        raise ValueError(f"{label} {raw!r} contains embedded NUL byte")
    if not raw or raw.endswith(("/", "\\")) or raw in (".", "..") or raw.endswith(("/.", "\\.", "/..", "\\..")):
        raise ValueError(f"{label} {raw!r} must be a file path, not a directory")
    p = Path(path)
    if p.name in ("", ".", ".."):
        raise ValueError(f"{label} {p} is a directory")

    if p.anchor:
        cur = Path(p.anchor)
        parent_parts = p.parts[1:-1]
    else:
        cur = Path(".")
        parent_parts = p.parts[:-1]

    missing_dir: Path | None = None
    missing_tail: list[str] = []
    for part in parent_parts:
        if missing_dir is not None:
            if part == "..":
                raise ValueError(f"{label} {p} contains '..' after non-existent directory {missing_dir}")
            if part != ".":
                missing_tail.append(part)
            continue
        if part == ".":
            continue
        if part == "..":
            nxt = cur / ".."
            try:
                st_up = os.stat(nxt)
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EPERM):
                    raise PermissionError(f"{label} {p}: directory {cur} is not accessible") from exc
                raise
            if not stat.S_ISDIR(st_up.st_mode):
                raise ValueError(f"{label} {p} has non-directory ancestor {nxt}")
            cur = Path(os.path.realpath(nxt))
            continue
        nxt = cur / part
        try:
            lst = os.lstat(nxt)
        except FileNotFoundError:
            missing_dir = nxt
            missing_tail.append(part)
            continue
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EPERM):
                raise PermissionError(f"{label} {p}: directory {cur} is not accessible") from exc
            if exc.errno == errno.ENOTDIR:
                raise ValueError(f"{label} {p} has non-directory ancestor {cur}") from exc
            if exc.errno == errno.ELOOP:
                raise ValueError(f"{label} {p} has symlink loop ancestor {nxt}") from exc
            if exc.errno == errno.ENAMETOOLONG:
                raise ValueError(f"{label} {p}: path component {part!r} exceeds filesystem name limit") from exc
            raise
        if stat.S_ISLNK(lst.st_mode):
            try:
                st_dir = os.stat(nxt)
            except FileNotFoundError:
                raise ValueError(f"{label} {p} has broken symlink ancestor {nxt}") from None
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError(f"{label} {p} has symlink loop ancestor {nxt}") from exc
                if exc.errno == errno.ENOTDIR:
                    raise ValueError(f"{label} {p} has non-directory ancestor {nxt}") from exc
                if exc.errno in (errno.EACCES, errno.EPERM):
                    raise PermissionError(f"{label} {p}: directory {nxt} is not accessible") from exc
                if exc.errno == errno.ENAMETOOLONG:
                    raise ValueError(f"{label} {p}: symlink target exceeds filesystem name limit") from exc
                raise
            if not stat.S_ISDIR(st_dir.st_mode):
                raise ValueError(f"{label} {p} has non-directory ancestor {nxt}")
            cur = nxt
        else:
            if not stat.S_ISDIR(lst.st_mode):
                raise ValueError(f"{label} {p} has non-directory ancestor {nxt}")
            cur = nxt

    if suffix is not None:
        if not p.name.endswith(suffix) and missing_dir is None:
            try:
                st_raw = os.stat(cur / p.name)
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EPERM):
                    raise PermissionError(f"{label} {p}: directory {cur} is not accessible") from exc
            else:
                if stat.S_ISDIR(st_raw.st_mode):
                    raise ValueError(f"{label} {p} is a directory")
        out = p if p.name.endswith(suffix) else p.with_name(p.name + suffix)
    else:
        out = p

    name_max = _dir_name_max(cur)
    for part in missing_tail:
        _check_name_length(part, name_max=name_max, label=label, out=out)
    _check_name_length(out.name, name_max=name_max, label=label, out=out)

    if missing_dir is not None:
        if not os.access(cur, os.W_OK | os.X_OK):
            raise PermissionError(f"{label} {out}: directory {cur} is not writable")
        return out, cur.joinpath(*missing_tail, out.name), None

    leaf = cur / out.name
    try:
        lst_leaf = os.lstat(leaf)
    except FileNotFoundError:
        if not os.access(cur, os.W_OK | os.X_OK):
            raise PermissionError(f"{label} {out}: directory {cur} is not writable")
        return out, leaf, None
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM):
            raise PermissionError(f"{label} {out}: directory {cur} is not accessible") from exc
        if exc.errno == errno.ENAMETOOLONG:
            raise ValueError(f"{label} {out}: filename exceeds filesystem name limit") from exc
        raise

    if stat.S_ISLNK(lst_leaf.st_mode):
        try:
            st = os.stat(leaf)
        except FileNotFoundError:
            raise ValueError(f"{label} {out} is a broken symlink") from None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"{label} {out} is a broken symlink (symlink loop)") from exc
            if exc.errno == errno.ENOTDIR:
                raise ValueError(f"{label} {out} is a broken symlink") from exc
            if exc.errno in (errno.EACCES, errno.EPERM):
                raise PermissionError(f"{label} {out} is not accessible") from exc
            if exc.errno == errno.ENAMETOOLONG:
                raise ValueError(f"{label} {out}: symlink target exceeds filesystem name limit") from exc
            raise
        dest = Path(os.path.realpath(leaf))
    else:
        st = lst_leaf
        dest = leaf

    if stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{label} {out} is a directory")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label} {out} is not a regular file")
    if not os.access(dest, os.W_OK):
        raise PermissionError(f"{label} {out} is not writable")
    if not os.access(dest.parent, os.W_OK | os.X_OK):
        raise PermissionError(f"{label} {out}: directory {dest.parent} is not writable")
    return out, dest, stat.S_IMODE(st.st_mode)


def _open_sibling_temp(directory: Path, *, suffix: str, mode: int) -> tuple[int, Path]:
    """Create a unique short-named sibling temporary file with `os.open(..., O_CREAT | O_EXCL, mode)`."""
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
    for flag_name in ("O_NOFOLLOW", "O_CLOEXEC"):
        flags |= getattr(os, flag_name, 0)
    for _ in range(_TEMP_CREATE_ATTEMPTS):
        candidate = directory / f".tmp-{secrets.token_hex(8)}{suffix}"
        try:
            fd = os.open(candidate, flags, mode)
        except FileExistsError:
            continue
        return fd, candidate
    raise FileExistsError(f"could not create unique temporary file in {directory}")


def validate_output_path(path: str | Path, *, label: str, suffix: str | None = None) -> Path:
    """Validate an output file path (structure, POSIX traversal, name length, regular-file type, symlink target,
    and writability) before opening any hardware link. When `suffix` is given, normalize the returned path to end
    with it."""
    out, _, _ = _validate_and_resolve(path, label=label, suffix=suffix)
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
    """Validate `path` and write atomically via a short-named sibling temp file, preserving an existing target's
    mode or letting the kernel apply the process umask atomically for new files, writing through live symlinks
    to their canonical target, fsyncing, and committing with `os.replace`. Cleans up on any `BaseException`."""
    _, dest, existing_mode = _validate_and_resolve(path, label=label)
    if not dest.parent.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
    # Keep existing-target temps private (0o600) until fchmod restores existing_mode; for new files, let the
    # kernel apply the process umask atomically to 0o666 inside open(2) with zero process-wide state mutation.
    open_mode = 0o600 if existing_mode is not None else 0o666
    fd, tmp = _open_sibling_temp(dest.parent, suffix=suffix, mode=open_mode)
    fh: IO[Any] | None = None
    try:
        if existing_mode is not None:
            os.fchmod(fd, existing_mode)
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
