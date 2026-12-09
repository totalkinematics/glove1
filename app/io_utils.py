"""Shared output-path validation and atomic file-writing helpers for app CLI and recorder."""

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

_DEFAULT_NAME_MAX = 255
_DEFAULT_PATH_MAX = 4096 if sys.platform.startswith("linux") else 1024
_TEMP_PREFIX = ".tmp-"
_TEMP_TOKEN_BYTES = 8
_TEMP_CREATE_ATTEMPTS = 64
_MAX_SYMLINK_HOPS = 40


def _dir_pathconf(directory: Path, name: str, default: int, *, fallback: Path | None = None) -> int:
    """Query `os.pathconf` on `directory` (falling back to `fallback`, then `default`)."""
    probes = (directory, fallback) if fallback is not None and fallback != directory else (directory,)
    for probe in probes:
        try:
            limit = os.pathconf(probe, name)
        except (AttributeError, OSError, ValueError):
            continue
        if limit > 0:
            return limit
    return default


def _dir_name_max(directory: Path, *, fallback: Path | None = None) -> int:
    """Return the filesystem NAME_MAX for an existing directory, defaulting to 255 bytes."""
    return _dir_pathconf(directory, "PC_NAME_MAX", _DEFAULT_NAME_MAX, fallback=fallback)


def _dir_path_max(directory: Path, *, fallback: Path | None = None) -> int:
    """Return the filesystem PATH_MAX (including NUL terminator) for an existing directory."""
    return _dir_pathconf(directory, "PC_PATH_MAX", _DEFAULT_PATH_MAX, fallback=fallback)


def _check_name_length(name: str, *, name_max: int, label: str, out: Path) -> None:
    if len(os.fsencode(name)) > name_max:
        raise ValueError(f"{label} {out}: path component {name!r} exceeds filesystem name limit ({name_max} bytes)")


def _check_path_length(candidate: Path, *, path_max: int, label: str, out: Path) -> None:
    # POSIX PATH_MAX includes the trailing NUL terminator, so valid paths are strictly < path_max bytes.
    if len(os.fsencode(str(candidate))) >= path_max:
        raise ValueError(f"{label} {out}: path exceeds filesystem path limit ({path_max} bytes)")


def _effective_temp_suffix(suffix: str | None, temp_suffix: str | None) -> str:
    if temp_suffix is not None:
        return temp_suffix
    return f".tmp{suffix}" if suffix is not None else ".tmp"


def _sample_temp_name(temp_suffix: str) -> str:
    return f"{_TEMP_PREFIX}{'0' * (2 * _TEMP_TOKEN_BYTES)}{temp_suffix}"


def _check_dest_and_temp_paths(
    dest: Path,
    *,
    probe_dir: Path,
    fallback_probe_dir: Path | None = None,
    temp_suffix: str,
    label: str,
    out: Path,
) -> None:
    name_max = _dir_name_max(probe_dir, fallback=fallback_probe_dir)
    path_max = _dir_path_max(probe_dir, fallback=fallback_probe_dir)
    temp_name = _sample_temp_name(temp_suffix)
    _check_name_length(temp_name, name_max=name_max, label=label, out=out)
    tmp_dest = dest.parent / temp_name
    _check_path_length(dest, path_max=path_max, label=label, out=out)
    _check_path_length(tmp_dest, path_max=path_max, label=label, out=out)
    # Probe the exact destination and sibling temp strings with the kernel so symlinks whose stored
    # link text expands past PATH_MAX (e.g. './'-padded or absolute-target links) are rejected pre-link
    # without prepending os.getcwd() to valid relative paths in deep working directories.
    for candidate in (dest, tmp_dest):
        try:
            os.lstat(candidate)
        except FileNotFoundError:
            pass
        except OSError as exc:
            if exc.errno == errno.ENAMETOOLONG:
                raise ValueError(f"{label} {out}: path exceeds filesystem path limit ({path_max} bytes)") from exc


def _join_collapsing_dotdot(
    base: Path,
    target: Path,
    *,
    hop_budget: list[int] | None = None,
    path_max: int = _DEFAULT_PATH_MAX,
    label: str = "output path",
    out: Path | None = None,
) -> Path:
    """Join `target` onto `base` component-by-component without calling `os.getcwd()`.

    Handles `dir/..` in POSIX order without lexical shortcutting:
    - When `dir` is a verified existing, searchable, non-symlink directory (`stat.S_ISDIR` on `os.lstat`
      and `os.access(..., os.X_OK)`), collapses `dir/..` directly to `dir.parent`.
    - When `dir` is a live, searchable directory symlink (`stat.S_ISLNK` on `os.lstat`, `stat.S_ISDIR` on
      `os.stat`, and `os.access(..., os.X_OK)`), expands its `os.readlink()` target under the shared
      `hop_budget` before applying `..` to the resolved target directory, preserving POSIX `symlink_dir/..`
      semantics while keeping multi-hop relative leaf symlink chains through directory symlinks within
      `PATH_MAX` in both shallow and deep working directories.
    - Dangling, looping, non-directory, or non-searchable components are left uncollapsed so kernel
      stat/lstat reports the exact POSIX error.
    """
    if hop_budget is None:
        hop_budget = [_MAX_SYMLINK_HOPS]
    if target.is_absolute():
        cur = Path(target.anchor)
        parts = target.parts[1:]
    else:
        cur = base
        parts = target.parts
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            collapsed = False
            while True:
                if cur.name not in ("", ".", ".."):
                    try:
                        st = os.lstat(cur)
                    except OSError:
                        st = None
                    if st is not None and stat.S_ISDIR(st.st_mode) and os.access(cur, os.X_OK):
                        cur = cur.parent
                        collapsed = True
                        break
                    if st is not None and stat.S_ISLNK(st.st_mode):
                        try:
                            st_dir = os.stat(cur)
                        except OSError:
                            st_dir = None
                        if st_dir is not None and stat.S_ISDIR(st_dir.st_mode) and os.access(cur, os.X_OK):
                            try:
                                raw_dir_target = Path(os.readlink(cur))
                            except OSError:
                                break
                            if raw_dir_target.is_absolute() and len(os.fsencode(str(raw_dir_target))) >= path_max:
                                break
                            if hop_budget[0] <= 0:
                                err_out = out if out is not None else cur
                                raise ValueError(f"{label} {err_out} is a broken symlink (symlink loop)")
                            hop_budget[0] -= 1
                            expanded = _join_collapsing_dotdot(
                                cur.parent,
                                raw_dir_target,
                                hop_budget=hop_budget,
                                path_max=path_max,
                                label=label,
                                out=out,
                            )
                            if (
                                raw_dir_target.is_absolute()
                                and not cur.is_absolute()
                                and len(os.fsencode(str(expanded))) >= max(0, path_max - 64)
                            ):
                                try:
                                    exp_st = os.lstat(expanded)
                                except OSError:
                                    exp_st = None
                                if (
                                    exp_st is not None
                                    and stat.S_ISDIR(exp_st.st_mode)
                                    and os.access(expanded, os.X_OK)
                                    and expanded.name not in ("", ".", "..")
                                ):
                                    exp_parent = expanded.parent
                                else:
                                    exp_parent = expanded / ".."
                                try:
                                    if os.path.samefile(exp_parent, cur.parent):
                                        cur = cur.parent
                                        collapsed = True
                                        break
                                except OSError:
                                    pass
                                if len(os.fsencode(str(cur / ".."))) < len(os.fsencode(str(expanded))):
                                    break
                            cur = expanded
                            continue
                    break
                if cur.is_absolute() and cur == Path(cur.anchor):
                    collapsed = True
                    break
                break
            if not collapsed:
                cur = cur / ".."
        else:
            cur = cur / part
    return cur


def _resolve_leaf_symlink(leaf: Path, *, path_max: int, label: str, out: Path) -> tuple[Path, os.stat_result]:
    """Resolve a live leaf symlink chain via bounded iterative `os.readlink` without prepending `os.getcwd()`.

    Joins each target component-by-component, collapsing verified searchable `dir/..` segments (and expanding
    live searchable directory symlinks before `..` under a shared hop budget) so valid multi-hop relative leaf
    symlink chains do not accumulate spurious `dir/..` or `dir_symlink/..` growth into false `PATH_MAX`
    failures, while preserving POSIX `symlink_dir/..` semantics and deep working directories.
    """
    cur_leaf = leaf
    hop_budget = [_MAX_SYMLINK_HOPS]
    while True:
        try:
            lst = os.lstat(cur_leaf)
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
                raise ValueError(f"{label} {out}: path exceeds filesystem path limit ({path_max} bytes)") from exc
            raise
        if not stat.S_ISLNK(lst.st_mode):
            return cur_leaf, lst
        if hop_budget[0] <= 0:
            raise ValueError(f"{label} {out} is a broken symlink (symlink loop)")
        hop_budget[0] -= 1
        try:
            raw_target = Path(os.readlink(cur_leaf))
        except FileNotFoundError:
            raise ValueError(f"{label} {out} is a broken symlink") from None
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EPERM):
                raise PermissionError(f"{label} {out} is not accessible") from exc
            if exc.errno == errno.ENAMETOOLONG:
                raise ValueError(f"{label} {out}: path exceeds filesystem path limit ({path_max} bytes)") from exc
            raise
        cur_leaf = _join_collapsing_dotdot(
            cur_leaf.parent,
            raw_target,
            hop_budget=hop_budget,
            path_max=path_max,
            label=label,
            out=out,
        )


def _validate_and_resolve(
    path: str | Path,
    *,
    label: str,
    suffix: str | None = None,
    temp_suffix: str | None = None,
) -> tuple[Path, Path, int | None]:
    """Validate an output file path in POSIX component order and resolve its write destination.

    Returns `(normalized_out, resolved_dest, existing_mode)` where `normalized_out` preserves the caller's
    path (with `suffix` appended if requested), `resolved_dest` is the validated target path for atomic
    replacement (preserving relative paths — including `..`, ancestor directory symlinks, and live relative
    leaf symlinks resolved iteratively via `os.readlink` without prepending `os.getcwd()` — in deep working
    directories, so atomic replacement updates the target without replacing the symlink), and `existing_mode`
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
                if exc.errno == errno.ENAMETOOLONG:
                    path_max = _dir_path_max(cur)
                    raise ValueError(f"{label} {p}: path exceeds filesystem path limit ({path_max} bytes)") from exc
                raise
            if not stat.S_ISDIR(st_up.st_mode):
                raise ValueError(f"{label} {p} has non-directory ancestor {nxt}")
            cur = nxt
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
                name_max = _dir_name_max(cur)
                if len(os.fsencode(part)) > name_max:
                    raise ValueError(
                        f"{label} {p}: path component {part!r} exceeds filesystem name limit ({name_max} bytes)"
                    ) from exc
                path_max = _dir_path_max(cur)
                raise ValueError(f"{label} {p}: path exceeds filesystem path limit ({path_max} bytes)") from exc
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
                    raise ValueError(f"{label} {p}: symlink target exceeds filesystem path/name limit") from exc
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

    eff_temp_suffix = _effective_temp_suffix(suffix, temp_suffix)
    name_max = _dir_name_max(cur)
    for part in missing_tail:
        _check_name_length(part, name_max=name_max, label=label, out=out)
    _check_name_length(out.name, name_max=name_max, label=label, out=out)

    if missing_dir is not None:
        dest = cur.joinpath(*missing_tail, out.name)
        _check_dest_and_temp_paths(
            dest,
            probe_dir=cur,
            temp_suffix=eff_temp_suffix,
            label=label,
            out=out,
        )
        if not os.access(cur, os.W_OK | os.X_OK):
            raise PermissionError(f"{label} {out}: directory {cur} is not writable")
        return out, dest, None

    leaf = cur / out.name
    path_max = _dir_path_max(cur)
    _check_path_length(leaf, path_max=path_max, label=label, out=out)
    try:
        lst_leaf = os.lstat(leaf)
    except FileNotFoundError:
        _check_dest_and_temp_paths(
            leaf,
            probe_dir=cur,
            temp_suffix=eff_temp_suffix,
            label=label,
            out=out,
        )
        if not os.access(cur, os.W_OK | os.X_OK):
            raise PermissionError(f"{label} {out}: directory {cur} is not writable")
        return out, leaf, None
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM):
            raise PermissionError(f"{label} {out}: directory {cur} is not accessible") from exc
        if exc.errno == errno.ENAMETOOLONG:
            raise ValueError(f"{label} {out}: path exceeds filesystem path limit ({path_max} bytes)") from exc
        raise

    is_leaf_symlink = stat.S_ISLNK(lst_leaf.st_mode)
    if is_leaf_symlink:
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
                raise ValueError(f"{label} {out}: symlink target exceeds filesystem path/name limit") from exc
            raise
        if stat.S_ISDIR(st.st_mode):
            raise ValueError(f"{label} {out} is a directory")
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} {out} is not a regular file")
        dest, st = _resolve_leaf_symlink(leaf, path_max=path_max, label=label, out=out)
    else:
        st = lst_leaf
        dest = leaf

    if stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{label} {out} is a directory")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label} {out} is not a regular file")
    _check_dest_and_temp_paths(
        dest,
        probe_dir=dest.parent,
        fallback_probe_dir=cur,
        temp_suffix=eff_temp_suffix,
        label=label,
        out=out,
    )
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
        candidate = directory / f"{_TEMP_PREFIX}{secrets.token_hex(_TEMP_TOKEN_BYTES)}{suffix}"
        try:
            fd = os.open(candidate, flags, mode)
        except FileExistsError:
            continue
        return fd, candidate
    raise FileExistsError(f"could not create unique temporary file in {directory}")


def resolve_output_path(
    path: str | Path,
    *,
    label: str,
    suffix: str | None = None,
    temp_suffix: str | None = None,
) -> tuple[Path, Path]:
    """Validate an output file path and return `(normalized_out, resolved_dest)` before opening any hardware link.

    `normalized_out` preserves the caller's path (with `suffix` appended if requested), while `resolved_dest`
    is the validated target path used by `atomic_write` (preserving relative paths — including `..` traversals,
    ancestor directory symlinks, and live relative leaf symlinks resolved iteratively via `os.readlink`
    without prepending `os.getcwd()` — in deep working directories so atomic replacement never clobbers the
    symlink)."""
    out, dest, _ = _validate_and_resolve(path, label=label, suffix=suffix, temp_suffix=temp_suffix)
    return out, dest


def validate_output_path(
    path: str | Path,
    *,
    label: str,
    suffix: str | None = None,
    temp_suffix: str | None = None,
) -> Path:
    """Validate an output file path (structure, POSIX traversal, name and total path length including sibling temp,
    regular-file type, symlink target, and writability) before opening any hardware link. When `suffix` is given,
    normalize the returned path to end with it."""
    out, _ = resolve_output_path(path, label=label, suffix=suffix, temp_suffix=temp_suffix)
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
    _, dest, existing_mode = _validate_and_resolve(path, label=label, temp_suffix=suffix)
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
