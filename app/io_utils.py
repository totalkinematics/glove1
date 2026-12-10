"""Shared output-path validation and atomic file-writing helpers for app CLI and recorder."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import secrets
import stat
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

_DEFAULT_NAME_MAX = 255
_DEFAULT_PATH_MAX = 4096 if sys.platform.startswith("linux") else 1024
_TEMP_PREFIX = ".tmp-"
_TEMP_TOKEN_BYTES = 8
_TEMP_CREATE_ATTEMPTS = 64
def _default_max_symlink_hops() -> int:
    with contextlib.suppress(AttributeError, OSError, ValueError):
        val = os.sysconf("SC_SYMLOOP_MAX")
        if val > 0:
            return val
    if sys.platform == "darwin" or sys.platform.startswith(("freebsd", "openbsd", "netbsd")):
        return 32
    return 40


_MAX_SYMLINK_HOPS = _default_max_symlink_hops()
_DIR_OPEN_FLAGS = getattr(os, "O_SEARCH", os.O_RDONLY) | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
_DIR_NOFOLLOW_FLAGS = _DIR_OPEN_FLAGS | getattr(os, "O_NOFOLLOW", 0)
_LIBC_DIR_FUNCS: tuple[Any, Any, Any] | None | bool = None


def _get_libc_dir_funcs() -> tuple[Any, Any, Any] | None:
    """Lazily resolve POSIX `fdopendir`/`readdir`/`closedir` for APFS unlinked-dir detection."""
    global _LIBC_DIR_FUNCS
    if _LIBC_DIR_FUNCS is None:
        try:
            libc = ctypes.CDLL(None)
            fdopendir = libc.fdopendir
            fdopendir.argtypes = [ctypes.c_int]
            fdopendir.restype = ctypes.c_void_p
            readdir = libc.readdir
            readdir.argtypes = [ctypes.c_void_p]
            readdir.restype = ctypes.c_void_p
            closedir = libc.closedir
            closedir.argtypes = [ctypes.c_void_p]
            closedir.restype = ctypes.c_int
            _LIBC_DIR_FUNCS = (fdopendir, readdir, closedir)
        except (AttributeError, OSError):
            _LIBC_DIR_FUNCS = False
    return None if _LIBC_DIR_FUNCS is False else _LIBC_DIR_FUNCS


def _dir_has_dot_entry(fd: int) -> bool | None:
    """Return True if `fd` still has `.`/`..` directory entries, False if empty/unlinked on APFS,
    or None if the directory is unreadable (e.g. `0o300`) or libc `fdopendir` is unavailable."""
    funcs = _get_libc_dir_funcs()
    if funcs is None:
        return None
    fdopendir, readdir, closedir = funcs
    try:
        rfd = os.open(".", os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0), dir_fd=fd)
    except OSError:
        return None
    dp = fdopendir(rfd)
    if not dp:
        os.close(rfd)
        return None
    try:
        return bool(readdir(dp))
    finally:
        closedir(dp)


def _assert_dir_fd_linked(
    fd: int,
    st: os.stat_result,
    *,
    label: str,
    out: Path,
    is_cwd: bool,
    dir_desc: Path | None = None,
) -> None:
    """Fail closed if an open directory descriptor has been unlinked (`rmdir`'d) — including on macOS APFS
    where `st_nlink` stays `2` after `rmdir` and `os.getcwd()` raises `PermissionError` under `0o111`/`0o000`
    ancestors (closes NEON-R53-3 & CARBON-R53-2)."""
    msg = (
        f"{label} {out}: current working directory does not exist"
        if is_cwd
        else f"{label} {out}: directory {dir_desc} does not exist"
    )
    if st.st_nlink == 0:
        raise ValueError(msg)
    if is_cwd:
        try:
            os.getcwd()
            return
        except FileNotFoundError:
            raise ValueError(msg) from None
        except OSError:
            pass
    f_getpath = getattr(fcntl, "F_GETPATH", None) if fcntl is not None else None
    if f_getpath is not None:
        raw_p = b""
        try:
            raw_p = fcntl.fcntl(fd, f_getpath, b"\x00" * _DEFAULT_PATH_MAX).split(b"\x00", 1)[0]
        except FileNotFoundError:
            raise ValueError(msg) from None
        except OSError:
            raw_p = b""
        if raw_p:
            try:
                st_p = os.lstat(raw_p)
            except (FileNotFoundError, NotADirectoryError):
                raise ValueError(msg) from None
            except PermissionError:
                bn = os.path.basename(raw_p)
                if bn:
                    pfd: int | None = None
                    try:
                        pfd = _open_dir_fd("..", dir_fd=fd, nofollow=False)
                    except OSError:
                        pfd = None
                    if pfd is not None:
                        try:
                            st_b = os.stat(bn, dir_fd=pfd, follow_symlinks=False)
                        except (FileNotFoundError, NotADirectoryError):
                            raise ValueError(msg) from None
                        except OSError:
                            pass
                        else:
                            if (st_b.st_dev, st_b.st_ino) != (st.st_dev, st.st_ino):
                                raise ValueError(msg)
                            return
                        finally:
                            os.close(pfd)
            except OSError:
                pass
            else:
                if (st_p.st_dev, st_p.st_ino) != (st.st_dev, st.st_ino):
                    raise ValueError(msg)
                return
        # Immediate parent is 0o000 or path exceeds PATH_MAX: check whether `.`/`..` still exist in `fd`.
        has_dot = _dir_has_dot_entry(fd)
        if has_dot is True:
            return
        # Unlinked (`has_dot is False`) or unverifiable (`has_dot is None`, e.g. 0o300 unreadable dir under
        # 0o000 parent or > PATH_MAX): fail closed consistently for both CWD and non-CWD descriptors (NEON-R55-5).
        raise ValueError(msg)


@dataclass(frozen=True)
class _ResolvedTarget:
    """Result of POSIX `dir_fd` output-path traversal; caller owns and must close `parent_fd`."""

    out: Path
    dest: Path
    parent_fd: int
    missing_tail: tuple[str, ...]
    leaf_name: str
    existing_mode: int | None


def _dir_pathconf(
    directory: Path,
    name: str,
    default: int,
    *,
    fallback: Path | None = None,
    fd: int | None = None,
) -> int:
    """Query `os.pathconf` on `directory` (falling back to `os.fpathconf(fd)`, `fallback`, then `default`)."""
    try:
        limit = os.pathconf(directory, name)
    except (AttributeError, OSError, ValueError):
        limit = -1
    if limit > 0:
        return limit
    if fd is not None:
        with contextlib.suppress(AttributeError, OSError, ValueError):
            limit = os.fpathconf(fd, name)
            if limit > 0:
                return limit
    if fallback is not None and fallback != directory:
        with contextlib.suppress(AttributeError, OSError, ValueError):
            limit = os.pathconf(fallback, name)
            if limit > 0:
                return limit
    return default


def _dir_name_max(directory: Path, *, fallback: Path | None = None, fd: int | None = None) -> int:
    """Return the filesystem NAME_MAX for an existing directory, defaulting to 255 bytes."""
    return _dir_pathconf(directory, "PC_NAME_MAX", _DEFAULT_NAME_MAX, fallback=fallback, fd=fd)


def _dir_path_max(directory: Path, *, fallback: Path | None = None, fd: int | None = None) -> int:
    """Return the filesystem PATH_MAX (including NUL terminator) for an existing directory."""
    return _dir_pathconf(directory, "PC_PATH_MAX", _DEFAULT_PATH_MAX, fallback=fallback, fd=fd)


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


def _open_dir_fd(comp: str, *, dir_fd: int | None = None, nofollow: bool = False) -> int:
    """Open a directory component with `O_SEARCH`/`O_RDONLY | O_DIRECTORY | O_CLOEXEC` (+ optional `O_NOFOLLOW`)."""
    flags = _DIR_NOFOLLOW_FLAGS if nofollow else _DIR_OPEN_FLAGS
    try:
        return os.open(comp, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.EACCES and not hasattr(os, "O_SEARCH") and hasattr(os, "O_PATH"):
            path_flags = os.O_PATH | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
            if nofollow:
                path_flags |= getattr(os, "O_NOFOLLOW", 0)
            return os.open(comp, path_flags, dir_fd=dir_fd)
        raise


def _split_symlink_target(raw: str) -> tuple[bool, list[str], bool]:
    """Parse a POSIX symlink target into `(is_abs, non_empty_parts, is_dir_only)`."""
    is_abs = raw.startswith("/")
    parts = [seg for seg in raw.split("/") if seg]
    is_dir_only = raw.endswith("/") or not parts or parts[-1] in (".", "..")
    return is_abs, parts, is_dir_only


def _choose_dest(
    canon_dest: Path,
    rel_from_cwd: Path | None,
    missing_tail: list[str] | tuple[str, ...],
    leaf_name: str,
    out: Path,
    path_max: int,
    *,
    single_leaf_target: str | None = None,
    target_st: os.stat_result | None = None,
) -> Path:
    """Select the cleanest `< path_max` destination `Path` usable with `exists()`, `open()`, and `samefile()`."""
    if len(os.fsencode(str(canon_dest))) < path_max:
        return canon_dest
    if rel_from_cwd is not None:
        rel_dest = rel_from_cwd.joinpath(*missing_tail, leaf_name)
        if len(os.fsencode(str(rel_dest))) < path_max:
            return rel_dest
    if single_leaf_target is not None and not single_leaf_target.startswith("/"):
        cand = out.parent / single_leaf_target
        if len(os.fsencode(str(cand))) < path_max:
            try:
                st_c = os.lstat(cand)
            except OSError:
                st_c = None
            if (
                st_c is not None
                and not stat.S_ISLNK(st_c.st_mode)
                and target_st is not None
                and (st_c.st_dev, st_c.st_ino) == (target_st.st_dev, target_st.st_ino)
            ):
                return cand
    return out


def _walk_path_fd(
    path: str | Path,
    *,
    label: str,
    suffix: str | None = None,
    temp_suffix: str | None = None,
    max_hops: int = _MAX_SYMLINK_HOPS,
) -> _ResolvedTarget:
    """Walk and validate an output file path step-by-step using POSIX `*at()` `dir_fd` syscalls.

    Uses a single explicit component worklist and a single flat symlink hop counter (`<= max_hops`,
    matching host kernel MAXSYMLINKS: 32 on Darwin/BSD, 40 on Linux) with zero recursion and zero
    string-path re-anchoring heuristics.
    """
    raw = str(path)
    if "\x00" in raw:
        raise ValueError(f"{label} {raw!r} contains embedded NUL byte")
    if not raw or raw.endswith(("/", "\\")) or raw in (".", "..") or raw.endswith(("/.", "\\.", "/..", "\\..")):
        raise ValueError(f"{label} {raw!r} must be a file path, not a directory")
    p = Path(path)
    if p.name in ("", ".", ".."):
        raise ValueError(f"{label} {p} is a directory")

    caller_is_abs = bool(p.anchor)
    cur_fd = _open_dir_fd(p.anchor if caller_is_abs else ".")
    canon_path = Path(p.anchor) if caller_is_abs else Path(".")
    rel_from_cwd: Path | None = None if caller_is_abs else Path(".")
    hops = 0

    try:
        st_start = os.fstat(cur_fd)
        if not caller_is_abs:
            _assert_dir_fd_linked(cur_fd, st_start, label=label, out=p, is_cwd=True)
        start_id = (st_start.st_dev, st_start.st_ino)
        if caller_is_abs:
            cwd_id: tuple[int, int] | None = None
            root_id = start_id
        else:
            cwd_id = start_id
            st_root = os.stat("/")
            root_id = (st_root.st_dev, st_root.st_ino)

        def _sync_ids(fd: int) -> None:
            nonlocal canon_path, rel_from_cwd
            st_cur = os.fstat(fd)
            cur_id = (st_cur.st_dev, st_cur.st_ino)
            if cwd_id is not None and cur_id == cwd_id:
                rel_from_cwd = Path(".")
                if not caller_is_abs:
                    canon_path = Path(".")
            elif cur_id == root_id:
                canon_path, rel_from_cwd = Path("/"), None

        def _reset_to_root() -> None:
            nonlocal cur_fd, canon_path, rel_from_cwd
            root_fd = _open_dir_fd("/")
            os.close(cur_fd)
            cur_fd, canon_path, rel_from_cwd = root_fd, Path("/"), None
            _sync_ids(cur_fd)

        def _cur_limit(kind: str, default: int) -> int:
            return _dir_pathconf(canon_path, kind, default, fallback=None if caller_is_abs else Path("."), fd=cur_fd)

        def _broken_msg(err_out: Path, comp: str, *, in_leaf: bool, loop: bool = False) -> ValueError:
            if in_leaf:
                return ValueError(f"{label} {err_out} is a broken symlink{' (symlink loop)' if loop else ''}")
            kind = "symlink loop" if loop else "broken symlink"
            return ValueError(f"{label} {err_out} has {kind} ancestor {canon_path / comp}")

        def _readlink_checked(comp: str, err_out: Path, *, in_leaf: bool) -> str:
            try:
                raw_t = os.readlink(comp, dir_fd=cur_fd)
            except FileNotFoundError:
                raise _broken_msg(err_out, comp, in_leaf=in_leaf) from None
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EPERM):
                    where = f"{label} {err_out}" if in_leaf else f"{label} {err_out}: directory {canon_path / comp}"
                    raise PermissionError(f"{where} is not accessible") from exc
                raise
            if not raw_t:
                raise _broken_msg(err_out, comp, in_leaf=in_leaf)
            return raw_t

        def _step_dirs(queue: deque[str], *, in_leaf: bool, must_exist_depth: int, err_out: Path) -> list[str]:
            nonlocal cur_fd, canon_path, rel_from_cwd, hops
            missing_dir: Path | None = None
            missing_tail: list[str] = []
            while queue:
                comp = queue.popleft()
                from_sym = must_exist_depth > 0
                if from_sym:
                    must_exist_depth -= 1

                if missing_dir is not None:
                    if comp == "..":
                        raise ValueError(f"{label} {err_out} contains '..' after non-existent directory {missing_dir}")
                    if comp not in ("", "."):
                        _check_name_length(comp, name_max=_cur_limit("PC_NAME_MAX", _DEFAULT_NAME_MAX), label=label, out=err_out)
                        missing_tail.append(comp)
                    continue

                if comp in ("", "."):
                    continue

                if comp == "..":
                    try:
                        next_fd = _open_dir_fd("..", dir_fd=cur_fd, nofollow=False)
                    except OSError as exc:
                        if exc.errno in (errno.EACCES, errno.EPERM):
                            raise PermissionError(f"{label} {err_out}: directory {canon_path} is not accessible") from exc
                        raise
                    os.close(cur_fd)
                    cur_fd = next_fd
                    if not (canon_path.is_absolute() and canon_path == Path(canon_path.anchor)):
                        canon_path = canon_path.parent if canon_path.name not in ("", ".", "..") else (canon_path / "..")
                    if rel_from_cwd is not None:
                        rel_from_cwd = rel_from_cwd.parent if rel_from_cwd.name not in ("", ".", "..") else None
                    _sync_ids(cur_fd)
                    continue

                name_max = _cur_limit("PC_NAME_MAX", _DEFAULT_NAME_MAX)
                _check_name_length(comp, name_max=name_max, label=label, out=err_out)
                try:
                    next_fd = _open_dir_fd(comp, dir_fd=cur_fd, nofollow=True)
                except FileNotFoundError:
                    if in_leaf or from_sym:
                        raise _broken_msg(err_out, comp, in_leaf=in_leaf) from None
                    missing_dir = canon_path / comp
                    missing_tail.append(comp)
                    continue
                except OSError as exc:
                    if exc.errno in (errno.EACCES, errno.EPERM):
                        raise PermissionError(
                            f"{label} {err_out}: directory {canon_path / comp} is not accessible"
                        ) from exc
                    if exc.errno == errno.ENAMETOOLONG:
                        _check_name_length(comp, name_max=name_max, label=label, out=err_out)
                        pm = _cur_limit("PC_PATH_MAX", _DEFAULT_PATH_MAX)
                        raise ValueError(f"{label} {err_out}: path exceeds filesystem path limit ({pm} bytes)") from exc
                    if exc.errno not in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
                        raise
                    try:
                        lst = os.stat(comp, dir_fd=cur_fd, follow_symlinks=False)
                    except FileNotFoundError:
                        raise _broken_msg(err_out, comp, in_leaf=in_leaf) from None
                    except OSError as st_exc:
                        if st_exc.errno in (errno.EACCES, errno.EPERM):
                            raise PermissionError(
                                f"{label} {err_out}: directory {canon_path / comp} is not accessible"
                            ) from st_exc
                        raise
                    if not stat.S_ISLNK(lst.st_mode):
                        if in_leaf:
                            raise ValueError(f"{label} {err_out} is a broken symlink") from exc
                        raise ValueError(f"{label} {err_out} has non-directory ancestor {canon_path / comp}") from exc
                    hops += 1
                    if hops > max_hops:
                        raise _broken_msg(err_out, comp, in_leaf=in_leaf, loop=True) from None
                    t_is_abs, t_parts, _ = _split_symlink_target(_readlink_checked(comp, err_out, in_leaf=in_leaf))
                    if t_is_abs:
                        _reset_to_root()
                    queue.extendleft(reversed(t_parts))
                    must_exist_depth += len(t_parts)
                    continue

                os.close(cur_fd)
                cur_fd = next_fd
                canon_path = canon_path / comp
                if rel_from_cwd is not None:
                    rel_from_cwd = rel_from_cwd / comp
                _sync_ids(cur_fd)

            return missing_tail

        parent_parts = p.parts[1:-1] if caller_is_abs else p.parts[:-1]
        missing_tail = _step_dirs(deque(parent_parts), in_leaf=False, must_exist_depth=0, err_out=p)

        if suffix is not None:
            if not p.name.endswith(suffix) and not missing_tail:
                try:
                    lst_raw = os.stat(p.name, dir_fd=cur_fd, follow_symlinks=False)
                except OSError as exc:
                    if exc.errno in (errno.EACCES, errno.EPERM):
                        raise PermissionError(f"{label} {p}: directory {canon_path} is not accessible") from exc
                else:
                    if stat.S_ISDIR(lst_raw.st_mode):
                        raise ValueError(f"{label} {p} is a directory")
                    if stat.S_ISLNK(lst_raw.st_mode):
                        with contextlib.suppress(OSError):
                            if stat.S_ISDIR(os.stat(p.name, dir_fd=cur_fd).st_mode):
                                raise ValueError(f"{label} {p} is a directory")
            out = p if p.name.endswith(suffix) else p.with_name(p.name + suffix)
        else:
            out = p

        eff_temp_suffix = _effective_temp_suffix(suffix, temp_suffix)
        name_max = _cur_limit("PC_NAME_MAX", _DEFAULT_NAME_MAX)
        path_max = _cur_limit("PC_PATH_MAX", _DEFAULT_PATH_MAX)
        _check_path_length(out, path_max=path_max, label=label, out=out)
        _check_name_length(_sample_temp_name(eff_temp_suffix), name_max=name_max, label=label, out=out)
        _check_name_length(out.name, name_max=name_max, label=label, out=out)

        # Reject caller paths that the OS kernel itself cannot lstat/stat due to ENAMETOOLONG or ELOOP
        # (so preflight matches real open(out) / ReplayPolicy(out) on the caller's path string).
        try:
            lst_caller = os.lstat(out)
        except OSError as exc:
            if exc.errno == errno.ENAMETOOLONG:
                raise ValueError(f"{label} {out}: path exceeds filesystem path limit ({path_max} bytes)") from exc
            if exc.errno == errno.ELOOP:
                raise ValueError(f"{label} {out}: too many levels of symbolic links (symlink loop)") from exc
            lst_caller = None
        if lst_caller is not None and stat.S_ISLNK(lst_caller.st_mode):
            try:
                os.stat(out)
            except OSError as exc:
                if exc.errno == errno.ENAMETOOLONG:
                    raise ValueError(f"{label} {out}: symlink target exceeds filesystem path/name limit") from exc
                if exc.errno == errno.ELOOP:
                    raise ValueError(f"{label} {out} is a broken symlink (symlink loop)") from exc

        if missing_tail:
            _assert_dir_fd_linked(cur_fd, os.fstat(cur_fd), label=label, out=out, is_cwd=False, dir_desc=canon_path)
            if not os.access(".", os.W_OK | os.X_OK, dir_fd=cur_fd):
                raise PermissionError(f"{label} {out}: directory {canon_path} is not writable")
            dest = _choose_dest(
                canon_path.joinpath(*missing_tail, out.name), rel_from_cwd, missing_tail, out.name, out, path_max
            )
            return _ResolvedTarget(out, dest, cur_fd, tuple(missing_tail), out.name, None)

        leaf_name, in_leaf_symlink, leaf_hops = out.name, False, 0
        last_leaf_target: str | None = None
        existing_st: os.stat_result | None = None
        while True:
            _check_name_length(leaf_name, name_max=_cur_limit("PC_NAME_MAX", _DEFAULT_NAME_MAX), label=label, out=out)
            try:
                lst_leaf = os.stat(leaf_name, dir_fd=cur_fd, follow_symlinks=False)
            except FileNotFoundError:
                if in_leaf_symlink:
                    raise ValueError(f"{label} {out} is a broken symlink") from None
                existing_st = None
                break
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EPERM):
                    raise PermissionError(f"{label} {out}: directory {canon_path} is not accessible") from exc
                if exc.errno == errno.ENAMETOOLONG:
                    pm = _cur_limit("PC_PATH_MAX", _DEFAULT_PATH_MAX)
                    raise ValueError(f"{label} {out}: path exceeds filesystem path limit ({pm} bytes)") from exc
                raise

            if not stat.S_ISLNK(lst_leaf.st_mode):
                if stat.S_ISDIR(lst_leaf.st_mode):
                    raise ValueError(f"{label} {out} is a directory")
                if not stat.S_ISREG(lst_leaf.st_mode):
                    raise ValueError(f"{label} {out} is not a regular file")
                existing_st = lst_leaf
                break

            in_leaf_symlink = True
            leaf_hops += 1
            hops += 1
            if hops > max_hops:
                raise ValueError(f"{label} {out} is a broken symlink (symlink loop)")
            raw_t = _readlink_checked(leaf_name, out, in_leaf=True)
            last_leaf_target = raw_t
            t_is_abs, t_parts, t_is_dir_only = _split_symlink_target(raw_t)
            if t_is_abs:
                _reset_to_root()
            if t_is_dir_only:
                _step_dirs(deque(t_parts), in_leaf=True, must_exist_depth=len(t_parts), err_out=out)
                raise ValueError(f"{label} {out} is a directory")
            if len(t_parts) > 1:
                _step_dirs(deque(t_parts[:-1]), in_leaf=True, must_exist_depth=len(t_parts) - 1, err_out=out)
            leaf_name = t_parts[-1]

        if existing_st is not None and not os.access(leaf_name, os.W_OK, dir_fd=cur_fd):
            raise PermissionError(f"{label} {out} is not writable")
        _assert_dir_fd_linked(cur_fd, os.fstat(cur_fd), label=label, out=out, is_cwd=False, dir_desc=canon_path)
        if not os.access(".", os.W_OK | os.X_OK, dir_fd=cur_fd):
            raise PermissionError(f"{label} {out}: directory {canon_path} is not writable")
        dest = _choose_dest(
            canon_path / leaf_name,
            rel_from_cwd,
            (),
            leaf_name,
            out,
            _cur_limit("PC_PATH_MAX", _DEFAULT_PATH_MAX),
            single_leaf_target=last_leaf_target if leaf_hops == 1 else None,
            target_st=existing_st,
        )
        return _ResolvedTarget(
            out, dest, cur_fd, (), leaf_name, stat.S_IMODE(existing_st.st_mode) if existing_st is not None else None
        )
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(cur_fd)
        raise


def _open_sibling_temp_fd(parent_fd: int, *, suffix: str, mode: int) -> tuple[int, str]:
    """Create a unique short-named sibling temp file inside `parent_fd` with `O_CREAT | O_EXCL | O_NOFOLLOW`."""
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
    for flag_name in ("O_NOFOLLOW", "O_CLOEXEC"):
        flags |= getattr(os, flag_name, 0)
    for _ in range(_TEMP_CREATE_ATTEMPTS):
        tmp_name = f"{_TEMP_PREFIX}{secrets.token_hex(_TEMP_TOKEN_BYTES)}{suffix}"
        try:
            fd = os.open(tmp_name, flags, mode, dir_fd=parent_fd)
        except FileExistsError:
            continue
        return fd, tmp_name
    raise FileExistsError("could not create unique temporary file in target directory")


def _fsync_dir_fd(dir_fd: int) -> None:
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.EBADF, errno.EROFS):
            raise


def resolve_output_path(
    path: str | Path,
    *,
    label: str,
    suffix: str | None = None,
    temp_suffix: str | None = None,
) -> tuple[Path, Path]:
    """Validate an output file path via POSIX `dir_fd` traversal and return `(normalized_out, resolved_dest)`."""
    resolved = _walk_path_fd(path, label=label, suffix=suffix, temp_suffix=temp_suffix)
    os.close(resolved.parent_fd)
    return resolved.out, resolved.dest


def validate_output_path(
    path: str | Path,
    *,
    label: str,
    suffix: str | None = None,
    temp_suffix: str | None = None,
) -> Path:
    """Validate an output file path before opening any hardware link; normalize `suffix` when requested."""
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
    """Validate `path` and write atomically via `dir_fd` (`mkdirat`/`openat`/`fchmod`/`fsync`/`replace`/`fsync`),
    preserving an existing target's mode or letting the kernel apply the process umask atomically for new files,
    writing through live symlinks without replacing them, and cleaning up on any `BaseException`."""
    resolved = _walk_path_fd(path, label=label, temp_suffix=suffix)
    parent_fd = resolved.parent_fd
    tmp_name: str | None = None
    fd: int | None = None
    fh: IO[Any] | None = None
    try:
        for comp in resolved.missing_tail:
            try:
                os.mkdir(comp, dir_fd=parent_fd)
            except FileExistsError:
                pass
            next_fd = _open_dir_fd(comp, dir_fd=parent_fd, nofollow=True)
            os.close(parent_fd)
            parent_fd = next_fd
        # Keep existing-target temps private (0o600) until fchmod restores existing_mode; for new files, let the
        # kernel apply the process umask atomically to 0o666 inside open(2) with zero process-wide state mutation.
        open_mode = 0o600 if resolved.existing_mode is not None else 0o666
        fd, tmp_name = _open_sibling_temp_fd(parent_fd, suffix=suffix, mode=open_mode)
        if resolved.existing_mode is not None:
            os.fchmod(fd, resolved.existing_mode)
        fh = os.fdopen(fd, mode, encoding=encoding) if encoding is not None else os.fdopen(fd, mode)
        fd = None
        with fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        fh = None
        os.replace(tmp_name, resolved.leaf_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        tmp_name = None
        _fsync_dir_fd(parent_fd)
    except BaseException:
        if fh is not None:
            with contextlib.suppress(OSError):
                fh.close()
        elif fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=parent_fd)
        raise
    finally:
        with contextlib.suppress(OSError):
            os.close(parent_fd)
