"""The glove1-to-hand1 joint mapping, written out (docs/decisions.md A1).

hand1 (totalkinematics/hand1) has 18 joints; the glove reads 13 of the operator's. HAND1 repeats hand1's
joint table (its cad/parameters.py at ef18ba1); tests/test_mapping.py checks it against a hand1 checkout
when one is beside this repo. MAP gives, for each hand1 joint, the operator joints that drive it.
"""

from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Mapping, Set
from decimal import Decimal

import numpy as np

from cad import kinematics as K
from cad import parameters as P

# hand1 joint: (code, lower limit, upper limit), degrees
HAND1 = {
    "index_mcp_abd": ("J01", -15.0, 15.0), "index_mcp_flex": ("J02", 0.0, 90.0), "index_pip_flex": ("J03", 0.0, 100.0),
    "middle_mcp_abd": ("J04", -10.0, 10.0), "middle_mcp_flex": ("J05", 0.0, 90.0), "middle_pip_flex": ("J06", 0.0, 100.0),
    "ring_mcp_abd": ("J07", -15.0, 15.0), "ring_mcp_flex": ("J08", 0.0, 90.0), "ring_pip_flex": ("J09", 0.0, 100.0),
    "pinky_mcp_abd": ("J10", -20.0, 20.0), "pinky_mcp_flex": ("J11", 0.0, 90.0), "pinky_pip_flex": ("J12", 0.0, 100.0),
    "thumb_cmc_rot": ("J13", 0.0, 90.0), "thumb_cmc_abd": ("J14", 0.0, 60.0), "thumb_mcp_flex": ("J15", 0.0, 80.0),
    "wrist_pitch": ("J16", -45.0, 45.0), "wrist_yaw": ("J17", -25.0, 25.0), "forearm_roll": ("J18", -90.0, 90.0),
}  # fmt: skip
HAND1_NAMES = tuple(HAND1)
HAND1_THUMB_IP_PER_MCP = 70.0 / 80.0  # hand1 couples its thumb IP to its MCP

# hand1 joint -> {operator joint: gain}. Both hands share sign conventions (abduction + is radial).
_THUMB_FLEX = 1.0 / (1.0 + HAND1_THUMB_IP_PER_MCP)  # the operator's MCP + IP flexion, shared out as hand1 will
MAP: dict[str, dict[str, float]] = {
    **{f"{f}_mcp_abd": {f"{f}_abd": 1.0} for f in P.FINGERS},
    **{f"{f}_mcp_flex": {f"{f}_mcp": 1.0} for f in P.FINGERS},
    **{f"{f}_pip_flex": {f"{f}_pip": 1.0} for f in P.FINGERS},
    # hand1's pinky has no glove finger: it copies the ring finger, abduction scaled to its own range
    "pinky_mcp_abd": {"ring_abd": 20.0 / 15.0}, "pinky_mcp_flex": {"ring_mcp": 1.0}, "pinky_pip_flex": {"ring_pip": 1.0},
    "thumb_cmc_rot": {"thumb_opp": 1.0}, "thumb_cmc_abd": {"thumb_abd": 1.0},
    "thumb_mcp_flex": {"thumb_mcp": _THUMB_FLEX, "thumb_ip": _THUMB_FLEX},
    # the glove does not read the wrist: these hold hand1's home until the wrist tracker drives them
    "wrist_pitch": {}, "wrist_yaw": {}, "forearm_roll": {},
}  # fmt: skip
COPIES = ("pinky_mcp_abd", "pinky_mcp_flex", "pinky_pip_flex")  # no operator joint of their own: no force feedback
MATRIX = np.array([[MAP[h].get(o, 0.0) for o in K.HAND_NAMES] for h in HAND1_NAMES])  # 18 x 13
FEEDBACK = np.array([[0.0 if h in COPIES else MAP[h].get(o, 0.0) for o in K.HAND_NAMES] for h in HAND1_NAMES])


_EXCLUDED_SCALAR_TYPES = (bool, np.bool_, np.timedelta64, np.datetime64)
_NON_VECTOR_TYPES = (str, bytes, bytearray, memoryview, Mapping, Set)


def _preview(v: object, limit: int = 48) -> str:
    try:
        text = repr(v)
    except Exception:
        return f"<{type(v).__name__}>"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _as_plain_ndarray(values: object) -> np.ndarray | None:
    """Return a plain base np.ndarray for an ndarray or NumPy array-protocol object, or None otherwise.

    Rejects np.ma.MaskedArray (even unmasked or returned via __array__) and raises ValueError on
    broken/hostile __array__ / __array_interface__ implementations.
    """
    if isinstance(values, np.ndarray):
        if isinstance(values, np.ma.MaskedArray):
            raise ValueError("masked array is not allowed")
        return values if type(values) is np.ndarray else np.ndarray.view(values, np.ndarray)
    try:
        has_protocol = hasattr(values, "__array__") or hasattr(values, "__array_interface__")
    except Exception:
        raise ValueError("invalid array-like object") from None
    if not has_protocol:
        return None
    try:
        arr = np.asanyarray(values)
    except Exception:
        raise ValueError("invalid array-like object") from None
    if not isinstance(arr, np.ndarray) or isinstance(arr, np.ma.MaskedArray):
        raise ValueError("masked or non-array result is not allowed")
    return arr if type(arr) is np.ndarray else np.ndarray.view(arr, np.ndarray)


def finite_real(v: object, what: str) -> float:
    """Validate a single finite non-bool real scalar (int, float, Decimal, NumPy int/float,
    0-d numeric ndarray, or 0-d numeric array-like) -> float."""
    if isinstance(v, _EXCLUDED_SCALAR_TYPES) or isinstance(v, _NON_VECTOR_TYPES):
        raise ValueError(f"{what} must be a finite number, got {_preview(v)}")
    if not isinstance(v, (numbers.Real, Decimal)):
        try:
            arr = _as_plain_ndarray(v)
        except ValueError:
            raise ValueError(f"{what} must be a finite number, got {_preview(v)}") from None
        if arr is None or arr.ndim != 0 or arr.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"{what} must be a finite number, got {_preview(v)}")
        v = arr.item()
    try:
        fv = float(v)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{what} must be a finite number, got {_preview(v)}") from None
    if not math.isfinite(fv):
        raise ValueError(f"{what} must be finite, got {_preview(v)}")
    return fv


_finite_real = finite_real


def finite_vector(
    values: object,
    n: int,
    what: str,
    *,
    message: str | None = None,
    err_type: type[Exception] = ValueError,
) -> list[float]:
    """Validate a 1-D length-`n` sequence/array/array-like of finite non-bool real numbers -> list[float]."""
    msg = message if message is not None else f"{what} must be {n} finite numbers"
    if isinstance(values, _NON_VECTOR_TYPES):
        raise err_type(msg)
    try:
        raw = _as_plain_ndarray(values)
    except ValueError:
        raise err_type(msg) from None
    if raw is not None:
        if raw.ndim != 1 or raw.shape != (n,):
            raise err_type(msg)
        if raw.dtype.kind in ("i", "u", "f"):
            with np.errstate(over="ignore", invalid="ignore"):
                arr = raw.astype(np.float64, copy=False)
            if not bool(np.all(np.isfinite(arr))):
                raise err_type(msg)
            return [float(x) for x in arr.tolist()]
        if raw.dtype.kind != "O":
            raise err_type(msg)
        items = raw.tolist()
    else:
        try:
            it = iter(values)  # type: ignore[arg-type]
        except TypeError:
            raise err_type(msg) from None
        items = list(itertools.islice(it, n + 1))
        if len(items) != n:
            raise err_type(msg)
    out: list[float] = []
    for v in items:
        try:
            out.append(finite_real(v, what))
        except ValueError:
            raise err_type(msg) from None
    return out


def finite_int_vector(
    values: object,
    n: int,
    what: str,
    *,
    message: str | None = None,
    err_type: type[Exception] = ValueError,
) -> list[int]:
    """Validate a 1-D length-`n` sequence/array/array-like of non-bool integers (excluding timedelta64) -> list[int]."""
    msg = message if message is not None else f"{what} must be {n} integers"
    if isinstance(values, _NON_VECTOR_TYPES):
        raise err_type(msg)
    try:
        raw = _as_plain_ndarray(values)
    except ValueError:
        raise err_type(msg) from None
    if raw is not None:
        if raw.ndim != 1 or raw.shape != (n,):
            raise err_type(msg)
        if raw.dtype.kind in ("i", "u"):
            return [int(x) for x in raw.tolist()]
        if raw.dtype.kind != "O":
            raise err_type(msg)
        items = raw.tolist()
    else:
        try:
            it = iter(values)  # type: ignore[arg-type]
        except TypeError:
            raise err_type(msg) from None
        items = list(itertools.islice(it, n + 1))
        if len(items) != n:
            raise err_type(msg)
    out: list[int] = []
    for v in items:
        if isinstance(v, _EXCLUDED_SCALAR_TYPES) or isinstance(v, _NON_VECTOR_TYPES):
            raise err_type(msg)
        if not isinstance(v, numbers.Integral):
            try:
                arr = _as_plain_ndarray(v)
            except ValueError:
                raise err_type(msg) from None
            if arr is None or arr.ndim != 0 or arr.dtype.kind not in ("i", "u"):
                raise err_type(msg)
            v = arr.item()
        out.append(int(v))
    return out


def validate_hand_size(size: object) -> P.Hand:
    """Resolve a hand size key cleanly, raising ValueError instead of KeyError/TypeError on invalid inputs."""
    if not isinstance(size, str) or size not in P.HANDS:
        raise ValueError(f"unknown hand size {_preview(size)}; expected one of {', '.join(P.SIZES)}")
    return P.HANDS[size]


def to_hand1(operator: Mapping[str, float]) -> dict[str, float]:
    """Operator joint angles (cad.kinematics names) -> hand1's 18 joint goals, inside hand1's limits."""
    if not isinstance(operator, Mapping):
        raise ValueError(f"operator pose must be a mapping, got {operator!r}")
    vals = [_finite_real(operator[o], f"operator joint {o!r} angle") for o in K.HAND_NAMES]
    with np.errstate(over="ignore"):
        raw = MATRIX @ np.array(vals, dtype=np.float64)
    return {h: float(min(max(v, HAND1[h][1]), HAND1[h][2])) for h, v in zip(HAND1_NAMES, raw)}


def feedback_torques(hand1_load: Mapping[str, float], gain: float) -> dict[str, float]:
    """hand1 joint loads (N.m, + when the joint is held back from where it was sent) -> torque to put on the
    operator's joints (N.m, opposing the motion that loaded hand1). A load comes back on the joint that
    commanded it, weighted as the command was."""
    gain_f = _finite_real(gain, "feedback gain")
    if not isinstance(hand1_load, Mapping):
        raise ValueError(f"hand1_load must be a mapping, got {hand1_load!r}")
    vals = [_finite_real(hand1_load.get(h, 0.0), f"hand1 load for {h!r}") for h in HAND1_NAMES]
    if gain_f == 0.0:
        return dict.fromkeys(K.HAND_NAMES, 0.0)
    load = np.array(vals, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        out = -gain_f * (FEEDBACK.T @ load)
    if not np.all(np.isfinite(out)):
        raise ValueError("feedback torques overflowed to non-finite values")
    return dict(zip(K.HAND_NAMES, out.tolist()))


_ARM_BLOCKS = (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 13))  # 4 mechanically independent arms
_MAX_ARM_COND = 1e3  # above this an arm's linkage is near-singular: zero its feedback instead of amplifying noise


def _fallback_jacobian(hand: P.Hand, operator: Mapping[str, float], step: float = 0.05) -> np.ndarray:
    """Column-wise central/one-sided Jacobian fallback when q +/- step touches a kinematic boundary."""
    q = K.full(operator)
    base = K.servo_angles(hand, q)
    cols = []
    for name in K.HAND_NAMES:
        hi = lo = None
        try:
            hi = K.servo_angles(hand, {**q, name: q[name] + step})
        except K.Unreachable:
            pass
        try:
            lo = K.servo_angles(hand, {**q, name: q[name] - step})
        except K.Unreachable:
            pass
        if hi is not None and lo is not None:
            cols.append([(hi[j] - lo[j]) / (2.0 * step) for j in P.JOINT_NAMES])
        elif hi is not None:
            cols.append([(hi[j] - base[j]) / step for j in P.JOINT_NAMES])
        elif lo is not None:
            cols.append([(base[j] - lo[j]) / step for j in P.JOINT_NAMES])
        else:
            cols.append([0.0] * len(P.JOINT_NAMES))
    return np.array(cols).T


def servo_currents(
    hand: P.Hand,
    operator: Mapping[str, float],
    torque: Mapping[str, float],
    *,
    cap_ma: float | None = None,
) -> list[float]:
    """Operator joint torques (N.m) -> the 13 servo currents (mA, joint order) that produce them at this pose.

    Virtual work through the linkage: torque on the hand = J^T (servo torque), J = d servo / d hand.
    Short-circuits immediately to zeros when requested torques are all zero (GLOVE1-FWA-8).
    When cap_ma is provided, each arm whose peak servo torque exceeds the cap is rescaled in torque space
    before squaring into supply current so extreme finite torques stay finite and direction-preserving (NEON-R17-2).
    """
    cap_ma_f: float | None = None
    if cap_ma is not None:
        cap_ma_f = _finite_real(cap_ma, "cap_ma")
        if cap_ma_f < 0.0:
            raise ValueError(f"cap_ma must be a non-negative finite number, got {cap_ma!r}")

    if not isinstance(operator, Mapping):
        raise ValueError(f"operator pose must be a mapping, got {operator!r}")
    op_clean = {o: _finite_real(operator[o], f"operator joint {o!r} angle") for o in K.HAND_NAMES if o in operator}

    if not isinstance(torque, Mapping):
        raise ValueError(f"torque must be a mapping, got {torque!r}")
    vals = [_finite_real(torque.get(o, 0.0), f"requested joint torque for {o!r}") for o in K.HAND_NAMES]
    want = np.array(vals, dtype=np.float64)
    if not np.any(want) or cap_ma_f == 0.0:
        return [0.0] * len(P.JOINTS)
    try:
        j = K.jacobian(hand, op_clean)
    except K.Unreachable:
        try:
            j = _fallback_jacobian(hand, op_clean)
        except K.Unreachable:
            return [0.0] * len(P.JOINTS)
    out = [0.0] * len(P.JOINTS)
    cap_nm = abs(P.servo_torque_nm(cap_ma_f)) if cap_ma_f is not None else None
    for blk in _ARM_BLOCKS:
        tau_arm = want[blk]
        if not np.any(tau_arm):
            continue
        j_arm = j[blk, blk]
        tau_scale = float(np.max(np.abs(tau_arm)))
        unit_tau = tau_arm / tau_scale
        try:
            if not np.isfinite(np.linalg.cond(j_arm)) or np.linalg.cond(j_arm) > _MAX_ARM_COND:
                continue
            unit_sol = np.linalg.solve(j_arm.T, unit_tau)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(unit_sol)):
            continue
        s_peak = float(np.max(np.abs(unit_sol)))
        if s_peak <= 0.0:
            continue
        if cap_ma_f is not None and cap_nm is not None:
            with np.errstate(over="ignore", under="ignore"):
                peak_nm = tau_scale * s_peak
            if not math.isfinite(peak_nm) or peak_nm > cap_nm:
                for idx, sv in zip(range(blk.start, blk.stop), unit_sol):
                    fv = float(sv)
                    out[idx] = math.copysign(cap_ma_f * (fv / s_peak) ** 2, fv) if fv != 0.0 else 0.0
                continue
        with np.errstate(over="ignore", invalid="ignore"):
            sol = tau_scale * unit_sol
        if not np.all(np.isfinite(sol)):
            raise ValueError("servo currents overflowed to non-finite values")
        for idx, nm in zip(range(blk.start, blk.stop), sol):
            try:
                ma = P.servo_current_ma(float(nm))
            except OverflowError:
                raise ValueError("servo currents overflowed to non-finite values") from None
            if not math.isfinite(ma):
                raise ValueError("servo currents overflowed to non-finite values")
            out[idx] = ma
        if cap_ma_f is not None:
            arm_peak = max(abs(out[idx]) for idx in range(blk.start, blk.stop))
            if arm_peak > cap_ma_f:
                scale = cap_ma_f / arm_peak
                for idx in range(blk.start, blk.stop):
                    out[idx] *= scale
    return out
