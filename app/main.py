"""glove1 command line.

  uv run python -m app.main info     [--sim | --port PORT] [--home FILE]
  uv run python -m app.main home     --home FILE [--arm ARM] [--sim | --port PORT]     (docs/calibration.md)
  uv run python -m app.main record   OUT.npz --seconds 10 [--sim | --port PORT --home FILE] [--camera] [--tracker]
  uv run python -m app.main teleop   --hand1-port PORT [--sim | --port PORT --home FILE] [--gain 1.0] [--allow-curled] [--seconds 60]
  uv run python -m app.main run      POLICY --seconds 10 [--execution] [--sim | --port PORT --home FILE] [--camera] [--tracker]
  uv run python -m app.main hold     JOINT=mA --seconds 10 [--execution] [--sim | --port PORT --home FILE]   (docs/calibration.md section 4)

--execution lets run and hold use a controller with the D2 jumper fitted (318 mA cap), on the bench with nothing in
the glove. Without it they refuse one, and record and teleop always do: the glove is never worn in execution mode.

--sim runs everything against the simulated glove (and, for teleop, a simulated hand1), with no hardware.
--size picks the hand model (M or L) used to turn servo angles into the operator's joint angles.
--home FILE restores the home counts that the home command saved; the controller keeps none itself, so --home FILE
is required for record, teleop, run, and hold on hardware (--port).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

from app.link import HOME_COUNTS, ZERO_TRIM_LIMIT_COUNTS, GloveClient, GloveError, SerialLink, SimLink, _validate_port
from app.policy import Runner, load_policy
from app.recorder import RealSenseCamera, Recorder, SimCamera, SimTracker, ViveTracker, validate_episode_output_path
from app.sim import SimGlove
from app.teleop import HAND1_SERIAL_TIMEOUT_S, Bridge, Hand1, SimHand1
from cad import kinematics as K
from cad import parameters as P


def _load_home_counts(path: Path) -> list[int]:
    """Read and validate a saved home-counts JSON file before touching the controller."""
    if "\x00" in str(path):
        raise ValueError(f"home path {str(path)!r} contains embedded NUL byte")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GloveError(f"cannot read home file {path}: {exc}") from exc
    n = len(P.JOINTS)
    if not isinstance(raw, list) or len(raw) != n or not all(isinstance(c, int) and not isinstance(c, bool) for c in raw):
        raise GloveError(f"home file {path} must contain a JSON list of {n} integers")
    lo, hi = HOME_COUNTS - ZERO_TRIM_LIMIT_COUNTS, HOME_COUNTS + ZERO_TRIM_LIMIT_COUNTS
    if not all(lo <= c <= hi for c in raw):
        raise GloveError(f"home file {path} counts outside trim limit [{lo}, {hi}]: {raw!r}")
    return raw


def _validate_home_output_path(path: str | Path) -> Path:
    """Validate a `home --home` output path (structure and writability) before opening hardware links."""
    raw = str(path)
    if "\x00" in raw:
        raise ValueError(f"home path {raw!r} contains embedded NUL byte")
    if not raw or raw.endswith(("/", "\\")) or raw in (".", "..") or raw.endswith(("/.", "\\.", "/..", "\\..")):
        raise ValueError(f"home path {raw!r} must be a file path, not a directory")
    p = Path(path)
    if p.name in ("", ".", ".."):
        raise ValueError(f"home path {p} is a directory")
    if p.exists():
        if p.is_dir():
            raise ValueError(f"home path {p} is a directory")
        if not p.is_file():
            raise ValueError(f"home path {p} is not a regular file")
        if not os.access(p, os.W_OK):
            raise PermissionError(f"home path {p} is not writable")
        if not os.access(p.parent, os.W_OK | os.X_OK):
            raise PermissionError(f"home path {p}: directory {p.parent} is not writable")
        return p
    if p.is_symlink():
        raise ValueError(f"home path {p} is a broken symlink")
    ancestor: Path | None = None
    for parent in p.parents:
        if parent.exists():
            if not parent.is_dir():
                raise ValueError(f"home path {p} has non-directory ancestor {parent}")
            ancestor = parent
            break
        if parent.is_symlink():
            raise ValueError(f"home path {p} has broken symlink ancestor {parent}")
    if ancestor is None or not os.access(ancestor, os.W_OK | os.X_OK):
        raise PermissionError(f"home path {p}: directory {ancestor} is not writable")
    return p


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via a sibling temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_raw = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_raw)
    fh = None
    try:
        fh = os.fdopen(fd, "w", encoding="utf-8")
        with fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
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


def demo_operator(t: float) -> dict[str, float]:
    """A hand that opens and closes once every four seconds, for --sim."""
    k = 0.5 - 0.5 * math.cos(math.tau * t / 4.0)
    q = {f"{f}_mcp": 70.0 * k for f in P.FINGERS} | {f"{f}_pip": 80.0 * k for f in P.FINGERS}
    return q | {"thumb_opp": 30.0 + 40.0 * k, "thumb_mcp": 10.0 + 30.0 * k}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="glove1: record, teleoperate hand1, run a policy")
    ap.add_argument("command", choices=("info", "home", "record", "teleop", "run", "hold"))
    ap.add_argument("target", nargs="?", help="record: output .npz; run: policy (.npz episode or module:factory); hold: JOINT=mA")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--port")
    ap.add_argument("--hand1-port")
    ap.add_argument("--size", choices=P.SIZES, default="M")
    ap.add_argument("--home", help="home counts file")
    ap.add_argument("--arm", choices=(*P.FINGERS, "thumb"), help="home: take this arm's home only, keep the rest of FILE")
    ap.add_argument("--seconds", type=float, default=None, help="duration in seconds for record, teleop, run, hold (default: 10.0)")
    ap.add_argument("--gain", type=float, default=None, help="teleop: operator N.m per hand1 N.m (default: 1.0)")
    ap.add_argument("--allow-curled", action="store_true",
                    help="teleop: allow starting with the hand curled away from open home (hand1 snaps unslewed on E)")  # fmt: skip
    ap.add_argument("--camera", action="store_true", help="record, run: attach the RealSense wrist camera (SimCamera with --sim)")
    ap.add_argument("--tracker", action="store_true", help="record, run: attach the VIVE wrist tracker (SimTracker with --sim)")
    ap.add_argument("--execution", action="store_true",
                    help="run, hold: accept a controller in execution mode (D2 jumper; bench only, nothing in the glove)")  # fmt: skip
    args = ap.parse_args(argv)
    if args.sim and (args.port is not None or args.hand1_port is not None):
        ap.error("--sim cannot be combined with --port or --hand1-port")
    if not args.sim and not args.port:
        ap.error("give --port for the controller, or --sim")
    if args.target is not None and args.command in ("info", "home", "teleop"):
        ap.error(f"{args.command} does not take a positional argument ({args.target!r})")
    if args.hand1_port is not None and args.command != "teleop":
        ap.error("--hand1-port is only used by teleop")
    if args.allow_curled and args.command != "teleop":
        ap.error("--allow-curled is only used by teleop")
    if args.gain is not None and args.command != "teleop":
        ap.error("--gain is only used by teleop")
    if args.seconds is not None and args.command in ("info", "home"):
        ap.error("--seconds is only used by record, teleop, run, and hold")
    if args.execution and args.command not in ("run", "hold"):
        ap.error("--execution is for run and hold on the bench: the glove is never worn in execution mode (safety S1)")
    if (args.camera or args.tracker) and args.command not in ("record", "run"):
        ap.error("--camera and --tracker are only used by record and run")
    seconds = 10.0 if args.seconds is None else args.seconds
    gain = 1.0 if args.gain is None else args.gain
    if args.command in ("record", "teleop", "run", "hold") and not (math.isfinite(seconds) and seconds > 0):
        ap.error("--seconds must be a positive finite number")
    if not (math.isfinite(gain) and gain >= 0):
        ap.error("--gain must be a non-negative finite number")
    hold_joint: str | None = None
    hold_ma: float = 0.0
    if args.command == "hold":
        name, sep, ma_raw = (args.target or "").partition("=")
        if not sep or name not in P.JOINT_NAMES:
            ap.error(f"hold needs JOINT=mA, JOINT one of {', '.join(P.JOINT_NAMES)}")
        try:
            hold_ma = float(ma_raw)
        except ValueError:
            ap.error(f"hold current must be a finite number in mA, got {ma_raw!r}")
        if not math.isfinite(hold_ma):
            ap.error(f"hold current must be a finite number in mA, got {ma_raw!r}")
        hold_joint = name
    if args.command == "home" and not args.home:
        ap.error("home needs --home FILE to write")
    if args.arm and args.command != "home":
        ap.error("--arm is only used by home")
    if args.command == "record" and not args.target:
        ap.error("record needs an output file")
    if args.command == "teleop" and not args.sim and not args.hand1_port:
        ap.error("teleop needs --hand1-port, or --sim")
    if args.command == "run" and not args.target:
        ap.error("run needs a policy")
    if args.command in ("record", "teleop", "run", "hold") and not args.sim and args.home is None:
        ap.error(f"{args.command} needs --home FILE on hardware: the controller forgets home at every reset (docs/calibration.md section 1)")
    saved_home: list[int] | None = None
    home_path: Path | None = None
    record_out: Path | None = None
    try:
        if not args.sim:
            assert args.port is not None
            _validate_port(args.port)
            if args.command == "teleop":
                assert args.hand1_port is not None
                _validate_port(args.hand1_port)
        if args.command == "home":
            assert args.home is not None
            home_path = _validate_home_output_path(args.home)
            if args.arm and home_path.exists():
                saved_home = _load_home_counts(home_path)
        elif args.home is not None:
            raw_home = args.home
            if "\x00" in raw_home:
                raise ValueError(f"home path {raw_home!r} contains embedded NUL byte")
            if not raw_home or raw_home.endswith(("/", "\\")) or raw_home in (".", "..") or raw_home.endswith(("/.", "\\.", "/..", "\\..")):
                raise ValueError(f"home path {raw_home!r} must be a file path, not a directory")
            saved_home = _load_home_counts(Path(raw_home))
        if args.command == "record":
            assert args.target is not None
            record_out = validate_episode_output_path(args.target)
    except (OSError, ValueError, GloveError) as exc:
        ap.error(str(exc))
    policy = None
    if args.command == "run":
        assert args.target is not None
        try:
            policy = load_policy(args.target)
        except Exception as exc:
            ap.error(f"run: cannot load policy {args.target!r}: {type(exc).__name__}: {exc}")
    allow_execution = args.execution or args.command in ("info", "home")
    operator = None if args.command == "run" else demo_operator  # a policy runs with nothing in the glove
    link = SimLink(SimGlove(operator, args.size, execution_mode=args.execution)) if args.sim else SerialLink(args.port)
    link_err: BaseException | None = None
    try:
        glove = GloveClient(link)
        refuse_enabled = args.command != "info" or saved_home is not None
        # Check first so any unexpectedly enabled controller is disarmed via X right after the first Q
        # (and before V or any later command); info/home work before Z, while record/teleop/run/hold
        # enforce require_home=True after device init (CARBON-R17-4, CARBON-R25-1, OPUS-R26-2, OPUS-R27-1).
        glove.check(
            allow_execution=allow_execution,
            require_home=False,
            refuse_enabled=refuse_enabled,
        )  # record and teleop are worn and always refuse execution mode (safety S1)
        print(glove.version())
        if args.command == "home":
            assert home_path is not None
            if args.arm:  # this arm's present pose; the other arms keep FILE's home, or mid travel
                start = saved_home if saved_home is not None else [HOME_COUNTS] * len(P.JOINTS)
                now = glove.present_counts()
                merged = [n if name.startswith(args.arm) else s for name, n, s in zip(P.JOINT_NAMES, now, start, strict=True)]
                home_path.parent.mkdir(parents=True, exist_ok=True)
                counts = glove.set_home(merged)
            else:
                home_path.parent.mkdir(parents=True, exist_ok=True)
                counts = glove.set_home()
            try:
                _atomic_write_text(home_path, json.dumps(counts))
            except OSError as exc:
                print(
                    f"warning: failed to write home file {home_path} ({exc}); captured home counts: {json.dumps(counts)}",
                    file=sys.stderr,
                )
                raise
            print(f"home counts -> {home_path}")
        elif saved_home is not None:
            glove.set_home(saved_home)
        if args.command == "info":
            status = glove.query()
            print(status)
            if status.get("bus") != "ok":
                print("the servo bus does not answer (hub switched off?): no joint angles to show")
            else:
                state = glove.heartbeat()
                if not state.fresh:
                    print("the servo bus does not answer (hub switched off?): no joint angles to show")
                else:
                    servo = state.named()
                    print("servo joints, deg:", {name: round(v, 1) for name, v in servo.items()})
                    try:
                        hand = K.hand_angles(P.HANDS[args.size], servo)
                    except K.Unreachable as exc:
                        print(f"operator joints: unreachable (bench / unclipped / check home): {exc}")
                    else:
                        print("operator joints, deg:", {name: round(v) for name, v in hand.items()})
        elif args.command == "record":
            assert record_out is not None
            camera = tracker = recorder = None
            rec_err: BaseException | None = None
            try:
                if args.camera:
                    camera = SimCamera(lambda: glove.heartbeat().angles) if args.sim else RealSenseCamera()
                if args.tracker:
                    tracker = SimTracker(time.monotonic_ns) if args.sim else ViveTracker()
                recorder = Recorder(glove, camera, tracker, args.size, require_home=(not args.sim) or (saved_home is not None))
                recorder.record(seconds)
                try:
                    saved = recorder.save(record_out)
                except OSError as save_exc:
                    fallback: Path | None = None
                    try:
                        fd, fallback_raw = tempfile.mkstemp(prefix="glove1_episode_", suffix=".npz")
                        os.close(fd)
                        fallback = Path(fallback_raw)
                        saved = recorder.save(fallback)
                    except Exception:
                        if fallback is not None:
                            try:
                                fallback.unlink(missing_ok=True)
                            except OSError:
                                pass
                        raise save_exc
                    except BaseException:
                        if fallback is not None:
                            try:
                                fallback.unlink(missing_ok=True)
                            except OSError:
                                pass
                        raise
                    print(
                        f"warning: failed to save episode to {record_out} ({save_exc}); saved fallback copy to {saved}",
                        file=sys.stderr,
                    )
                    raise
                print(f"{len(recorder.joint)} joint samples, {len(recorder.frames)} frames, {len(recorder.poses)} poses"
                      f" -> {saved}")  # fmt: skip
            except BaseException as exc:
                rec_err = exc
                raise
            finally:
                close_err: BaseException | None = None
                # Confirm the background camera thread has exited before closing the pipeline (no concurrent pipe.stop()).
                if camera is not None and not (recorder is not None and recorder.camera_thread_alive):
                    try:
                        camera.close()
                    except BaseException as exc:
                        close_err = exc
                if tracker is not None:
                    try:
                        tracker.close()
                    except BaseException as exc:
                        if close_err is None:
                            close_err = exc
                if rec_err is None and close_err is not None:
                    raise close_err
        elif args.command == "teleop":
            hand1_link = (SimHand1(lambda: time.monotonic_ns() // 1_000_000) if args.sim
                          else SerialLink(args.hand1_port, 115200, timeout_s=HAND1_SERIAL_TIMEOUT_S))  # fmt: skip
            goals: dict[str, float] | None = None
            teleop_err: BaseException | None = None
            try:  # hand1's port is freed whatever happens, as the glove's is below
                bridge = Bridge(
                    glove,
                    Hand1(hand1_link),
                    args.size,
                    gain,
                    allow_curled=args.allow_curled,
                    require_home=(not args.sim) or (saved_home is not None),
                )
                print("hand1 measures no load: the glove gives no force feedback from it (decisions A3)")
                started = False
                try:  # whatever ends the loop, both hands get their stop without masking startup/loop errors
                    bridge.start()
                    started = True
                    period = P.CONTROL_PERIOD_MS / 1000.0
                    next_t = time.monotonic()
                    end = next_t + seconds
                    while time.monotonic() < end:
                        _, goals, _ = bridge.step()
                        next_t += period
                        now = time.monotonic()
                        if next_t < now:
                            next_t = now
                        time.sleep(max(0.0, next_t - now))
                except BaseException:
                    if started:
                        try:
                            bridge.stop()
                        except Exception:
                            pass
                    raise
                else:
                    bridge.stop()
            except BaseException as exc:
                teleop_err = exc
                raise
            finally:
                hand1_close_err: BaseException | None = None
                try:
                    hand1_link.close()
                except BaseException as exc:
                    hand1_close_err = exc
                if teleop_err is None and hand1_close_err is not None:
                    raise hand1_close_err
            if goals is not None:
                print("last hand1 goals:", {k: round(v, 1) for k, v in goals.items()})
        elif args.command == "hold":  # one joint's current for the bench checks; the others at zero
            assert hold_joint is not None
            req_home = (not args.sim) or (saved_home is not None)
            glove.check(allow_execution=args.execution, require_home=req_home, refuse_enabled=True)
            currents = [hold_ma if n == hold_joint else 0.0 for n in P.JOINT_NAMES]
            state = None
            try:
                glove.enable()
                q_en = glove.query()
                if q_en.get("en") != "1":
                    raise GloveError(f"the glove did not stay enabled ({q_en.get('reason', 'unknown')}): aborting hold")
                glove._validate_status(q_en, allow_execution=args.execution, require_home=req_home)
                period = P.CONTROL_PERIOD_MS / 1000.0
                next_t = time.monotonic()
                end = next_t + seconds
                while time.monotonic() < end:  # Ctrl-C leaves without X, so the controller's link timer lets go
                    state = glove.torque(currents)
                    next_t += period
                    now = time.monotonic()
                    if next_t < now:
                        next_t = now
                    time.sleep(max(0.0, next_t - now))
            except Exception:  # not KeyboardInterrupt: Ctrl-C must leave without X ("Host silent" bench gate; DF-5)
                with contextlib.suppress(Exception):
                    glove.stop()
                raise
            glove.stop()
            if state is not None:
                print(f"{hold_joint}: {state.currents[P.JOINT_NAMES.index(hold_joint)]:.0f} mA measured at the end")
        elif args.command == "run":
            assert policy is not None
            camera = tracker = runner = None
            run_err: BaseException | None = None
            try:
                if args.camera:
                    camera = SimCamera(lambda: glove.heartbeat().angles) if args.sim else RealSenseCamera()
                if args.tracker:
                    tracker = SimTracker(time.monotonic_ns) if args.sim else ViveTracker()
                runner = Runner(
                    glove,
                    policy,
                    camera=camera,
                    tracker=tracker,
                    size=args.size,
                    allow_execution=args.execution,
                    require_home=(not args.sim) or (saved_home is not None),
                )
                states = runner.run(seconds)
            except BaseException as exc:
                run_err = exc
                raise
            finally:
                close_err: BaseException | None = None
                # Confirm the background camera thread has exited before closing the pipeline (no concurrent pipe.stop()).
                if camera is not None and not (runner is not None and runner.camera_thread_alive):
                    try:
                        camera.close()
                    except BaseException as exc:
                        close_err = exc
                if tracker is not None:
                    try:
                        tracker.close()
                    except BaseException as exc:
                        if close_err is None:
                            close_err = exc
                if run_err is None and close_err is not None:
                    raise close_err
            final = [round(a, 1) for a in states[-1].angles] if states else []
            print(f"{len(states)} steps; final servo angles {final}")
    except BaseException as exc:
        link_err = exc
        raise
    finally:
        link_close_err: BaseException | None = None
        try:
            link.close()
        except BaseException as exc:
            link_close_err = exc
        if link_err is None and link_close_err is not None:
            raise link_close_err
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
