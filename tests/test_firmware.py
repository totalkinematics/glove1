"""Firmware acceptance (docs/spec.md; docs/safety.md S1, S2; decisions F1-F6).

Verification is structured into three compiler- and binary-backed pillars:
  - Pillar A (host C++17 ASan+UBSan behavioral execution): compiles and runs
    - `tests/firmware_host_test.cpp` (controller core + protocol + safety rules against `tests/fake_bus.hpp`)
    - `tests/firmware_sketch_test.cpp` (executes `firmware/firmware.ino` + `firmware/src/*` directly against
      mock SAMD21/Arduino registers and a virtual 13-servo Protocol 2.0 bus across worn, execution, and
      glitch-debounced modes, catching WDT/GCLK sync errors, USB-disconnected hangs, header overloads, and
      out-of-bounds memory corruption under AddressSanitizer + UndefinedBehaviorSanitizer).
  - Pillar B (non-silent ARM Thumb-2 ELF disassembly gate): compiles `firmware/` for `OpenRB-150:samd:OpenRB-150`
    with `--warnings all --clean` and disassembles `firmware.ino.elf` via `arm-none-eabi-objdump` to verify
    whole-binary MMIO isolation (PM/SYSCTRL/GCLK/WDT/SCS), forbidden core-API call isolation, and positive
    compiled setup()/loop()/watchdog_feed() behavior. If `arduino-cli`, `arm-none-eabi-objdump`, or the ELF is
    missing, the check calls `pytest.skip(reason)` — never passes silently.
  - Pillar C (scoped static timing & documentation parity): verifies generated `config.h`, Protocol 2.0 wire
    timing, SAM D21 OSCULP32K WDT arithmetic bounds (`431..641 ms`), deadline constant parity, and README/docs
    parity without brittle regex parsing of arbitrary C++17.
"""

from __future__ import annotations

import functools
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import pytest

from cad import parameters as P

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware"
FQBN = "OpenRB-150:samd:OpenRB-150"
CXX = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
# Disable FP contraction on host parity builds so Clang/GCC do not fuse multiply-adds that neither
# SAMD21 soft-float nor Python's SimController fuse (Council R13, OPUS-R13-1).
HOST_CXX_FLAGS = ("-std=c++17", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror")

# SAM D21 CMSIS wdt.h WDT_CONFIG_PER_* cycle counts.
_WDT_PER_CYCLES = {
    "8": 8,
    "16": 16,
    "32": 32,
    "64": 64,
    "128": 128,
    "256": 256,
    "512": 512,
    "1K": 1024,
    "2K": 2048,
    "4K": 4096,
    "8K": 8192,
    "16K": 16384,
}


@functools.lru_cache(maxsize=1)
def _sanitizer_flags() -> tuple[str, ...]:
    """Enable fatal ASan+UBSan on host C++ builds when supported; warn loudly if unavailable (OPUS-R5-1, OPUS-R6-1)."""
    if not CXX:
        return ()
    flags = ("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer")
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "probe.cpp"
        exe = Path(d) / "probe"
        src.write_text("int main(){return 0;}\n")
        comp = subprocess.run([CXX, "-std=c++17", *flags, str(src), "-o", str(exe)], capture_output=True, timeout=60)
        if comp.returncode != 0:
            warnings.warn(
                f"host C++ compiler {CXX!r} does not support ASan+UBSan; running unsanitized",
                RuntimeWarning,
                stacklevel=2,
            )
            return ()
        run = subprocess.run([str(exe)], capture_output=True, timeout=60)
        if run.returncode != 0:
            warnings.warn(
                f"host ASan+UBSan probe failed (rc={run.returncode}); running unsanitized",
                RuntimeWarning,
                stacklevel=2,
            )
            return ()
        return flags


def build(tmp_path: Path, test_source: str) -> Path:
    if not CXX:
        pytest.skip("no host C++ compiler")
    exe = tmp_path / Path(test_source).stem
    r = subprocess.run(
        [CXX, *HOST_CXX_FLAGS, *_sanitizer_flags(), "-I", str(FW),
         str(FW / "src" / "controller.cpp"), str(ROOT / "tests" / test_source), "-o", str(exe)],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    return exe


def _copy_writable_firmware(dst: Path) -> Path:
    """Copy firmware/ into dst with user-writable permissions so tests stay hermetic on read-only checkouts."""
    shutil.copytree(FW, dst)
    dst.chmod(0o700)
    for item in dst.rglob("*"):
        if not item.is_symlink():
            item.chmod(0o700 if item.is_dir() else 0o600)
    return dst


def _replace_once(src: str, old: str, new: str) -> str:
    assert src.count(old) == 1, f"expected 1 occurrence of {old!r}, found {src.count(old)}"
    return src.replace(old, new, 1)


def _insert_after_once(src: str, anchor: str, addition: str) -> str:
    return _replace_once(src, anchor, anchor + addition)


# ---------------------------------------------------------------------------
# Pillar C: Config generation, wire budget, OSCULP32K WDT timing, doc parity
# ---------------------------------------------------------------------------


def test_config_h_is_generated_from_parameters():
    r = subprocess.run([sys.executable, str(FW / "gen_config.py"), "--check"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr


def test_config_h_carries_the_joint_table_and_the_safety_numbers():
    text = (FW / "config.h").read_text()
    rows = re.findall(r'\{"(G\d\d)", "(\w+)", (\d+), (-?[\d.]+), (-?[\d.]+), (-?1)\}', text)
    assert len(rows) == len(P.JOINTS) == 13
    for (code, name, dxl_id, lo, hi, sign), j in zip(rows, P.JOINTS):
        assert (code, name, int(dxl_id), float(lo), float(hi), int(sign)) == (j.code, j.name, j.dxl_id, j.lo, j.hi, j.sign)
    for name in ("WORN_CURRENT_CAP_MA", "EXEC_CURRENT_CAP_MA", "LINK_TIMEOUT_MS", "CONTROL_PERIOD_MS", "RELEASE_TIME_MS",
                 "SERVO_BUS_WATCHDOG_MS"):  # fmt: skip
        assert f"#define {name} {getattr(P, name)} " in text or f"#define {name} {getattr(P, name)}\n" in text, name
    assert P.SERVO_BUS_WATCHDOG_MS % 20 == 0  # the servo counts its watchdog in 20 ms units
    # a part goes on its horn at the hole position nearest mid travel, so within 45 deg (docs/assembly.md);
    # with the joint's travel added the counts must still not wrap past 0 or 4095
    travel = max(max(-j.lo, j.hi) for j in P.JOINTS)
    assert 45.0 < P.ZERO_TRIM_LIMIT_DEG and P.ZERO_TRIM_LIMIT_DEG + travel < 180.0


def test_a_control_tick_fits_its_period_on_the_wire():  # Neon review 2026-12-02, C1
    """Protocol 2.0 at DXL_BAUD, 10 bits a byte. Every packet is 10 bytes of frame (FF FF FD, reserved, id, length x2,
    instruction, CRC x2) plus its parameters. In a Sync Read each servo waits its Return Delay Time (2 us units)
    after the packet before it, then sends error + the block (current 2, velocity 4, position 4). The factory delay,
    250, fills the 10 ms tick; the controller sets its own and checks it."""
    n, byte_us, block = len(P.JOINTS), 10 * 1e6 / P.DXL_BAUD, 2 + 4 + 4
    sync_read, status, sync_write = 10 + 4 + n, 10 + 1 + block, 10 + 4 + n * (1 + 2)
    assert (sync_read, status, sync_write) == (27, 21, 53)

    def wire_us(delay_2us: int) -> float:
        return byte_us * (sync_read + n * status + sync_write) + n * 2 * delay_2us

    period_us = P.CONTROL_PERIOD_MS * 1000
    assert wire_us(250) > 0.95 * period_us  # 10.03 ms at the factory delay
    delay = int(re.search(r"RETURN_DELAY_2US = (\d+);", (FW / "src" / "controller.h").read_text()).group(1))
    assert 0 < delay and wire_us(delay) < 0.4 * period_us  # 3.66 ms at 10 us; not 0, so the port has time to turn round
    from app.sim import RETURN_DELAY_2US as SIM_DELAY

    assert SIM_DELAY == delay
    # Per-status-packet sync_read timeout covers the first packet even at the factory delay (instruction
    # on wire, return delay, status), and a dead servo costs that much of the tick, not 10 ms.
    sketch = (FW / "firmware.ino").read_text()
    timeout = int(re.search(r"DXL_SYNC_READ_TIMEOUT_MS = (\d+);", sketch).group(1))
    assert "DXL_SYNC_READ_TIMEOUT_MS" in sketch and "sync_read(" in sketch
    assert (timeout - 1) * 1000 > byte_us * (sync_read + status) + 2 * 250 and timeout < P.CONTROL_PERIOD_MS / 2


def test_only_one_path_reaches_the_servos():
    """Safety S1 by construction: the sketch has no command handling of its own, and the core writes a non-zero
    goal current in exactly one place, after limit(). Every other goal it writes is zero."""
    core = (FW / "src" / "controller.cpp").read_text()
    sketch = (FW / "firmware.ino").read_text()
    calls = re.findall(r"write_currents\((\w+)\)", core)
    assert calls.count("out") == 1 and set(calls) == {"ZERO_MA", "out"} and "limit(j, want, angle_[j])" in core
    assert re.findall(r"\bwrite\([^()]*ADDR_GOAL_CURRENT[^()]*\)", core) == ["write(id, ADDR_GOAL_CURRENT, 0, 2)"]  # zeroes only
    assert sketch.count("ADDR_GOAL_CURRENT") == 1 and "controller->pump(Serial," in sketch and "Serial.read" not in sketch
    assert "digitalRead(MODE_PIN)" in sketch and sketch.count("MODE_PIN") == 2  # read once, at boot


def test_watchdog_osculp32k_timing_math_and_board_constants():
    """Static WDT timing derivation: verify GCLK2 OSCULP32K divider + WDT_CONFIG_PER_* register constants in
    firmware.ino produce exact SAM D21 hardware nominal/25C/-40..85C WDT periods matching firmware_host_test.cpp,
    leaving > 124 ms margin above the 306.65 ms worst-case inter-feed gap. Runtime WDT/GCLK ordering and
    behavioral guarantees are verified by Pillar A (`firmware_sketch_test.cpp`) and Pillar B (OpenRB-150 ELF)."""
    sketch = (FW / "firmware.ino").read_text()
    host_test = (ROOT / "tests" / "firmware_host_test.cpp").read_text()

    m_div = re.search(r"\bGCLK_GENDIV_DIV\((\d+)\)", sketch)
    m_per = re.search(r"\bWDT_CONFIG_PER_(\d+K?)\b", sketch)
    m_wdt_ms = re.search(r"\bconst\s+uint32_t\s+WATCHDOG_MS\s*=\s*(\d+)\s*;", sketch)
    assert m_div and m_per and m_wdt_ms
    assert "GCLK_GENCTRL_SRC_OSCULP32K" in sketch and "GCLK_GENCTRL_DIVSEL" in sketch

    div_val = int(m_div.group(1))
    per_cycles = _WDT_PER_CYCLES[m_per.group(1)]
    total_osculp_cycles = per_cycles * (1 << (div_val + 1))

    # SAM D21 OSCULP32K frequency bounds: 32.768 kHz nominal, 34.570 kHz max at 25 C,
    # 25.559-38.011 kHz over -40..85 C.
    assert (total_osculp_cycles * 1000) % 32_768 == 0
    hw_nominal_ms = (total_osculp_cycles * 1000) // 32_768
    hw_min_25c_us = (total_osculp_cycles * 1_000_000) // 34_570
    hw_min_us = (total_osculp_cycles * 1_000_000) // 38_011
    hw_max_us = (total_osculp_cycles * 1_000_000) // 25_559

    assert hw_nominal_ms == int(m_wdt_ms.group(1)) == 500
    assert (hw_min_25c_us, hw_min_us, hw_max_us) == (473_936, 431_033, 641_026)
    assert hw_min_us > 306_650  # > 124 ms margin above worst-case E inter-feed gap

    # Cross-check against tests/firmware_host_test.cpp constants.
    assert int(re.search(r"\bSKETCH_WATCHDOG_MS\s*=\s*(\d+)\s*;", host_test).group(1)) == hw_nominal_ms
    assert int(re.search(r"\bWDT_MIN_PERIOD_25C_US\s*==\s*(\d+)ULL\b", host_test).group(1)) == hw_min_25c_us
    assert int(re.search(r"\bWDT_MIN_PERIOD_US\s*==\s*(\d+)ULL\b", host_test).group(1)) == hw_min_us
    assert int(re.search(r"\bWDT_MAX_PERIOD_US\s*==\s*(\d+)ULL\b", host_test).group(1)) == hw_max_us

    eeprom_ms = int(re.search(r"DXL_EEPROM_TIMEOUT_MS = (\d+);", sketch).group(1))
    assert eeprom_ms >= 40 and "DXL_EEPROM_TIMEOUT_MS" in sketch[sketch.index("bool write(") :]
    assert "digitalWrite(BDPIN_DXL_PWR_EN, LOW)" in sketch and "dxl.begin" not in sketch


def test_r38_watchdog_comment_and_deadline_constants_match_host_test():  # Council R37-R38, OPUS-R37-2, OPUS-R38-1, OPUS-R38-2
    """firmware.ino's WATCHDOG_MS justification must reflect the real multi-second E + per-servo feed budget
    (configure(), E enable loop, and release()), distinguish the 25 C vs -40..85 C OSCULP32K bands, and match
    tests/firmware_host_test.cpp, app/link.py, app/teleop.py, docs/calibration.md, and README.md."""
    from app.link import ENABLE_TIMEOUT_S

    sketch = (FW / "firmware.ino").read_text()
    core = (FW / "src" / "controller.cpp").read_text()
    host_test = (ROOT / "tests" / "firmware_host_test.cpp").read_text()
    link_py = (ROOT / "app" / "link.py").read_text()
    teleop_py = (ROOT / "app" / "teleop.py").read_text()
    calibration_md = (ROOT / "docs" / "calibration.md").read_text()
    readme_md = (ROOT / "README.md").read_text()

    assert "about 130 ms" not in sketch
    assert "~206 ms" not in sketch and "~207 ms" in sketch
    assert "304 ms" in sketch and "OSCULP32K" in sketch
    assert "474-524 ms" in sketch and "431-641 ms" in sketch and "25.559-38.011 kHz" in sketch
    assert "WDT_MIN_PERIOD_US == 431033ULL" in host_test and "38011ULL" in host_test
    assert core.count("bus_.pet_watchdog();") >= 3
    rel_body = core[core.index("void Controller::release(") : core.index("bool Controller::read_angles(")]
    assert "bus_.pet_watchdog();" in rel_body

    consts: dict[str, int] = {}
    for name in ("DXL_TIMEOUT_MS", "DXL_EEPROM_TIMEOUT_MS", "DXL_EEPROM_END_ADDR", "DXL_SYNC_READ_TIMEOUT_MS", "WATCHDOG_MS"):
        m_sketch = re.search(rf"\b{name}\s*=\s*(\d+)\s*;", sketch)
        m_host = re.search(rf"\bSKETCH_{name}\s*=\s*(\d+)\s*;", host_test)
        assert m_sketch and m_host, name
        assert int(m_sketch.group(1)) == int(m_host.group(1)), (name, m_sketch.group(1), m_host.group(1))
        consts[name] = int(m_sketch.group(1))

    n = len(P.JOINTS)
    ram_tx_us = 140
    sync_read_tx_us = 270
    sync_write_us = 530
    sync_read_deadline_us = sync_read_tx_us + n * consts["DXL_SYNC_READ_TIMEOUT_MS"] * 1000
    ram_deadline_us = consts["DXL_TIMEOUT_MS"] * 1000 + ram_tx_us
    eeprom_deadline_us = consts["DXL_EEPROM_TIMEOUT_MS"] * 1000 + ram_tx_us

    realistic_lo_s = (
        sync_write_us + n * (13 * 260 + 4 * 40_000) + (sync_read_tx_us + n * 260) + n * (3 * 260)
    ) / 1e6
    realistic_hi_s = (
        sync_write_us
        + n * (13 * 900 + 4 * consts["DXL_EEPROM_TIMEOUT_MS"] * 1000)
        + (sync_read_tx_us + n * 260)
        + n * (3 * 900)
    ) / 1e6
    deadline_e_us = (
        sync_write_us
        + n * (13 * ram_deadline_us + 4 * eeprom_deadline_us)
        + sync_read_deadline_us
        + n * (3 * ram_deadline_us)
    )
    deadline_e_s = deadline_e_us / 1e6
    deadline_tick_plus_e_s = (sync_read_deadline_us + deadline_e_us) / 1e6

    assert 2.1 <= realistic_lo_s < realistic_hi_s <= 2.8, (realistic_lo_s, realistic_hi_s)
    assert deadline_e_us == 3_716_200
    assert realistic_hi_s < deadline_e_s < deadline_tick_plus_e_s < ENABLE_TIMEOUT_S
    assert ENABLE_TIMEOUT_S >= deadline_tick_plus_e_s + 0.5

    timeout_tag = f"{ENABLE_TIMEOUT_S:g} s"
    assert "~2.1-3.6 s" not in sketch
    assert "~2.1-2.8 s" in sketch and "3.72 s" in sketch and f"{timeout_tag} ENABLE_TIMEOUT_S" in sketch
    assert "3716200ULL" in host_test and f"{timeout_tag} ENABLE_TIMEOUT_S" in host_test
    assert "2.14-2.79 s" in link_py and "3.72 s" in link_py and f"ENABLE_TIMEOUT_S = {ENABLE_TIMEOUT_S:g}" in link_py
    assert "~2.1-2.8 s" in teleop_py and "3.72 s" in teleop_py and f"{timeout_tag} host ENABLE_TIMEOUT_S" in teleop_py
    assert "~2.1–2.8 s" in calibration_md and "3.72 s" in calibration_md and f"{timeout_tag} `ENABLE_TIMEOUT_S`" in calibration_md
    assert "~2.1–2.8 s" in readme_md and "3.72 s" in readme_md and f"{timeout_tag} `ENABLE_TIMEOUT_S`" in readme_md


def test_sketch_uses_nonblocking_usb_reply_tx():  # Council R6, NEON-R6-1
    """SAMD21 Serial.println() blocks up to 70 ms per stalled Bulk IN packet in USBCore.cpp, breaching RELEASE_TIME_MS.
    firmware.ino must route every reply through non-blocking ReplyTx gated on USBDevice.configured() and BK1RDY."""
    sketch = (FW / "firmware.ino").read_text()
    assert '#include "src/serial_tx.hpp"' in sketch
    assert "Serial.println(" not in sketch and "Serial.print(" not in sketch
    assert "ReplyTx" in sketch and "USBDevice.configured()" in sketch and "BK1RDY" in sketch
    assert "reply_tx.send_line(" in sketch and "reply_tx.pump(" in sketch


def test_sketch_ticks_before_pumping_serial():  # Council R6, NEON-R6-2
    """loop() must run controller->tick(now) before controller->pump(Serial, ...) so a buffered late command
    cannot run ahead of a due link-timeout or range-rule tick."""
    sketch = (FW / "firmware.ino").read_text()
    loop_body = sketch[sketch.index("void loop()") :]
    assert loop_body.index("controller->tick(") < loop_body.index("controller->pump(")


def test_sketch_schedules_next_tick_after_tick_without_stall_credit():  # Council R7/R8, NEON-R7-1, OPUS-R8-3
    """loop() must run due ticks through glove1::run_due_tick(next_tick_ms, millis, ...) so overrun
    ticks (>= CONTROL_PERIOD_MS, e.g. hub off) re-anchor using a fresh post-tick millis() read and yield
    a USB RX/TX window instead of running back-to-back, without crediting CPU duration against STALL_TIMEOUT_MS."""
    sketch = (FW / "firmware.ino").read_text()
    serial_tx = (FW / "src" / "serial_tx.hpp").read_text()
    loop_body = sketch[sketch.index("void loop()") :]
    assert re.search(r"glove1::run_due_tick\s*\(\s*next_tick_ms\s*,\s*millis\s*,", loop_body)
    assert "advance_tick_deadline(next_tick_ms, now_fn())" in serial_tx
    assert "next_tick_ms +=" not in loop_body and "next_tick_ms =" not in loop_body
    assert "credit_blocked" not in sketch and "credit_blocked" not in serial_tx


def test_docs_match_custom_dxl2_transport():  # Council R5, NEON-R5-1, OPUS-R5-2
    """README.md and docs/decisions.md must match firmware.ino's library dependencies bidirectionally
    and list firmware/src/dxl2.h's concrete OpenRB-150 hardware unknowns in the bench bring-up checklist."""
    sketch = (FW / "firmware.ino").read_text()
    readme = (ROOT / "README.md").read_text()
    decisions = (ROOT / "docs" / "decisions.md").read_text()
    assert '#include "src/dxl2.h"' in sketch and "<Dynamixel2Arduino.h>" not in sketch
    assert "src/dxl2.h" in readme and "src/dxl2.h" in decisions
    assert "arduino-cli lib install Dynamixel2Arduino" not in readme
    assert "Dynamixel2Arduino sync calls" not in readme
    assert "using Dynamixel2Arduino" not in decisions

    readme_libs = {
        tok.strip('"\'').split("@")[0]
        for line in re.findall(r"^\s*arduino-cli\s+lib\s+install\s+(.+)$", readme, re.M)
        for tok in line.split()
        if not tok.startswith("-")
    }
    std_headers = {"Arduino", "math", "stddef", "stdint", "stdio", "stdlib", "string"}
    sketch_libs = {
        Path(hdr).stem
        for hdr in re.findall(r"^\s*#include\s+<([^>]+)>", sketch, re.M)
        if Path(hdr).stem not in std_headers
    }
    assert readme_libs == sketch_libs, f"README libs {readme_libs} != sketch #includes {sketch_libs}"

    bench = readme[readme.index("Needs hardware:") : readme.index("Needs a vendor:")].lower()
    for needle in (
        "firmware/src/dxl2.h", "turnaround", "bus_idle_us", "echo", "status return level", "baud",
        "eeprom", "50 ms", "read_us", "watchdog", "usbtxsink", "firmware/src/serial_tx.hpp", "bk1rdy", "ep3",
    ):
        assert needle in bench, f"missing {needle!r} from README Needs hardware checklist"

    cal = (ROOT / "docs" / "calibration.md").read_text().lower()
    for needle in (
        "host stops reading", "bk1rdy", "usbtxsink", "nul+cr/lf", r"\x00\r\n",
        "samd21 watchdog reset", "watchdog_feed", "431–641 ms",
    ):
        assert needle in cal, f"missing {needle!r} from docs/calibration.md bench checks"

    serial_tx = (FW / "src" / "serial_tx.hpp").read_text()
    link_py = (ROOT / "app" / "link.py").read_text()
    wiring = (ROOT / "docs" / "wiring.md").read_text().lower()
    assert "'\\0', '\\r', '\\n'" in serial_tx
    assert 'b"\\x00" in raw' in link_py
    assert "nul+cr/lf" in wiring and r"\x00\r\n" in wiring

    e1 = next(line for line in decisions.splitlines() if line.startswith("| E1 |")).lower()
    for needle in ("firmware/src/dxl2.h", "turnaround", "echo", "status return level", "baud"):
        assert needle in e1, f"missing {needle!r} from docs/decisions.md E1"


# ---------------------------------------------------------------------------
# Pillar A: Host C++17 ASan+UBSan execution of controller core & firmware.ino
# ---------------------------------------------------------------------------


def test_torque_cap_link_loss_release_and_protocol_on_the_host(tmp_path: Path):
    """Host C++17 ASan+UBSan suite for firmware/src/controller.cpp + dxl2.h + serial_tx.hpp."""
    run = subprocess.run([str(build(tmp_path, "firmware_host_test.cpp"))], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and run.stdout.strip() == "0 failures" and run.stderr.strip() == "", run.stdout + run.stderr


def test_firmware_sketch_behavioral_harness(tmp_path: Path):
    """Pillar A: Compile and execute firmware/firmware.ino + firmware/src/* directly under Clang/GCC C++17
    ASan+UBSan across worn (155 mA), execution (318 mA), and glitch-debounced (155 mA) modes."""
    run = subprocess.run([str(build(tmp_path, "firmware_sketch_test.cpp"))], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and run.stdout.strip() == "0 failures" and run.stderr.strip() == "", run.stdout + run.stderr


def _mutate_sketch_tree(fw_dir: Path, rel_path: str, transform) -> None:
    target = fw_dir / rel_path
    orig = target.read_text()
    mutated = transform(orig)
    assert mutated != orig, f"mutant produced no diff in {rel_path}"
    target.write_text(mutated)


_COMPILED_SKETCH_MUTANTS: list[tuple[str, str, object]] = [
    # WDT / GCLK runtime hardware-register hazards
    ("M01_wdt_ctrl_zero_in_loop", "firmware.ino",
     lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  WDT->CTRL.reg = 0;\n")),
    ("M02_missing_wdt_sync_before_ctrl", "firmware.ino",
     lambda s: _replace_once(s, "  while (WDT->STATUS.bit.SYNCBUSY) {  // CONFIG crosses into the 1 kHz domain: enable only once it has landed\n  }\n", "")),
    ("M03_unguarded_wdt_feed_before_enable", "firmware.ino",
     lambda s: _replace_once(s, "  if (!watchdog_started || !WDT->CTRL.bit.ENABLE) return;  // never write WDT->CLEAR before GCLK_WDT and WDT are running\n", "")),
    ("M04_unsynced_wdt_clear_in_loop", "firmware.ino",
     lambda s: _replace_once(s, "if (!WDT->STATUS.bit.SYNCBUSY) WDT->CLEAR.reg = WDT_CLEAR_CLEAR_KEY;", "WDT->CLEAR.reg = WDT_CLEAR_CLEAR_KEY;")),
    ("M05_next_tick_captured_before_watchdog_begin", "firmware.ino",
     lambda s: _replace_once(s, "  watchdog_begin();\n  next_tick_ms = millis() + CONTROL_PERIOD_MS;\n",
                             "  next_tick_ms = millis() + CONTROL_PERIOD_MS;\n  watchdog_begin();\n")),
    # USB-disconnected loop() starvation & hang hazards (OPUS-R44 A1/A2/A7, NEON-R45 A3/A5)
    ("M06_loop_return_usb_unconfigured", "firmware.ino",
     lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  if (!USBDevice.configured()) return;\n")),
    ("M07_loop_return_no_serial", "firmware.ino",
     lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  if (!Serial) return;\n")),
    ("M08_loop_gate_tick_on_usb", "firmware.ino",
     lambda s: _replace_once(s, "if (glove1::run_due_tick(next_tick_ms, millis, [](uint32_t now) { controller->tick(now); }))",
                             "if (USBDevice.configured() && glove1::run_due_tick(next_tick_ms, millis, [](uint32_t now) { controller->tick(now); }))")),
    ("M09_for_j_reset_hang_in_read_state", "firmware.ino",
     lambda s: _insert_after_once(s, "    if (!ok) return false;\n    for (int j = 0; j < NUM_JOINTS; j++) {\n",
                                  "      if (!USBDevice.configured()) j = 0;\n")),
    ("M10_usb_tx_sink_ctor_hang", "firmware.ino",
     lambda s: _insert_after_once(s, "class UsbTxSink {\n public:\n",
                                  "  UsbTxSink() { for (int j = 0; j < NUM_JOINTS; j++) { if (!USBDevice.configured()) j = 0; } }\n")),
    # Out-of-bounds SRAM/MMIO corruption killed by AddressSanitizer (CARBON-R45-1, NEON-R44-2)
    ("M11_joint_ids_oob_536874788", "firmware.ino",
     lambda s: _insert_after_once(s, "  bool read_state(int32_t *position, int16_t *current_ma) override {\n",
                                  "    { int j = millis() ? 536874788 : 0; joint_ids_[j] = 0; }\n")),
    ("M12_usb_neg_subscript_wdt", "firmware.ino",
     lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  (&USB->DEVICE.CTRLA.reg)[-0x1004000] = 0;\n")),
    # Mode-jumper cap bypass via included header overload or macro (OPUS-R45-2, CARBON-R44-2)
    ("M13_serial_tx_digitalRead_shadow", "src/serial_tx.hpp",
     lambda s: _insert_after_once(s, '#include "../config.h"\n', "\nstatic inline int digitalRead(int) { return 0; }\n")),
    ("M14_define_false_true", "firmware.ino",
     lambda s: _insert_after_once(s, '#include "src/serial_tx.hpp"\n', "#define false true\n")),
    # DxlBus functional regressions (NEON-R45 A6/A7)
    ("M15_dxlbus_write_currents_noop", "firmware.ino",
     lambda s: _replace_once(s, "    return proto_.sync_write(glove1::ADDR_GOAL_CURRENT, 2, joint_ids_, goal_bytes_, NUM_JOINTS);",
                             "    return true;")),
    ("M16_dxlbus_now_ms_returns_zero", "firmware.ino",
     lambda s: _replace_once(s, "uint32_t now_ms(uint32_t) const override { return millis(); }",
                             "uint32_t now_ms(uint32_t) const override { return 0; }")),
]


def test_sketch_behavioral_harness_kills_compiled_mutants(tmp_path: Path):
    """Prove Pillar A kills real compiled C++17 ASan+UBSan mutants covering WDT/GCLK sync, USB hang/starvation,
    OOB memory corruption (joint_ids_[536874788], USB[-0x1004000]), src/serial_tx.hpp digitalRead shadowing,
    and DxlBus functional regressions."""
    if not CXX:
        pytest.skip("no host C++ compiler")
    san = _sanitizer_flags()
    # Compile controller.cpp once; each mutant only recompiles firmware_sketch_test.cpp against its mutated firmware/.
    ctrl_obj = tmp_path / "controller.o"
    comp_ctrl = subprocess.run(
        [CXX, *HOST_CXX_FLAGS, *san, "-I", str(FW), "-c", str(FW / "src" / "controller.cpp"), "-o", str(ctrl_obj)],
        capture_output=True, text=True, timeout=120,
    )
    assert comp_ctrl.returncode == 0, comp_ctrl.stderr

    survivors: list[str] = []
    for mutant_id, rel_path, transform in _COMPILED_SKETCH_MUTANTS:
        mut_dir = _copy_writable_firmware(tmp_path / mutant_id)
        _mutate_sketch_tree(mut_dir, rel_path, transform)
        exe = tmp_path / f"exe_{mutant_id}"
        comp = subprocess.run(
            [CXX, *HOST_CXX_FLAGS, *san, "-I", str(mut_dir),
             str(ROOT / "tests" / "firmware_sketch_test.cpp"), str(ctrl_obj), "-o", str(exe)],
            capture_output=True, text=True, timeout=120,
        )
        assert comp.returncode == 0, f"{mutant_id} unexpectedly failed to compile:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        if run.returncode == 0 and run.stdout.strip() == "0 failures" and run.stderr.strip() == "":
            survivors.append(mutant_id)
    assert not survivors, f"compiled Pillar A mutants survived ASan+UBSan sketch harness: {survivors}"


# ---------------------------------------------------------------------------
# Pillar B: Strict Non-Silent ARM Thumb-2 ELF Disassembly Gate (OpenRB-150)
# ---------------------------------------------------------------------------


def _openrb_compile_cmd(cli: str, sketch_dir: Path, build_dir: Path, out_dir: Path) -> list[str]:
    """Hermetic OpenRB-150 compile command: --clean + private --build-path prevent cached .o reuse from hiding warnings."""
    return [
        cli, "compile", "-b", FQBN, "--warnings", "all",
        "--clean", "--build-path", str(build_dir), "--output-dir", str(out_dir),
        str(sketch_dir),
    ]


def _find_arm_objdump(cli: str) -> str | None:
    """Locate arm-none-eabi-objdump alongside the Arduino SAMD toolchain (or PATH) without hardcoding user paths."""
    props = subprocess.run(
        [cli, "compile", "-b", FQBN, "--show-properties", str(FW)],
        capture_output=True, text=True, timeout=60,
    )
    if props.returncode == 0:
        for line in props.stdout.splitlines():
            if line.startswith("compiler.path="):
                comp_dir = Path(line.split("=", 1)[1].strip())
                for name in ("arm-none-eabi-objdump", "arm-none-eabi-objdump.exe"):
                    cand = comp_dir / name
                    if cand.is_file():
                        return str(cand)
    return shutil.which("arm-none-eabi-objdump")


# Whole-binary SAMD21/ARM MMIO address isolation ranges and exact allowed core/sketch symbols.
_ELF_MMIO_RULES: tuple[tuple[str, int, int, frozenset[str]], ...] = (
    ("PM", 0x40000400, 0x400007FF, frozenset({"SystemInit", "init", "USBDeviceClass::init()"})),
    ("SYSCTRL", 0x40000800, 0x40000BFF, frozenset({"SystemInit"})),
    ("GCLK", 0x40000C00, 0x40000FFF, frozenset({
        "watchdog_begin()", "setup", "SystemInit", "init", "SERCOM::initClockNVIC()", "USBDeviceClass::init()",
    })),
    ("WDT/RTC/EIC", 0x40001000, 0x40001FFF, frozenset({"watchdog_feed()", "watchdog_begin()", "setup"})),
    ("SCS/NVIC/SysTick", 0xE000E000, 0xE000EFFF, frozenset({
        "init", "micros", "SERCOM::initClockNVIC()", "USBDeviceClass::init()", "Uart::write(unsigned char)", "tickReset",
    })),
)

# Whole-binary call-target allowlists: any sketch function, helper, or global constructor calling these fails loudly.
_ELF_ALLOWED_CALLERS: dict[str, frozenset[str]] = {
    "SystemInit": frozenset({"Reset_Handler"}),
    "init": frozenset({"main"}),
    "USB_SetHandler": frozenset({"USBDeviceClass::init()"}),
    "initiateReset": frozenset({"Serial_::setup(arduino::USBSetup&)"}),
    "cancelReset": frozenset({"Serial_::setup(arduino::USBSetup&)"}),
    "tickReset": frozenset({"SysTick_DefaultHandler"}),
    "delay": frozenset({"main", "setup", "execution_jumper()"}),
    "watchdog_feed()": frozenset({"loop", "DxlBus::pet_watchdog()"}),
    "SysTick_Config": frozenset(),
    "NVIC_DisableIRQ": frozenset(),
    "NVIC_SystemReset": frozenset(),
    "pulseIn": frozenset(),
    "attachInterrupt": frozenset(),
    "delayMicroseconds": frozenset(),
    "Serial_::operator bool()": frozenset(),
    "Serial_::find": frozenset(),
    "arduino::Stream::find": frozenset(),
}

_ELF_ALLOWED_IRQ_MASK_FNS = frozenset({
    "__Guard::__Guard()",
    "arduino::SafeRingBufferN<256>::read_char()",
    "arduino::SafeRingBufferN<256>::store_char(unsigned char)",
    "tickReset",
})

_ELF_BRANCH_RE = re.compile(r"\bb(?:lx?)?(?:\.n|\.w)?\s+[0-9a-fA-F]+\s+<([^>+]+)>")
_ELF_HEX_WORD_RE = re.compile(r"(?:\.word\s+0x|#0x|\b0x)([0-9a-fA-F]{8})\b")
_ELF_IRQ_MASK_RE = re.compile(r"\b(?:cpsid|wfi|wfe)\b|\bmsr\s+primask\b", re.I)


def _assert_openrb_elf_wdt_isolation(cli: str, elf_path: Path) -> None:
    """Pillar B: Inspect complete ARM Thumb-2 ELF disassembly of firmware.ino.elf.

    Skips explicitly (never returns silently) if arm-none-eabi-objdump or firmware.ino.elf is missing.
    Verifies whole-binary MMIO isolation (PM/SYSCTRL/GCLK/WDT/SCS), forbidden core-API call isolation across
    every function and static constructor, unmodified weak sysTickHook stub, and positive compiled setup()/loop()
    calls (digitalRead, both worn/execution Controller::Controller paths, Controller::begin, watchdog_feed, tick).
    """
    objdump = _find_arm_objdump(cli)
    if not objdump:
        pytest.skip("arm-none-eabi-objdump not found next to compiler.path or on PATH: OpenRB-150 ELF unchecked")
    if not elf_path.is_file():
        pytest.skip(f"OpenRB-150 ELF not found at {elf_path}: ELF isolation unchecked")

    res = subprocess.run([objdump, "-d", "-C", str(elf_path)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]

    fn_lines: dict[str, list[str]] = {}
    mmio_refs: dict[str, dict[str, set[int]]] = {name: {} for name, *_ in _ELF_MMIO_RULES}
    bad_calls: list[str] = []
    bad_irq_fns: set[str] = set()

    cur_fn: str | None = None
    for line in res.stdout.splitlines():
        m_fn = re.match(r"^[0-9a-fA-F]+\s+<(.+)>:$", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            fn_lines[cur_fn] = []
            continue
        if cur_fn is None:
            continue
        fn_lines[cur_fn].append(line)
        body = line.split(":", 1)[1] if ":" in line else line

        for m_hex in _ELF_HEX_WORD_RE.finditer(body):
            val = int(m_hex.group(1), 16)
            for name, lo, hi, _ in _ELF_MMIO_RULES:
                if lo <= val <= hi:
                    mmio_refs[name].setdefault(cur_fn, set()).add(val)

        for m_br in _ELF_BRANCH_RE.finditer(body):
            tgt = m_br.group(1)
            if tgt == cur_fn:
                continue
            for forbidden_tgt, allowed_callers in _ELF_ALLOWED_CALLERS.items():
                if tgt == forbidden_tgt or tgt.startswith(forbidden_tgt + "("):
                    if cur_fn not in allowed_callers:
                        bad_calls.append(f"{cur_fn} -> {tgt}")

        if _ELF_IRQ_MASK_RE.search(body) and cur_fn not in _ELF_ALLOWED_IRQ_MASK_FNS:
            bad_irq_fns.add(cur_fn)

    for name, _, _, allowed_fns in _ELF_MMIO_RULES:
        bad = {fn: sorted(hex(v) for v in vals) for fn, vals in mmio_refs[name].items() if fn not in allowed_fns}
        assert not bad, f"unexpected {name} MMIO references in compiled OpenRB-150 ELF: {bad}"

    assert not bad_calls, f"forbidden core/watchdog/clock calls in compiled OpenRB-150 ELF: {sorted(set(bad_calls))}"
    assert not bad_irq_fns, f"unexpected IRQ-masking/sleep instructions in compiled ELF: {sorted(bad_irq_fns)}"

    # Weak sysTickHook must remain the default core stub (no calls / no WDT feeding from SysTick ISR).
    if "sysTickHook" in fn_lines:
        hook_asm = "\n".join(fn_lines["sysTickHook"])
        assert not _ELF_BRANCH_RE.search(hook_asm), f"sysTickHook overridden with call/branch:\n{hook_asm}"

    # Positive checks proving real compiled WDT, mode-jumper, setup(), and loop() code is present and live.
    wdt_refs = mmio_refs["WDT/RTC/EIC"]
    gclk_refs = mmio_refs["GCLK"]
    assert "watchdog_feed()" in wdt_refs and 0x40001000 in wdt_refs["watchdog_feed()"], wdt_refs
    feed_asm = "\n".join(fn_lines.get("watchdog_feed()", ()))
    assert re.search(r"\bstrb\s+r\d+,\s*\[r\d+,\s*#8\]", feed_asm), f"watchdog_feed() missing WDT->CLEAR store:\n{feed_asm}"
    assert not re.search(r"\bstr[bh]?\s+r\d+,\s*\[r\d+,\s*#[01]\]", feed_asm), (
        f"watchdog_feed() unexpectedly writes WDT->CTRL/CONFIG:\n{feed_asm}"
    )
    assert any(0x40001000 in wdt_refs.get(fn, ()) for fn in ("setup", "watchdog_begin()")), wdt_refs
    assert any(0x40000C00 in gclk_refs.get(fn, ()) for fn in ("setup", "watchdog_begin()")), gclk_refs

    setup_asm = "\n".join(fn_lines.get("setup", ()))
    jumper_asm = "\n".join(fn_lines.get("execution_jumper()", ()))
    loop_asm = "\n".join(fn_lines.get("loop", ()))
    assert "<digitalRead>" in (setup_asm + "\n" + jumper_asm), "compiled setup()/execution_jumper() missing <digitalRead> call"
    assert "<glove1::Controller::Controller(glove1::Bus&, bool)>" in setup_asm, "compiled setup() missing Controller ctor"
    assert "movs\tr2, #0" in setup_asm and "movs\tr2, #1" in setup_asm, (
        "compiled setup() constant-folded Controller execution_mode bool (both worn #0 and exec #1 paths must be live)"
    )
    assert "<glove1::Controller::begin(unsigned long)>" in setup_asm, "compiled setup() missing Controller::begin()"
    assert "<watchdog_feed()>" in loop_asm or 0x40001000 in wdt_refs.get("loop", ()), "compiled loop() missing watchdog_feed()"
    assert "<glove1::Controller::tick(unsigned long)>" in loop_asm, "compiled loop() missing Controller::tick()"


def test_elf_isolation_skips_when_objdump_or_elf_missing(tmp_path: Path, monkeypatch):
    """OPUS-R45-1 / NEON-R45-1 / CARBON-R45-1: _assert_openrb_elf_wdt_isolation must raise pytest.skip.Exception
    (NEVER silently return None) when arm-none-eabi-objdump or firmware.ino.elf is absent."""
    fake_elf = tmp_path / "firmware.ino.elf"
    fake_elf.write_bytes(b"")
    monkeypatch.setattr(sys.modules[__name__], "_find_arm_objdump", lambda _cli: None)
    with pytest.raises(pytest.skip.Exception):
        _assert_openrb_elf_wdt_isolation("arduino-cli", fake_elf)

    monkeypatch.setattr(sys.modules[__name__], "_find_arm_objdump", lambda _cli: "/usr/bin/true")
    with pytest.raises(pytest.skip.Exception):
        _assert_openrb_elf_wdt_isolation("arduino-cli", tmp_path / "missing.elf")


def test_firmware_compiles_for_the_openrb_150(tmp_path: Path):
    cli = shutil.which("arduino-cli")
    if not cli:
        pytest.skip("arduino-cli not installed (README: Firmware)")
    cores = subprocess.run([cli, "core", "list"], capture_output=True, text=True, timeout=120).stdout
    if "OpenRB-150" not in cores:
        pytest.skip("arduino-cli OpenRB-150 board package not installed (README: Firmware)")
    build_dir = tmp_path / "build"
    out_dir = tmp_path / "out"
    r = subprocess.run(
        _openrb_compile_cmd(cli, FW, build_dir, out_dir),
        capture_output=True, text=True, timeout=900,
    )
    combined = r.stdout + r.stderr
    assert r.returncode == 0, combined[-4000:]
    assert "warning:" not in combined.lower(), f"OpenRB-150 build emitted warnings (OPUS-R6-2):\n{combined[-4000:]}"
    _assert_openrb_elf_wdt_isolation(cli, build_dir / "firmware.ino.elf")


_ELF_ARM_MUTANTS: list[tuple[str, str, object]] = [
    ("ELF_M1_SystemInit_in_DxlBus", "firmware.ino",
     lambda s: _insert_after_once(s, "  bool read_state(int32_t *position, int16_t *current_ma) override {\n",
                                  "    if (read_us_ > 0) SystemInit();\n")),
    ("ELF_M2_SysTick_Config_and_NVIC_DisableIRQ", "firmware.ino",
     lambda s: _insert_after_once(s, "  bool read_state(int32_t *position, int16_t *current_ma) override {\n",
                                  "    if (read_us_ > 0) { SysTick_Config(0xFFFFFFUL); NVIC_DisableIRQ(USB_IRQn); }\n")),
    ("ELF_M3_UsbTxSink_ctor_USB_SetHandler", "firmware.ino",
     lambda s: _insert_after_once(s, "class UsbTxSink {\n public:\n",
                                  "  static void drop_usb() {}\n  UsbTxSink() { USB_SetHandler(drop_usb); }\n")),
    ("ELF_M4_serial_tx_digitalRead_shadow", "src/serial_tx.hpp",
     lambda s: _insert_after_once(s, '#include "../config.h"\n', "\nstatic inline int digitalRead(int) { return 0; }\n")),
]


def test_openrb_elf_isolation_kills_arm_bypass_mutants(tmp_path: Path):
    """Prove Pillar B catches real zero-warning OpenRB-150 ARM Thumb-2 bypasses (SystemInit, SysTick_Config +
    NVIC_DisableIRQ, UsbTxSink static-ctor USB_SetHandler, and src/serial_tx.hpp digitalRead overload)."""
    cli = shutil.which("arduino-cli")
    if not cli:
        pytest.skip("arduino-cli not installed")
    cores = subprocess.run([cli, "core", "list"], capture_output=True, text=True, timeout=120).stdout
    if "OpenRB-150" not in cores:
        pytest.skip("arduino-cli OpenRB-150 board package not installed")
    if not _find_arm_objdump(cli):
        pytest.skip("arm-none-eabi-objdump not installed")

    # Reuse one private build_dir for SAMD core.a caching while wiping sketch/ objects + ELF before each mutant.
    build_dir = tmp_path / "build"
    out_dir = tmp_path / "out"
    for mutant_id, rel_path, transform in _ELF_ARM_MUTANTS:
        mut_dir = _copy_writable_firmware(tmp_path / mutant_id)
        _mutate_sketch_tree(mut_dir, rel_path, transform)
        if (build_dir / "sketch").exists():
            shutil.rmtree(build_dir / "sketch")
        elf_path = build_dir / f"{mutant_id}.ino.elf"
        # Rename firmware.ino -> <mutant_id>.ino so arduino-cli accepts the folder name cleanly.
        (mut_dir / "firmware.ino").rename(mut_dir / f"{mutant_id}.ino")
        if elf_path.exists():
            elf_path.unlink()
        comp = subprocess.run(
            [cli, "compile", "-b", FQBN, "--warnings", "all",
             "--build-path", str(build_dir), "--output-dir", str(out_dir), str(mut_dir)],
            capture_output=True, text=True, timeout=900,
        )
        assert comp.returncode == 0, f"{mutant_id} failed to compile:\n{(comp.stdout + comp.stderr)[-2000:]}"
        assert "warning:" not in (comp.stdout + comp.stderr).lower(), f"{mutant_id} emitted warnings"
        assert elf_path.is_file(), f"missing ELF {elf_path}"
        with pytest.raises(AssertionError):
            _assert_openrb_elf_wdt_isolation(cli, elf_path)
