"""Firmware acceptance (docs/spec.md; docs/safety.md S1, S2; decisions F1-F6).

The command protocol, the torque cap, the joint-range rule and the link-loss release live in hardware-free
C++ (firmware/src/controller.cpp). It is compiled with the host compiler and run against thirteen pretend
servos (tests/fake_bus.hpp). The device build needs arduino-cli with the OpenRB-150 board package; a check
whose tool is missing is skipped with the reason, never passed.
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
            warnings.warn(f"host C++ compiler {CXX!r} does not support ASan+UBSan; running unsanitized", RuntimeWarning, stacklevel=2)
            return ()
        run = subprocess.run([str(exe)], capture_output=True, timeout=60)
        if run.returncode != 0:
            warnings.warn(f"host ASan+UBSan probe failed (rc={run.returncode}); running unsanitized", RuntimeWarning, stacklevel=2)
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


def test_torque_cap_link_loss_release_and_protocol_on_the_host(tmp_path: Path):
    """The C++ suite: cap never exceeded in either mode or command, servos' own limit set and confirmed,
    link loss releases all thirteen joints within RELEASE_TIME_MS, a dead controller trips the servos'
    own watchdog, range rule, position goals, home capture, parsing."""
    run = subprocess.run([str(build(tmp_path, "firmware_host_test.cpp"))], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and run.stdout.strip() == "0 failures" and run.stderr.strip() == "", run.stdout + run.stderr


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


def test_the_board_watchdog_and_the_mode_jumper_are_set_up_safely():  # Neon review 2026-12-02, glove1 minor
    """SAMD21: a WDT CONFIG write is synchronised into the watchdog's 1 kHz clock domain, so CTRL waits for it. The
    mode jumper is sampled several times at boot and execution mode needs every sample low: a glitch keeps worn."""
    sketch = (FW / "firmware.ino").read_text()
    body = sketch[sketch.index("static void watchdog_begin()") : sketch.index("static void watchdog_feed()")]
    gendiv, genctrl = body.index("GCLK->GENDIV.reg"), body.index("GCLK->GENCTRL.reg")
    clk, config, ctrl = body.index("GCLK->CLKCTRL.reg"), body.index("WDT->CONFIG.reg"), body.index("WDT->CTRL.reg")
    assert "while (GCLK->STATUS.bit.SYNCBUSY)" in body[gendiv:genctrl]
    assert "while (GCLK->STATUS.bit.SYNCBUSY)" in body[clk:config]
    assert "while (WDT->STATUS.bit.SYNCBUSY)" in body[config:ctrl]
    eeprom_ms = int(re.search(r"DXL_EEPROM_TIMEOUT_MS = (\d+);", sketch).group(1))
    assert eeprom_ms >= 40 and "DXL_EEPROM_TIMEOUT_MS" in sketch[sketch.index("bool write(") :]
    m = re.search(r"static bool execution_jumper\(\) \{(.*?)\n\}", sketch, re.S)
    assert m and "digitalRead(MODE_PIN) != LOW" in m.group(1) and "return false" in m.group(1)
    assert int(re.search(r"MODE_SAMPLES = (\d+);", sketch).group(1)) >= 5
    assert "Controller the_controller(bus, execution_jumper())" in sketch
    # OpenRB-150 onboard DXL power FET stays LOW (external hub power, docs/wiring.md W3) and setup() has no delay(500).
    assert "digitalWrite(BDPIN_DXL_PWR_EN, LOW)" in sketch and "delay(500)" not in sketch and "dxl.begin" not in sketch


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

    # OPUS-R38-1: derive realistic worst-case E and sketch all-deadline upper bound directly from sketch constants
    # using the exact Controller::handle("E") / configure() operation counts and verify parity across all 6 locations.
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
    assert ENABLE_TIMEOUT_S >= deadline_tick_plus_e_s + 0.5  # USB/OS margin above all-deadline tick + E

    # Verify all 6 locations agree on realistic worst case (~2.1-2.8 s / 2.14-2.79 s), 3.72 s deadline bound, and ENABLE_TIMEOUT_S.
    timeout_tag = f"{ENABLE_TIMEOUT_S:g} s"
    assert "~2.1-3.6 s" not in sketch
    assert "~2.1-2.8 s" in sketch and "3.72 s" in sketch and f"{timeout_tag} ENABLE_TIMEOUT_S" in sketch
    assert "3716200ULL" in host_test and f"{timeout_tag} ENABLE_TIMEOUT_S" in host_test
    assert "2.14-2.79 s" in link_py and "3.72 s" in link_py and f"ENABLE_TIMEOUT_S = {ENABLE_TIMEOUT_S:g}" in link_py
    assert "~2.1-2.8 s" in teleop_py and "3.72 s" in teleop_py and f"{timeout_tag} host ENABLE_TIMEOUT_S" in teleop_py
    assert "~2.1–2.8 s" in calibration_md and "3.72 s" in calibration_md and f"{timeout_tag} `ENABLE_TIMEOUT_S`" in calibration_md
    assert "~2.1–2.8 s" in readme_md and "3.72 s" in readme_md and f"{timeout_tag} `ENABLE_TIMEOUT_S`" in readme_md


def test_r40_watchdog_registers_derive_nominal_and_min_period():  # Council R40, OPUS-R39-2(b)
    """Parse SAM D21 GCLK/WDT hardware register writes in firmware/firmware.ino's watchdog_begin()
    and verify the true hardware nominal WDT period and -40..85 C minimum period match WATCHDOG_MS
    (500 ms) and tests/firmware_host_test.cpp's WDT_MIN_PERIOD_US (431033 us)."""
    sketch = (FW / "firmware.ino").read_text()
    host_test = (ROOT / "tests" / "firmware_host_test.cpp").read_text()

    raw_body = sketch[sketch.index("static void watchdog_begin()") : sketch.index("static void watchdog_feed()")]
    body = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", raw_body, flags=re.S))

    m_gendiv = re.search(r"GCLK->GENDIV\.reg\s*=\s*([^;]+);", body)
    m_genctrl = re.search(r"GCLK->GENCTRL\.reg\s*=\s*([^;]+);", body)
    m_clkctrl = re.search(r"GCLK->CLKCTRL\.reg\s*=\s*([^;]+);", body)
    m_wdt_cfg = re.search(r"WDT->CONFIG\.reg\s*=\s*([^;]+);", body)
    m_wdt_ctrl = re.search(r"WDT->CTRL\.reg\s*=\s*([^;]+);", body)
    assert all((m_gendiv, m_genctrl, m_clkctrl, m_wdt_cfg, m_wdt_ctrl)), body

    gendiv_expr = m_gendiv.group(1)
    genctrl_expr = m_genctrl.group(1)
    clkctrl_expr = m_clkctrl.group(1)
    wdt_cfg_expr = m_wdt_cfg.group(1)
    wdt_ctrl_expr = m_wdt_ctrl.group(1)

    m_gen_id = re.search(r"\bGCLK_GENDIV_ID\(\s*([^)]+?)\s*\)", gendiv_expr)
    m_div = re.search(r"\bGCLK_GENDIV_DIV\(\s*([^)]+?)\s*\)", gendiv_expr)
    m_ctrl_id = re.search(r"\bGCLK_GENCTRL_ID\(\s*([^)]+?)\s*\)", genctrl_expr)
    m_clk_gen = re.search(r"\bGCLK_CLKCTRL_GEN_GCLK(\d+)\b", clkctrl_expr)
    assert m_gen_id and m_div and m_ctrl_id and m_clk_gen, (gendiv_expr, genctrl_expr, clkctrl_expr)

    gen_id = int(m_gen_id.group(1), 0)
    div_val = int(m_div.group(1), 0)
    assert int(m_ctrl_id.group(1), 0) == gen_id
    assert int(m_clk_gen.group(1), 0) == gen_id
    assert re.search(r"\bGCLK_GENCTRL_GENEN\b", genctrl_expr)
    assert re.search(r"\bGCLK_GENCTRL_SRC_OSCULP32K\b", genctrl_expr)
    has_divsel = bool(re.search(r"\bGCLK_GENCTRL_DIVSEL\b", genctrl_expr))
    assert has_divsel, "GCLK2 must use GCLK_GENCTRL_DIVSEL (power-of-two divider)"
    assert re.search(r"\bGCLK_CLKCTRL_ID_WDT\b", clkctrl_expr)
    assert re.search(r"\bGCLK_CLKCTRL_CLKEN\b", clkctrl_expr)

    # SAM D21 CMSIS wdt.h WDT_CONFIG_PER_* cycle counts.
    wdt_per_cycles = {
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
    m_per = re.search(r"\bWDT_CONFIG_PER_(\d+K?)\b", wdt_cfg_expr)
    assert m_per and m_per.group(1) in wdt_per_cycles, wdt_cfg_expr
    assert "WDT_CONFIG_WINDOW" not in wdt_cfg_expr
    assert re.search(r"\bWDT_CTRL_ENABLE\b", wdt_ctrl_expr)
    assert not re.search(r"\bWDT_CTRL_WEN\b", wdt_ctrl_expr)

    divider = (1 << (div_val + 1)) if has_divsel else max(1, div_val)
    per_cycles = wdt_per_cycles[m_per.group(1)]
    total_osculp_cycles = per_cycles * divider

    # SAM D21 OSCULP32K frequency bounds: 32.768 kHz nominal, 34.570 kHz max at 25 C,
    # 25.559-38.011 kHz over -40..85 C.
    assert (total_osculp_cycles * 1000) % 32_768 == 0
    hw_nominal_ms = (total_osculp_cycles * 1000) // 32_768
    hw_min_25c_us = (total_osculp_cycles * 1_000_000) // 34_570
    hw_min_us = (total_osculp_cycles * 1_000_000) // 38_011
    hw_max_us = (total_osculp_cycles * 1_000_000) // 25_559

    sketch_watchdog_ms = int(re.search(r"\bWATCHDOG_MS\s*=\s*(\d+)\s*;", sketch).group(1))
    host_watchdog_ms = int(re.search(r"\bSKETCH_WATCHDOG_MS\s*=\s*(\d+)\s*;", host_test).group(1))
    host_min_25c_us = int(re.search(r"\bWDT_MIN_PERIOD_25C_US\s*==\s*(\d+)ULL\b", host_test).group(1))
    host_min_us = int(re.search(r"\bWDT_MIN_PERIOD_US\s*==\s*(\d+)ULL\b", host_test).group(1))
    host_max_us = int(re.search(r"\bWDT_MAX_PERIOD_US\s*==\s*(\d+)ULL\b", host_test).group(1))

    assert hw_nominal_ms == sketch_watchdog_ms == host_watchdog_ms == 500, (
        hw_nominal_ms,
        sketch_watchdog_ms,
        host_watchdog_ms,
    )
    assert hw_min_25c_us == host_min_25c_us == 473_936, (hw_min_25c_us, host_min_25c_us)
    assert hw_min_us == host_min_us == 431_033, (hw_min_us, host_min_us)
    assert hw_max_us == host_max_us == 641_026, (hw_max_us, host_max_us)
    assert hw_min_us > 306_650  # leaves > 124 ms margin above worst-case inter-feed gap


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

    # Bidirectional check: every library installed by README's `arduino-cli lib install` is #included in firmware.ino, and vice versa.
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

    # Bench bring-up checklist in README.md must explicitly list dxl2.h's and UsbTxSink's concrete hardware unknowns.
    bench = readme[readme.index("Needs hardware:") : readme.index("Needs a vendor:")].lower()
    for needle in (
        "firmware/src/dxl2.h", "turnaround", "bus_idle_us", "echo", "status return level", "baud",
        "eeprom", "50 ms", "read_us", "watchdog", "usbtxsink", "firmware/src/serial_tx.hpp", "bk1rdy", "ep3",
    ):
        assert needle in bench, f"missing {needle!r} from README Needs hardware checklist"

    # Calibration section 4 bench table must cover the non-blocking USB TX gate ("Host stops reading") and poison separator.
    cal = (ROOT / "docs" / "calibration.md").read_text().lower()
    for needle in ("host stops reading", "bk1rdy", "usbtxsink", "nul+cr/lf", r"\x00\r\n"):
        assert needle in cal, f"missing {needle!r} from docs/calibration.md bench checks"

    # Poison recovery separator parity across firmware/src/serial_tx.hpp, app/link.py, and docs/wiring.md (CARBON-R8-1).
    serial_tx = (FW / "src" / "serial_tx.hpp").read_text()
    link_py = (ROOT / "app" / "link.py").read_text()
    wiring = (ROOT / "docs" / "wiring.md").read_text().lower()
    assert "'\\0', '\\r', '\\n'" in serial_tx
    assert 'b"\\x00" in raw' in link_py
    assert "nul+cr/lf" in wiring and r"\x00\r\n" in wiring

    # Decision E1 must document the transport replacement and its bench verification items.
    e1 = next(line for line in decisions.splitlines() if line.startswith("| E1 |")).lower()
    for needle in ("firmware/src/dxl2.h", "turnaround", "echo", "status return level", "baud"):
        assert needle in e1, f"missing {needle!r} from docs/decisions.md E1"


def _openrb_compile_cmd(cli: str, sketch_dir: Path, build_dir: Path, out_dir: Path) -> list[str]:
    """Hermetic OpenRB-150 compile command: --clean + private --build-path prevent cached .o reuse from hiding warnings."""
    return [
        cli, "compile", "-b", FQBN, "--warnings", "all",
        "--clean", "--build-path", str(build_dir), "--output-dir", str(out_dir),
        str(sketch_dir),
    ]


def test_firmware_compiles_for_the_openrb_150(tmp_path: Path):
    cli = shutil.which("arduino-cli")
    if not cli:
        pytest.skip("arduino-cli not installed (README: Firmware)")
    cores = subprocess.run([cli, "core", "list"], capture_output=True, text=True, timeout=120).stdout
    if "OpenRB-150" not in cores:
        pytest.skip("arduino-cli OpenRB-150 board package not installed (README: Firmware)")
    r = subprocess.run(
        _openrb_compile_cmd(cli, FW, tmp_path / "build", tmp_path / "out"),
        capture_output=True, text=True, timeout=900,
    )
    combined = r.stdout + r.stderr
    assert r.returncode == 0, combined[-4000:]
    assert "warning:" not in combined.lower(), f"OpenRB-150 build emitted warnings (OPUS-R6-2):\n{combined[-4000:]}"
