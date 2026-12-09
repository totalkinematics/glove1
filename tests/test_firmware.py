"""Firmware acceptance (docs/spec.md; docs/safety.md S1, S2; decisions F1-F6).

Verification is structured into three compiler- and binary-backed pillars:
  - Pillar A (host C++17 ASan+UBSan behavioral execution): compiles and runs
    - `tests/firmware_host_test.cpp` (controller core + protocol + safety rules against `tests/fake_bus.hpp`)
    - `tests/firmware_sketch_test.cpp` (executes `firmware/firmware.ino` + `firmware/src/*` directly with
      OpenRB-150 SAMD board macros defined against SAMD21 hardware-precondition mocks and a wire-timed
      virtual 13-servo Protocol 2.0 bus across worn, execution, and glitch-debounced modes, verifying
      PINCFG.INEN=0 + delay(1) mode-jumper debounce, GCLK per-ID non-clobber & ordering, Enable-Protected
      WDT->CONFIG, clocked WDT SYNCBUSY, warm-reset WDT clear guards, DXL_SERIAL ordering, EEPROM vs RAM vs
      Sync Read wire timeouts, signed DxlBus::read_state() unpacking + outward range clamping, 0x80 HW alert
      fault release, partial/silent dead-bus handling, non-blocking USB TX, and ASan+UBSan memory safety).
  - Pillar B (non-silent ARM Thumb-2 ELF + sketch/controller object gate): compiles `firmware/` for
    `OpenRB-150:samd:OpenRB-150` with `--warnings all --clean` and inspects `firmware.ino.elf`,
    `sketch/firmware.ino.cpp.o`, AND `sketch/src/controller.cpp.o` (plus any other `sketch/src/**/*.o`)
    via `arm-none-eabi-objdump` to verify:
    - whole-binary MMIO isolation across the full SAMD21G18A peripheral map (HPB0 PAC0/PM/SYSCTRL/GCLK/WDT/RTC/EIC,
      HPB1 PAC1/DSU/NVMCTRL/PORT/DMAC/USB/MTB/SBMATRIX, HPB2 PAC2/EVSYS/SERCOM0..5/TCC/TC/ADC/AC/DAC/PTC/I2S,
      PORT_IOBUS, and Cortex-M0+ PPB/SCS) in `.text` and `.data` (plus 1-byte-stride `.data*`/`.rodata*` scans
      in every sketch/controller object), cross-checked directly against the installed CMSIS-Atmel `samd21g18a.h`;
    - exact unmodified weak core hooks (`sysTickHook`, `yield`, `initVariant`, `resetExternalChip`, `main`,
      absent `arduino::serialEventRun()` / `TC5_Handler`, all 27 weak `Dummy_Handler` vectors, plus `USB_Handler`
      and `SERCOM2/4/5_Handler`), cross-checked directly against the installed OpenRB-150 core headers/startup files;
    - sketch & controller object relocations, 1-byte-stride `.data*`/`.rodata*` scans, indirect `blx`
      restriction, and float-aware Thumb-1 shifted-immediate / `mvns` / `rsbs` / `negs` MMIO synthesis detection;
    - concrete Thumb-1 execution of compiled `setup()` through `Controller::Controller(Bus&, bool)` AND
      `watchdog_begin()` proving real control-flow and data-flow dependence from `pinMode(MODE_PIN, INPUT_PULLUP)` ->
      `digitalRead(MODE_PIN)` + `delay(1)` -> stored `cap_ma_` across worn (`155 mA`), execution (`318 mA`),
      and glitch (`155 mA`) pin sequences, plus exact GCLK2/WDT register values (rejecting `WDT_CTRL_ALWAYSON`
      and `WDT_CTRL_WEN` under SAMD21 write-once `ALWAYSON` + enable-protected `CONFIG` semantics).
    If `arduino-cli`, `arm-none-eabi-objdump`, the ELF, `firmware.ino.cpp.o`, or `src/controller.cpp.o`
    is missing, the check calls `pytest.skip(reason)` — never passes silently.
  - Pillar C (scoped static timing, preprocessor parity, & documentation parity): verifies generated
    `config.h`, Protocol 2.0 wire timing, SAM D21 OSCULP32K WDT arithmetic bounds (`431..641 ms`), deadline
    constant parity, zero untested `#if`/`#ifdef`/`#define` smuggling in `firmware/`, and README/docs parity.
"""

from __future__ import annotations

import functools
import math
import re
import shutil
import struct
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


def build(tmp_path: Path, test_source: str, *, extra_flags: tuple[str, ...] = (), name_suffix: str = "") -> Path:
    if not CXX:
        pytest.skip("no host C++ compiler")
    exe = tmp_path / f"{Path(test_source).stem}{name_suffix}"
    r = subprocess.run(
        [CXX, *HOST_CXX_FLAGS, *_sanitizer_flags(), *extra_flags, "-I", str(FW),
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


def _strip_cpp_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string literals and line boundaries."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == quote:
                    break
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
        else:
            out.append(c)
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Pillar C: Config generation, wire budget, OSCULP32K WDT timing,
#           preprocessor parity, & documentation parity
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


def _strip_cpp_strings(text: str) -> str:
    """Replace C++ string/character literal contents with spaces so prose words cannot match type/cast regexes."""
    return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', text)


def _assert_pillar_c_source_guards(fw_dir: Path = FW) -> None:
    """Close the Pillar A <-> Pillar B preprocessor & target-width seam (NEON/CARBON/OPUS-R46-2, R47, R49, R50):
    - Every C/C++/Arduino file under firmware/ (other than generated config.h) must be explicitly allowlisted.
    - firmware.ino and firmware/src/* must contain no conditional-compilation blocks or macro-shadowing
      `#define` directives outside the exact documented allowlist.
    - firmware.ino and firmware/src/* must contain no target-width / architecture-conditional expressions
      (including `sizeof(&var)` / `sizeof(this)` / pointer `sizeof`, `alignof`, `UINTPTR_MAX`, `__arm__`,
      `__*_(MAX|MIN|WIDTH|SIZEOF)*`, `numeric_limits`, negative/complement width probes like `(size_t)(-1)`
      or `~0UL`), no `__attribute__` / `.init_array` / `.preinit_array` / inline `asm`, no bare `volatile`,
      no `uintptr_t`/`intptr_t`/`ssize_t`/`ptrdiff_t`, no C-style pointer casts, and no un-allowlisted
      `sizeof`, `reinterpret_cast`, `long` types, or single-`L`/`UL` integer literals."""
    allowed_conds: dict[str, list[str]] = {
        "firmware.ino": ["#if defined(BDPIN_DXL_PWR_EN)", "#endif"],
        "src/controller.cpp": ["#if defined(__clang__)", "#endif"],
        "src/controller.h": [],
        "src/dxl2.h": [],
        "src/serial_tx.hpp": [],
    }
    allowed_defines: dict[str, list[str]] = {
        "firmware.ino": ["#define DXL_SERIAL Serial1"],
        "src/controller.cpp": [],
        "src/controller.h": [],
        "src/dxl2.h": [],
        "src/serial_tx.hpp": [],
    }
    discovered = {
        p.relative_to(fw_dir).as_posix()
        for p in fw_dir.rglob("*")
        if p.is_file() and p.suffix in {".ino", ".h", ".hpp", ".c", ".cpp"} and p.name != "config.h"
    }
    assert discovered == set(allowed_conds), (
        f"unexpected/missing C/C++ source files in firmware/: discovered={sorted(discovered)} "
        f"allowlisted={sorted(allowed_conds)}"
    )
    target_width_re = re.compile(
        r"(?:\bsizeof\s*(?:\(\s*(?:&|this\b|nullptr\b|void\b|long\b|size_t\b|ssize_t\b|ptrdiff_t\b"
        r"|uintptr_t\b|intptr_t\b|[^)]*\*)|&|this\b)"
        r"|\b(?:alignof|_Alignof|UINTPTR_MAX|INTPTR_MAX|SIZE_MAX|PTRDIFF_MAX|LONG_MAX|ULONG_MAX"
        r"|__arm__|__thumb__|__ARM_\w*|__x86_64__|__aarch64__|__APPLE__|__linux__"
        r"|__attribute__|__asm__|__asm|asm|volatile|uintptr_t|intptr_t|ssize_t|ptrdiff_t|numeric_limits"
        r"|__\w+_(?:MAX|MIN|WIDTH|SIZEOF)\w*)\b"
        r"|\.(?:pre)?init_array\b)"
    )
    neg_width_probe_re = re.compile(
        r"(?:\(\s*(?:size_t|ssize_t|ptrdiff_t|unsigned\s+long|signed\s+long|long|uintptr_t|intptr_t)\s*\)\s*(?:\(\s*[-~]\s*\d+\s*\)|[-~]\s*\d+)"
        r"|~\s*\(?\s*(?:\(\s*(?:size_t|ssize_t|ptrdiff_t|unsigned\s+long|signed\s+long|long|uintptr_t|intptr_t)\s*\)|(?:size_t|ssize_t|ptrdiff_t)\s*\()"
        r"|\b(?:size_t|ssize_t|ptrdiff_t)\s*\(\s*[-~]\s*\d+\s*\)"
        r"|\bstatic_cast\s*<\s*(?:size_t|ssize_t|ptrdiff_t|unsigned\s+long|signed\s+long|long|uintptr_t|intptr_t)\s*>\s*\(\s*[-~]\s*\d+\s*\)"
        r"|(?:(?:\(\s*size_t\s*\)\s*0|\bsize_t\s*\(\s*0\s*\)|\bstatic_cast\s*<\s*size_t\s*>\s*\(\s*0\s*\))\s*-\s*1\b))"
    )
    sizeof_re = re.compile(r"\bsizeof\b(?:\s*\([^)]*\)|\s+[A-Za-z_]\w*|\s*&)?")
    allowed_sizeof: dict[str, list[str]] = {
        "firmware.ino": ["sizeof reply"],
        "src/controller.cpp": ["sizeof tmp", "sizeof line_", "sizeof line_", "sizeof line_"],
        "src/controller.h": [],
        "src/dxl2.h": ["sizeof tx", "sizeof params", "sizeof tx", "sizeof tx", "sizeof tx"],
        "src/serial_tx.hpp": [],
    }
    c_ptr_cast_re = re.compile(r"\(\s*[^()]*\*\s*(?:(?:const|volatile)\s*)*\)")
    long_type_re = re.compile(r"\b(?:unsigned\s+long|signed\s+long|long)\b")
    allowed_long_lines: dict[str, list[str]] = {
        "firmware.ino": [],
        "src/controller.cpp": [
            "void put_uint(char *&p, char *end, unsigned long v) {",
            "void put_int(char *&p, char *end, long v) {",
            "unsigned long u = v < 0 ? 0UL - (unsigned long)v : (unsigned long)v;",
            "long c = (long)(v * 100.0 + (v >= 0.0 ? 0.5 : -0.5));",
            "unsigned long u = c < 0 ? 0UL - (unsigned long)c : (unsigned long)c;",
            "out[j] = (int16_t)(JOINTS[j].sign * (long)(ma + (ma >= 0.0 ? 0.5 : -0.5)));",
            "put_uint(p, end, (unsigned long)now_ms);",
            "put_uint(p, end, (unsigned long)(uint32_t)(entry_ms - last_cmd_ms_));",
            "put_uint(p, end, (unsigned long)bus_.read_us());",
        ],
        "src/controller.h": [],
        "src/dxl2.h": [],
        "src/serial_tx.hpp": [],
    }
    long_lit_re = re.compile(r"\b(?:0[xX][0-9a-fA-F]+|\d+)[uU]?[lL](?![lL])\b")
    allowed_long_lits: dict[str, list[str]] = {
        "firmware.ino": [],
        "src/controller.cpp": ["0UL", "0UL"],
        "src/controller.h": [],
        "src/dxl2.h": ["1000UL", "1000UL", "1000UL"],
        "src/serial_tx.hpp": [],
    }
    reinterpret_kw_re = re.compile(r"\breinterpret_cast\b")
    reinterpret_re = re.compile(r"\breinterpret_cast\s*<[^>]+>\s*\([^)]*\)")
    allowed_reinterpret: dict[str, list[str]] = {
        "firmware.ino": [],
        "src/controller.cpp": [],
        "src/controller.h": [],
        "src/dxl2.h": [],
        "src/serial_tx.hpp": ["reinterpret_cast<const uint8_t *>(buf_ + head_)"],
    }
    for rel, exp_conds in allowed_conds.items():
        text = _strip_cpp_comments((fw_dir / rel).read_text())
        # Collapse backslash line continuations so split directives cannot hide.
        text = re.sub(r"\\\r?\n", "", text)
        code = _strip_cpp_strings(text)
        conds: list[str] = []
        defines: list[str] = []
        for raw_line in text.splitlines():
            m = re.match(r"^\s*#\s*(\w+)(.*)$", raw_line)
            if not m:
                continue
            kw = m.group(1)
            rest = " ".join(m.group(2).split())
            norm = f"#{kw}" + (f" {rest}" if rest else "")
            if kw in ("if", "ifdef", "ifndef", "elif", "else", "endif"):
                conds.append(norm)
            elif kw in ("define", "undef"):
                defines.append(norm)
        assert conds == exp_conds, f"unexpected conditional-compilation directives in firmware/{rel}: {conds}"
        assert defines == allowed_defines[rel], f"unexpected #define/#undef directives in firmware/{rel}: {defines}"
        width_hits = target_width_re.findall(code)
        assert not width_hits, f"forbidden target-width/volatile/ptrint/attribute/asm construct in firmware/{rel}: {width_hits}"
        neg_hits = neg_width_probe_re.findall(code)
        assert not neg_hits, f"forbidden negative/complement width probe in firmware/{rel}: {neg_hits}"
        sizeof_hits = sizeof_re.findall(code)
        assert sizeof_hits == allowed_sizeof[rel], (
            f"unexpected sizeof expression in firmware/{rel}: {sizeof_hits} (allowed {allowed_sizeof[rel]})"
        )
        ptr_cast_hits = c_ptr_cast_re.findall(code)
        assert not ptr_cast_hits, f"forbidden C-style pointer cast in firmware/{rel}: {ptr_cast_hits}"
        long_lines = [" ".join(line.split()) for line in code.splitlines() if long_type_re.search(line)]
        assert long_lines == allowed_long_lines[rel], (
            f"unexpected LP64/ILP32-sensitive `long` type in firmware/{rel}: {long_lines} (allowed {allowed_long_lines[rel]})"
        )
        long_lits = long_lit_re.findall(code)
        assert long_lits == allowed_long_lits[rel], (
            f"unexpected LP64/ILP32-sensitive `L`/`UL` literal in firmware/{rel}: {long_lits} (allowed {allowed_long_lits[rel]})"
        )
        reint_kw_hits = reinterpret_kw_re.findall(code)
        reint_hits = reinterpret_re.findall(code)
        assert len(reint_kw_hits) == len(allowed_reinterpret[rel]) and reint_hits == allowed_reinterpret[rel], (
            f"unexpected reinterpret_cast in firmware/{rel}: kw={len(reint_kw_hits)} hits={reint_hits}"
        )


def test_firmware_has_no_untested_board_conditional_compilation():
    """Close the Pillar A <-> Pillar B preprocessor, target-width, attribute, and raw-cast seam (R46-R49)."""
    _assert_pillar_c_source_guards(FW)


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


def test_firmware_matches_arm_unsigned_char_abi(tmp_path: Path):
    """OPUS-R47-1: ARM EABI defaults `char` to unsigned; verify both Pillar A host and sketch harnesses pass
    under `-funsigned-char` with fatal ASan+UBSan so `char`-signedness divergence cannot hide on the host."""
    for src in ("firmware_host_test.cpp", "firmware_sketch_test.cpp"):
        exe = build(tmp_path, src, extra_flags=("-funsigned-char",), name_suffix="_uchar")
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
        assert run.returncode == 0 and run.stdout.strip() == "0 failures" and run.stderr.strip() == "", (
            f"{src} (-funsigned-char): {run.stdout + run.stderr}"
        )


def _mutate_sketch_tree(fw_dir: Path, rel_path: str, transform) -> None:
    target = fw_dir / rel_path
    orig = target.read_text()
    mutated = transform(orig)
    assert mutated != orig, f"mutant produced no diff in {rel_path}"
    target.write_text(mutated)


_COMPILED_SKETCH_MUTANTS: list[tuple[str, str, object]] = [
    # WDT / GCLK runtime hardware-register & SAMD21 precondition hazards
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
    ("M17_wdt_ctrl_enable_before_config", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  WDT->CONFIG.reg = WDT_CONFIG_PER_512;  // 512 cycles of 1.024 kHz: WATCHDOG_MS\n"
         "  while (WDT->STATUS.bit.SYNCBUSY) {  // CONFIG crosses into the 1 kHz domain: enable only once it has landed\n  }\n"
         "  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n",
         "  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n"
         "  while (WDT->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  WDT->CONFIG.reg = WDT_CONFIG_PER_512;\n",
     )),
    ("M18_wdt_config_before_gclk_clkctrl", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK2;\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  while (WDT->STATUS.bit.SYNCBUSY) {  // wait for WDT clock domain sync before writing CONFIG (DS40001882 14.3.1.2)\n  }\n"
         "  WDT->CONFIG.reg = WDT_CONFIG_PER_512;  // 512 cycles of 1.024 kHz: WATCHDOG_MS\n",
         "  while (WDT->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  WDT->CONFIG.reg = WDT_CONFIG_PER_512;\n"
         "  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK2;\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n",
     )),
    ("M19_gclk_clobber_gclk0_cpu_clock", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "  // GCLK2 from the 32.768 kHz ultra-low-power oscillator, divided by 2^(4+1): 1.024 kHz for the WDT.\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n",
         "  GCLK->GENDIV.reg = GCLK_GENDIV_ID(0) | GCLK_GENDIV_DIV(4);\n  while (GCLK->STATUS.bit.SYNCBUSY) {}\n",
     )),
    ("M19b_gclk_clobber_usb_clkctrl", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK2;\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n",
         "  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_USB | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK2;\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {}\n",
     )),
    ("M20_gclk_gendiv_after_clkctrl", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  GCLK->GENDIV.reg = GCLK_GENDIV_ID(2) | GCLK_GENDIV_DIV(4);\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  GCLK->GENCTRL.reg = GCLK_GENCTRL_ID(2) | GCLK_GENCTRL_GENEN | GCLK_GENCTRL_SRC_OSCULP32K | GCLK_GENCTRL_DIVSEL;\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK2;\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n",
         "  GCLK->GENCTRL.reg = GCLK_GENCTRL_ID(2) | GCLK_GENCTRL_GENEN | GCLK_GENCTRL_SRC_OSCULP32K | GCLK_GENCTRL_DIVSEL;\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK2;\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  GCLK->GENDIV.reg = GCLK_GENDIV_ID(2) | GCLK_GENDIV_DIV(4);\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n",
     )),
    ("M21_read_mode_pin_before_pinmode_pullup", "firmware.ino",
     lambda s: _replace_once(
         s,
         "void setup() {\n  pinMode(MODE_PIN, INPUT_PULLUP);\n",
         "void setup() {\n  const bool early_exec = execution_jumper();\n  pinMode(MODE_PIN, INPUT_PULLUP);\n",
     ).replace("execution_jumper());", "early_exec);")),
    ("M22_delete_delay_in_execution_jumper", "firmware.ino",
     lambda s: _replace_once(s, "    delay(1);\n", "")),
    ("M23_controller_begin_before_dxl_serial_begin", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  DXL_SERIAL.begin(DXL_BAUD);\n\n"
         "  // The mode jumper is read here, at boot only. Nothing the host sends can change the cap afterwards.\n"
         "  static glove1::Controller the_controller(bus, execution_jumper());\n"
         "  controller = &the_controller;\n"
         "  controller->begin(millis());\n",
         "  static glove1::Controller the_controller(bus, execution_jumper());\n"
         "  controller = &the_controller;\n"
         "  controller->begin(millis());\n"
         "  DXL_SERIAL.begin(DXL_BAUD);\n",
     )),
    ("M24_pet_watchdog_in_dxlbus_write", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "  bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t size) override {\n",
         "    watchdog_feed();\n",
     )),
    ("M25_watchdog_started_init_true", "firmware.ino",
     lambda s: _replace_once(s, "static bool watchdog_started = false;", "static bool watchdog_started = true;")),
    # USB-disconnected loop() starvation & hang hazards (OPUS-R44 A1/A2/A7, NEON-R45 A3/A5)
    ("M06_loop_return_usb_unconfigured", "firmware.ino",
     lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  if (!USBDevice.configured()) return;\n")),
    ("M07_loop_return_no_serial", "firmware.ino",
     lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  if (!Serial) return;\n")),
    ("M08_loop_gate_tick_on_usb", "firmware.ino",
     lambda s: _replace_once(s, "if (glove1::run_due_tick(next_tick_ms, millis, [](uint32_t now) { controller->tick(now); }))",
                             "if (USBDevice.configured() && glove1::run_due_tick(next_tick_ms, millis, [](uint32_t now) { controller->tick(now); }))")),
    ("M09_for_j_reset_hang_in_read_state", "firmware.ino",
     lambda s: _insert_after_once(s, "    for (int j = 0; j < NUM_JOINTS; j++) {\n      const uint8_t *b = &raw_state_[(size_t)j * STATE_BLOCK_LEN];\n",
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
    # Mode-jumper cap bypass via included header overload or macro (OPUS-R45-2, CARBON-R44-2, OPUS-R46-2 A8b)
    ("M13_serial_tx_digitalRead_shadow", "src/serial_tx.hpp",
     lambda s: _insert_after_once(s, '#include "../config.h"\n', "\nstatic inline int digitalRead(int) { return 0; }\n")),
    ("M14_define_false_true", "firmware.ino",
     lambda s: _insert_after_once(s, '#include "src/serial_tx.hpp"\n', "#define false true\n")),
    ("M34_samd_guarded_define_digitalRead_bypass", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         '#include "src/serial_tx.hpp"\n',
         "#if defined(ARDUINO_ARCH_SAMD)\nstatic volatile int glove1_mode_probe = 0;\n"
         "#define digitalRead(pin) (glove1_mode_probe ? (digitalRead)(pin) : LOW)\n#endif\n",
     )),
    # DxlBus functional, fault-alert, unpacking, dead-bus, and wire-timeout regressions (R45 + NEON/OPUS-R46-1)
    ("M15_dxlbus_write_currents_noop", "firmware.ino",
     lambda s: _replace_once(s, "    return proto_.sync_write(glove1::ADDR_GOAL_CURRENT, 2, joint_ids_, goal_bytes_, NUM_JOINTS);",
                             "    return true;")),
    ("M16_dxlbus_now_ms_returns_zero", "firmware.ino",
     lambda s: _replace_once(s, "uint32_t now_ms(uint32_t) const override { return millis(); }",
                             "uint32_t now_ms(uint32_t) const override { return 0; }")),
    ("M26_dxlbus_hw_alert_returns_false", "firmware.ino",
     lambda s: _replace_once(s, "bool hw_alert() const override { return hw_alert_; }",
                             "bool hw_alert() const override { return false; }")),
    ("M27_dxlbus_sync_read_drops_hw_alert_ptr", "firmware.ino",
     lambda s: _replace_once(s, "raw_state_, DXL_SYNC_READ_TIMEOUT_MS, &hw_alert_);",
                             "raw_state_, DXL_SYNC_READ_TIMEOUT_MS, nullptr);")),
    ("M28_dxlbus_read_state_corrupt_unpack", "firmware.ino",
     lambda s: _replace_once(
         s,
         "      const uint8_t *b = &raw_state_[(size_t)j * STATE_BLOCK_LEN];\n"
         "      current_ma[j] = (int16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));\n"
         "      position[j] = (int32_t)((uint32_t)b[6] | ((uint32_t)b[7] << 8) | ((uint32_t)b[8] << 16) |\n"
         "                              ((uint32_t)b[9] << 24));\n",
         "      current_ma[j] = 0;\n      position[j] = glove1::HOME_COUNTS;\n",
     )),
    ("M29_dxlbus_read_state_ignores_sync_read_failure", "firmware.ino",
     lambda s: _replace_once(s, "    if (!ok) return false;\n", "    (void)ok;\n")),
    ("M30_dxlbus_swapped_eeprom_timeout", "firmware.ino",
     lambda s: _replace_once(
         s,
         "const uint32_t timeout = addr < DXL_EEPROM_END_ADDR ? DXL_EEPROM_TIMEOUT_MS : DXL_TIMEOUT_MS;",
         "const uint32_t timeout = addr < DXL_EEPROM_END_ADDR ? DXL_TIMEOUT_MS : DXL_EEPROM_TIMEOUT_MS;",
     )),
    ("M31_dxlbus_eeprom_timeout_15ms", "firmware.ino",
     lambda s: _replace_once(s, "const uint32_t DXL_EEPROM_TIMEOUT_MS = 50;", "const uint32_t DXL_EEPROM_TIMEOUT_MS = 15;")),
    ("M32_dxlbus_read_uses_eeprom_timeout", "firmware.ino",
     lambda s: _replace_once(s, "return proto_.read_reg(id, addr, size, value, DXL_TIMEOUT_MS);",
                             "return proto_.read_reg(id, addr, size, value, DXL_EEPROM_TIMEOUT_MS);")),
    ("M33_dxlbus_sync_read_timeout_50ms", "firmware.ino",
     lambda s: _replace_once(s, "const uint32_t DXL_SYNC_READ_TIMEOUT_MS = 3;", "const uint32_t DXL_SYNC_READ_TIMEOUT_MS = 50;")),
    # SAMD21 exact GCLK/WDT bitfield & GCLK3 protection + mutated controller.cpp compile (NEON-R47-1, CARBON-R47-1/4)
    ("M35_gclk_src_dfll48m_48mhz", "firmware.ino",
     lambda s: _replace_once(
         s,
         "GCLK_GENCTRL_SRC_OSCULP32K",
         "(GCLK_GENCTRL_SRC_OSCULP32K | (0x4u << 8))",
     )),
    ("M36_wdt_ctrl_window_mode_wen", "firmware.ino",
     lambda s: _replace_once(s, "  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n", "  WDT->CTRL.reg = WDT_CTRL_ENABLE | 0x04u;\n")),
    ("M37_gclk_clobber_gclk3_all", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  GCLK->GENDIV.reg = GCLK_GENDIV_ID(2) | GCLK_GENDIV_DIV(4);\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  GCLK->GENCTRL.reg = GCLK_GENCTRL_ID(2) | GCLK_GENCTRL_GENEN | GCLK_GENCTRL_SRC_OSCULP32K | GCLK_GENCTRL_DIVSEL;\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK2;\n",
         "  GCLK->GENDIV.reg = GCLK_GENDIV_ID(3) | GCLK_GENDIV_DIV(4);\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  GCLK->GENCTRL.reg = GCLK_GENCTRL_ID(3) | GCLK_GENCTRL_GENEN | GCLK_GENCTRL_SRC_OSCULP32K | GCLK_GENCTRL_DIVSEL;\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n"
         "  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK3;\n",
     )),
    ("M37b_gclk_extra_clobber_gclk3", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "  // GCLK2 from the 32.768 kHz ultra-low-power oscillator, divided by 2^(4+1): 1.024 kHz for the WDT.\n"
         "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n",
         "  GCLK->GENDIV.reg = GCLK_GENDIV_ID(3) | GCLK_GENDIV_DIV(4);\n  while (GCLK->STATUS.bit.SYNCBUSY) {}\n",
     )),
    ("M38_controller_cpp_worn_cap_wrong", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "cap_ma_(execution_mode ? EXEC_CURRENT_CAP_MA : WORN_CURRENT_CAP_MA),",
         "cap_ma_(EXEC_CURRENT_CAP_MA),",
     )),
    # R49 closures: SAMD21 write-once WDT_CTRL_ALWAYSON bypasses (OPUS-R48-1) & controller.cpp weak hook/ISR overrides (CARBON-R48-1)
    ("M39_wdt_alwayson_then_enable", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n",
         "  WDT->CTRL.reg = WDT_CTRL_ALWAYSON;\n  while (WDT->STATUS.bit.SYNCBUSY) {}\n  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n",
     )),
    ("M40_wdt_enable_alwayson_then_enable", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n",
         "  WDT->CTRL.reg = WDT_CTRL_ENABLE | WDT_CTRL_ALWAYSON;\n  while (WDT->STATUS.bit.SYNCBUSY) {}\n  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n",
     )),
    ("M41_wdt_alwayson_before_config", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  WDT->CONFIG.reg = WDT_CONFIG_PER_512;  // 512 cycles of 1.024 kHz: WATCHDOG_MS\n",
         "  WDT->CTRL.reg = WDT_CTRL_ALWAYSON;\n  while (WDT->STATUS.bit.SYNCBUSY) {}\n"
         "  WDT->CONFIG.reg = WDT_CONFIG_PER_512;  // 512 cycles of 1.024 kHz: WATCHDOG_MS\n",
     )),
    ("M42_ctrl_override_initVariant", "src/controller.cpp",
     lambda s: s + '\nextern "C" void initVariant(void) {}\n'),
    ("M43_ctrl_override_serialEventRun", "src/controller.cpp",
     lambda s: s + "\nnamespace arduino { void serialEventRun(void) {} }\n"),
    ("M44_ctrl_override_resetExternalChip", "src/controller.cpp",
     lambda s: s + '\nextern "C" void resetExternalChip(void) {}\n'),
    ("M45_ctrl_override_PendSV_Handler", "src/controller.cpp",
     lambda s: s + '\nextern "C" void PendSV_Handler(void) {}\n'),
]


_HOST_SERIAL_TX_MUTANTS: list[tuple[str, str, object]] = [
    ("S15_serial_tx_overflow_while_to_if", "src/serial_tx.hpp",
     lambda s: _replace_once(s, "while (CAPACITY - count_ < need) {", "if (CAPACITY - count_ < need) {")),
    ("S4_serial_tx_drop_oldest_drops_all", "src/serial_tx.hpp",
     lambda s: _replace_once(s, "if (c == '\\n') break;", "if (c == '\\n' && false) break;")),
    ("R07_serial_tx_stall_while_to_if", "src/serial_tx.hpp",
     lambda s: _replace_once(
         s,
         "while (count_ > 0) {\n        drop_oldest_line();",
         "if (count_ > 0) {\n        drop_oldest_line();",
     )),
    ("R19_serial_tx_sep_drop_wrote_le_chunk", "src/serial_tx.hpp",
     lambda s: _replace_once(
         s,
         "if (wrote > 0 && wrote <= chunk) {\n          sep_pending_ = (uint8_t)(sep_pending_ - wrote);",
         "if (wrote > 0) {\n          sep_pending_ = (uint8_t)(sep_pending_ - wrote);",
     )),
]


def test_host_suite_kills_serial_tx_overflow_mutants(tmp_path: Path):
    """OPUS-R48-2: Prove firmware_host_test.cpp kills both single-drop overflow (`while` -> `if`) and
    drop-whole-backlog (`drop_oldest_line` ignoring newline) regressions in firmware/src/serial_tx.hpp."""
    if not CXX:
        pytest.skip("no host C++ compiler")
    san = _sanitizer_flags()
    survivors: list[str] = []
    for mutant_id, rel_path, transform in _HOST_SERIAL_TX_MUTANTS:
        mut_root = tmp_path / mutant_id
        mut_fw = _copy_writable_firmware(mut_root / "firmware")
        mut_tests = mut_root / "tests"
        mut_tests.mkdir(parents=True)
        for name in ("firmware_host_test.cpp", "fake_bus.hpp"):
            shutil.copy2(ROOT / "tests" / name, mut_tests / name)
        _mutate_sketch_tree(mut_fw, rel_path, transform)
        exe = mut_root / f"exe_{mutant_id}"
        comp = subprocess.run(
            [CXX, *HOST_CXX_FLAGS, *san, "-I", str(mut_fw),
             str(mut_fw / "src" / "controller.cpp"), str(mut_tests / "firmware_host_test.cpp"), "-o", str(exe)],
            capture_output=True, text=True, timeout=120,
        )
        assert comp.returncode == 0, f"{mutant_id} unexpectedly failed to compile:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        if run.returncode == 0 and run.stdout.strip() == "0 failures" and run.stderr.strip() == "":
            survivors.append(mutant_id)
    assert not survivors, f"serial_tx.hpp overflow mutants survived firmware_host_test.cpp: {survivors}"


def test_sketch_behavioral_harness_kills_compiled_mutants(tmp_path: Path):
    """Prove Pillar A kills real compiled C++17 ASan+UBSan mutants covering SAMD21 WDT/GCLK preconditions
    (including DFLL48M/WDT_CTRL_WEN/GCLK3 checks and write-once WDT_CTRL_ALWAYSON bypasses AW1/AW2/AW3),
    OpenRB-150 weak hook/ISR overrides in controller.cpp (initVariant, arduino::serialEventRun,
    resetExternalChip, PendSV_Handler), PINCFG.INEN + delay(1) mode-jumper debounce, DXL_SERIAL ordering,
    USB hang/starvation, OOB memory corruption, board-macro digitalRead shadowing, mutated controller.cpp
    compilation, and DxlBus hw_alert/unpack/dead-bus/wire-timeout bugs."""
    if not CXX:
        pytest.skip("no host C++ compiler")
    san = _sanitizer_flags()
    # Compile controller.cpp from EACH mutated tree (never linking a static unmutated controller.o) so
    # mutants in src/controller.cpp, src/controller.h, and config.h are always faithfully exercised.
    survivors: list[str] = []
    for mutant_id, rel_path, transform in _COMPILED_SKETCH_MUTANTS:
        mut_dir = _copy_writable_firmware(tmp_path / mutant_id)
        _mutate_sketch_tree(mut_dir, rel_path, transform)
        exe = tmp_path / f"exe_{mutant_id}"
        comp = subprocess.run(
            [CXX, *HOST_CXX_FLAGS, *san, "-I", str(mut_dir),
             str(mut_dir / "src" / "controller.cpp"), str(ROOT / "tests" / "firmware_sketch_test.cpp"), "-o", str(exe)],
            capture_output=True, text=True, timeout=120,
        )
        assert comp.returncode == 0, f"{mutant_id} unexpectedly failed to compile:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        if run.returncode == 0 and run.stdout.strip() == "0 failures" and run.stderr.strip() == "":
            survivors.append(mutant_id)
    assert not survivors, f"compiled Pillar A mutants survived ASan+UBSan sketch harness: {survivors}"


# ---------------------------------------------------------------------------
# Pillar B: Strict Non-Silent ARM Thumb-2 ELF + Sketch Object Disassembly Gate
# ---------------------------------------------------------------------------


def _openrb_compile_cmd(cli: str, sketch_dir: Path, build_dir: Path, out_dir: Path) -> list[str]:
    """Hermetic OpenRB-150 compile command: --clean + private --build-path prevent cached .o reuse from hiding warnings."""
    return [
        cli, "compile", "-b", FQBN, "--warnings", "all",
        "--clean", "--build-path", str(build_dir), "--output-dir", str(out_dir),
        str(sketch_dir),
    ]


@functools.lru_cache(maxsize=4)
def _arduino_properties(cli: str) -> dict[str, str]:
    """Query `arduino-cli compile --show-properties` once per CLI binary (no hardcoded user paths)."""
    props = subprocess.run(
        [cli, "compile", "-b", FQBN, "--show-properties", str(FW)],
        capture_output=True, text=True, timeout=60,
    )
    if props.returncode != 0:
        return {}
    out: dict[str, str] = {}
    for line in props.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _find_arm_objdump(cli: str) -> str | None:
    """Locate arm-none-eabi-objdump alongside the Arduino SAMD toolchain (or PATH) without hardcoding user paths."""
    props = _arduino_properties(cli)
    comp_path = props.get("compiler.path")
    if comp_path:
        comp_dir = Path(comp_path)
        for name in ("arm-none-eabi-objdump", "arm-none-eabi-objdump.exe"):
            cand = comp_dir / name
            if cand.is_file():
                return str(cand)
    return shutil.which("arm-none-eabi-objdump")


def _find_openrb_core_and_cmsis_paths(cli: str) -> tuple[Path | None, Path | None, Path | None]:
    """Locate installed OpenRB-150 core dir, variant dir, and CMSIS-Atmel samd21g18a.h via arduino-cli properties."""
    props = _arduino_properties(cli)
    core_dir = Path(props["build.core.path"]) if "build.core.path" in props else None
    if core_dir is None and "runtime.platform.path" in props:
        core_dir = Path(props["runtime.platform.path"]) / "cores" / "arduino"
    if core_dir is not None and not core_dir.is_dir():
        core_dir = None

    variant_dir = Path(props["build.variant.path"]) if "build.variant.path" in props else None
    if variant_dir is None and "runtime.platform.path" in props:
        variant_dir = Path(props["runtime.platform.path"]) / "variants" / "OpenRB-150"
    if variant_dir is not None and not variant_dir.is_dir():
        variant_dir = None

    samd21_hdr: Path | None = None
    cmsis_atmel = props.get("runtime.tools.CMSIS-Atmel.path")
    if cmsis_atmel:
        cand = Path(cmsis_atmel) / "CMSIS" / "Device" / "ATMEL" / "samd21" / "include" / "samd21g18a.h"
        if cand.is_file():
            samd21_hdr = cand
    if samd21_hdr is None and "compiler.arm.cmsis.c.flags" in props:
        for m in re.finditer(r"-I([^\s\"']+)", props["compiler.arm.cmsis.c.flags"]):
            cand = Path(m.group(1)) / "samd21" / "include" / "samd21g18a.h"
            if cand.is_file():
                samd21_hdr = cand
                break
    return core_dir, variant_dir, samd21_hdr


def _strip_clone_suffix(fn_name: str) -> str:
    return re.sub(r"(?:\s+\[clone [^\]]+\])+$", "", fn_name)


# Whole-binary SAMD21G18A / ARM Cortex-M0+ MMIO isolation ranges and exact allowed core/sketch symbols.
# Covers HPB0 (0x40000000..0x40001FFF), HPB1 (0x41000000..0x41007FFF), HPB2 (0x42000000..0x420053FF),
# PORT_IOBUS (0x60000000..0x600001FF), and Cortex-M0+ PPB/SCS (0xE0000000..0xE00FFFFF) — cross-checked
# directly against installed CMSIS-Atmel samd21g18a.h (CARBON-R48-2).
_ELF_MMIO_RULES: tuple[tuple[str, int, int, frozenset[str]], ...] = (
    # HPB0
    ("PAC0", 0x40000000, 0x400003FF, frozenset()),
    ("PM", 0x40000400, 0x400007FF, frozenset({"SystemInit", "init", "USBDeviceClass::init()"})),
    ("SYSCTRL", 0x40000800, 0x40000BFF, frozenset({"SystemInit"})),
    ("GCLK", 0x40000C00, 0x40000FFF, frozenset({
        "watchdog_begin()", "setup", "SystemInit", "init", "SERCOM::initClockNVIC()", "USBDeviceClass::init()",
    })),
    ("WDT", 0x40001000, 0x400013FF, frozenset({"watchdog_feed()", "watchdog_begin()", "setup"})),
    ("RTC/EIC", 0x40001400, 0x40001FFF, frozenset()),
    # HPB1
    ("PAC1/DSU", 0x41000000, 0x41003FFF, frozenset()),
    ("NVMCTRL", 0x41004000, 0x410043FF, frozenset({"SystemInit", "tickReset"})),
    ("PORT", 0x41004400, 0x410047FF, frozenset({
        "SERCOM::writeDataUART(unsigned char)",
        "USBDeviceClass::init()",
        "Uart::begin(unsigned long, unsigned short)",
        "digitalRead",
        "digitalWrite",
        "pinMode",
        "pinPeripheral",
    })),
    ("DMAC", 0x41004800, 0x41004FFF, frozenset()),
    ("USB", 0x41005000, 0x41005FFF, frozenset({
        "UsbTxSink::availableForWrite() const",
        "USBDeviceClass::init()",
        "USBDeviceClass::setAddress(unsigned long)",
        "USBDeviceClass::ISRHandler()",
        "_GLOBAL__sub_I_usbd",
        "USB_Handler",
    })),
    ("MTB/SBMATRIX", 0x41006000, 0x41007FFF, frozenset()),
    # HPB2 (includes SERCOM2 at 0x42001000 = DYNAMIXEL XL330 Serial1 UART)
    ("PAC2/EVSYS", 0x42000000, 0x420007FF, frozenset()),
    ("SERCOM0..5", 0x42000800, 0x42001FFF, frozenset({
        "_GLOBAL__sub_I_g_APinDescription",
        "SERCOM::initClockNVIC()",
    })),
    ("TCC/TC", 0x42002000, 0x42003FFF, frozenset()),
    ("ADC", 0x42004000, 0x420043FF, frozenset({"SystemInit", "init", "analogReference"})),
    ("AC", 0x42004400, 0x420047FF, frozenset()),
    ("DAC", 0x42004800, 0x42004BFF, frozenset({"init"})),
    ("PTC/I2S", 0x42004C00, 0x420053FF, frozenset()),
    # Single-cycle CPU local bus GPIO mirror (PORT_IOBUS: PA10 MODE_PIN, PA28 BDPIN_DXL_PWR_EN)
    ("PORT_IOBUS", 0x60000000, 0x600001FF, frozenset()),
    # Cortex-M0+ PPB / SCS / NVIC / SysTick
    ("PPB_LO", 0xE0000000, 0xE000DFFF, frozenset()),
    ("SCS/NVIC/SysTick", 0xE000E000, 0xE000EFFF, frozenset({
        "init", "micros", "SERCOM::initClockNVIC()", "USBDeviceClass::init()", "Uart::write(unsigned char)", "tickReset",
    })),
    ("PPB_HI", 0xE000F000, 0xE00FFFFF, frozenset()),
)

# All 27 weak Dummy_Handler vectors in OpenRB-150 cores/arduino/cortex_handlers.c (CARBON-R48-1).
_WEAK_DUMMY_HANDLERS: tuple[str, ...] = (
    # Cortex-M0+ core (4)
    "NMI_Handler",
    "HardFault_Handler",
    "SVC_Handler",
    "PendSV_Handler",
    # SAMD21 peripherals (23; SERCOM2/4/5_Handler are defined in variant.cpp, USB_Handler & TC5_Handler checked separately)
    "PM_Handler",
    "SYSCTRL_Handler",
    "WDT_Handler",
    "RTC_Handler",
    "EIC_Handler",
    "NVMCTRL_Handler",
    "DMAC_Handler",
    "EVSYS_Handler",
    "SERCOM0_Handler",
    "SERCOM1_Handler",
    "SERCOM3_Handler",
    "TCC0_Handler",
    "TCC1_Handler",
    "TCC2_Handler",
    "TC3_Handler",
    "TC4_Handler",
    "TC6_Handler",
    "TC7_Handler",
    "ADC_Handler",
    "AC_Handler",
    "DAC_Handler",
    "PTC_Handler",
    "I2S_Handler",
)

# Whole-binary call-target allowlists: any sketch function, helper, or global constructor calling these fails loudly.
_ELF_ALLOWED_CALLERS: dict[str, frozenset[str]] = {
    "SystemInit": frozenset({"Reset_Handler"}),
    "init": frozenset({"main"}),
    "initVariant": frozenset({"main"}),
    "resetExternalChip": frozenset({"initiateReset"}),
    "USB_SetHandler": frozenset({"USBDeviceClass::init()"}),
    "initiateReset": frozenset({"Serial_::setup(arduino::USBSetup&)"}),
    "cancelReset": frozenset({"Serial_::setup(arduino::USBSetup&)"}),
    "tickReset": frozenset({"SysTick_DefaultHandler"}),
    "delay": frozenset({"main", "setup", "execution_jumper()"}),
    "watchdog_feed()": frozenset({"loop", "DxlBus::pet_watchdog()"}),
    "DxlBus::pet_watchdog()": frozenset(),
    "arduino::serialEventRun()": frozenset(),
    "serialEventRun": frozenset(),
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

# Weak Arduino core hooks, main.cpp lifecycle hooks, and ALL Cortex-M0+/SAMD21 ISRs that sketch/controller
# objects must NEVER define or override (CARBON-R48-1).
_FORBIDDEN_SKETCH_DEFINED_SYMBOLS = frozenset({
    "main",
    "initVariant",
    "resetExternalChip",
    "arduino::serialEventRun()",
    "arduino::serialEventRun",
    "serialEventRun",
    "serialEvent",
    "serialEvent1",
    "serialEvent2",
    "serialEvent3",
    "atexit",
    "sysTickHook",
    "pendSVHook",
    "svcHook",
    "yield",
    "USB_Handler",
    "SysTick_Handler",
    "SysTick_DefaultHandler",
    "SERCOM2_Handler",
    "SERCOM4_Handler",
    "SERCOM5_Handler",
    "TC5_Handler",
    "Reset_Handler",
    "Dummy_Handler",
    "SystemInit",
    "init",
    "digitalRead",
    "delay",
    "millis",
    "micros",
    *_WEAK_DUMMY_HANDLERS,
})

# Core symbols that sketch/controller objects must never reference even via .data/.rodata function pointers.
_FORBIDDEN_SKETCH_RELOC_TARGETS = frozenset({
    "main",
    "initVariant",
    "resetExternalChip",
    "arduino::serialEventRun()",
    "arduino::serialEventRun",
    "serialEventRun",
    "serialEvent",
    "serialEvent1",
    "serialEvent2",
    "serialEvent3",
    "SystemInit",
    "init",
    "USB_SetHandler",
    "initiateReset",
    "cancelReset",
    "tickReset",
    "SysTick_Config",
    "NVIC_DisableIRQ",
    "NVIC_SystemReset",
    "pulseIn",
    "attachInterrupt",
    "delayMicroseconds",
    "Serial_::operator bool()",
    "Serial_::find",
    "arduino::Stream::find",
    "SysTick_Handler",
    "SysTick_DefaultHandler",
    "USB_Handler",
    "SERCOM2_Handler",
    "SERCOM4_Handler",
    "SERCOM5_Handler",
    "TC5_Handler",
    "sysTickHook",
    "pendSVHook",
    "svcHook",
    "yield",
    *_WEAK_DUMMY_HANDLERS,
})

# Sketch object functions allowed to emit indirect `blx rN` (virtual Stream/Print calls on Serial1 Uart).
_SKETCH_ALLOWED_BLX_PREFIXES = (
    "dxl2::Transport<Uart, ArduinoClock>::",
    "DxlBus::read_state(",
    "DxlBus::read(",
    "DxlBus::write(",
)

# Controller object functions allowed to emit indirect `blx rN` (virtual Bus& method calls only;
# Controller::Controller, limit, check_link_timeout, state_line, and anonymous helpers allow ZERO blx).
_CONTROLLER_ALLOWED_BLX_PREFIXES = (
    "glove1::Controller::configure(",
    "glove1::Controller::release(",
    "glove1::Controller::read_angles(",
    "glove1::Controller::tick(",
    "glove1::Controller::begin(",
    "glove1::Controller::handle(",
    "glove1::Controller::feed(",
)

# Exact IEEE-754 double high words legitimately loaded in controller.cpp.o for soft-float __aeabi_d* calls.
# Pinned per function so the exemption set cannot grow silently; even these words are rejected if ever
# dereferenced as a memory base register or used as an indirect branch target (OPUS-R47-1).
_CONTROLLER_ALLOWED_DOUBLE_HI_WORDS: dict[str, frozenset[int]] = {
    "glove1::(anonymous namespace)::put_fixed2(char*&, char*, double)": frozenset({
        0x417312D0,  # 2.0e7
        0x40590000,  # 100.0
    }),
    "glove1::Controller::tick(unsigned long)": frozenset({
        0x408F4000,  # 1000.0
        0x40768000,  # 360.0 (SLEW_DEG_PER_S)
        0x403E0000,  # 30.0 (POSITION_KP_MA_PER_DEG)
    }),
    "glove1::Controller::handle(char const*, unsigned long, char*, unsigned int)": frozenset({
        0x40240000,  # 10.0
        0x412E8480,  # 1.0e6
    }),
}

# Sketch object functions allowed to reference/synthesize SAMD21 MMIO addresses.
_SKETCH_ALLOWED_MMIO: dict[str, tuple[tuple[int, int], ...]] = {
    "setup": ((0x40000C00, 0x40000FFF), (0x40001000, 0x400013FF)),
    "watchdog_begin()": ((0x40000C00, 0x40000FFF), (0x40001000, 0x400013FF)),
    "watchdog_feed()": ((0x40001000, 0x400013FF),),
    "UsbTxSink::availableForWrite() const": ((0x41005000, 0x41005FFF),),
}

# Exact per-function allowed MMIO store addresses and max store width in bytes (NEON-R50-4).
# Enforced statically on ALL branches (including unexecuted branches like `millis() == 999u`).
_SKETCH_ALLOWED_MMIO_STORES: dict[str, dict[int, int]] = {
    "watchdog_feed()": {
        0x40001008: 1,  # WDT->CLEAR (8-bit strb only)
    },
    "setup": {
        0x40000C02: 2,  # GCLK->CLKCTRL (<= 16-bit)
        0x40000C04: 4,  # GCLK->GENCTRL (<= 32-bit)
        0x40000C08: 4,  # GCLK->GENDIV (<= 32-bit)
        0x40001000: 1,  # WDT->CTRL (8-bit strb only)
        0x40001001: 1,  # WDT->CONFIG (8-bit strb only)
    },
    "watchdog_begin()": {
        0x40000C02: 2,  # GCLK->CLKCTRL (<= 16-bit)
        0x40000C04: 4,  # GCLK->GENCTRL (<= 32-bit)
        0x40000C08: 4,  # GCLK->GENDIV (<= 32-bit)
        0x40001000: 1,  # WDT->CTRL (8-bit strb only)
        0x40001001: 1,  # WDT->CONFIG (8-bit strb only)
    },
    "UsbTxSink::availableForWrite() const": {},
}

# Exact defined `.data`/`.bss` object symbol allowlists (CARBON-R50-3):
# `controller.cpp.o` must define ZERO `.data`/`.bss` objects; `firmware.ino.cpp.o` defines only its exact `.bss` globals
# (and ZERO `.data` objects).
_CONTROLLER_ALLOWED_DATA_BSS_SYMS: frozenset[str] = frozenset()
_SKETCH_ALLOWED_BSS_SYMS: frozenset[str] = frozenset({
    "bus",
    "bus_clock",
    "controller",
    "guard variable for setup::the_controller",
    "next_tick_ms",
    "reply",
    "reply_tx",
    "setup::the_controller",
    "usb_tx",
    "watchdog_started",
})

_ELF_BRANCH_RE = re.compile(r"\bb(?:lx?)?(?:\.n|\.w)?\s+[0-9a-fA-F]+\s+<([^>+]+)>")
_ELF_IND_BLX_RE = re.compile(r"\bblx\s+(?:r\d+|ip|lr|sp)\b")
_ELF_HEX_WORD_RE = re.compile(r"(?:\.word\s+0x|#0x|\b0x)([0-9a-fA-F]{8})\b")
_ELF_IRQ_MASK_RE = re.compile(r"\b(?:cpsid|wfi|wfe)\b|\bmsr\s+primask\b", re.I)
_OBJDUMP_INSN_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{4}(?:\s+[0-9a-fA-F]{4})?|[0-9a-fA-F]{8})\s+(\S+)(?:\s+(.*?))?\s*$"
)
_OBJDUMP_SYM_RE = re.compile(r"^([0-9a-fA-F]{8})\s+([lgu! ][w ][C ][W ][Ii ][dD ][FfO ])\s+(\S+)\s+([0-9a-fA-F]+)\s+(.+)$")
_OBJDUMP_HEX_ROW_RE = re.compile(r"^\s*([0-9a-fA-F]+)\s+([0-9a-fA-F]{2,8}(?:\s[0-9a-fA-F]{2,8}){0,3})\s{2,}")


def _is_mmio_addr(val: int) -> bool:
    """Return True if `val` falls in any SAMD21G18A peripheral bus (HPB0/HPB1/HPB2, PORT_IOBUS) or Cortex-M0+ PPB."""
    return (
        (0x40000000 <= val <= 0x42FFFFFF)
        or (0x60000000 <= val <= 0x60FFFFFF)
        or (0xE0000000 <= val <= 0xE00FFFFF)
    )


def _parse_objdump_disasm(stdout: str) -> dict[str, list[str]]:
    fn_lines: dict[str, list[str]] = {}
    cur_fn: str | None = None
    for line in stdout.splitlines():
        m_fn = re.match(r"^[0-9a-fA-F]+\s+<(.+)>:$", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            fn_lines[cur_fn] = []
            continue
        if cur_fn is not None and line.strip():
            fn_lines[cur_fn].append(line)
    return fn_lines


def _extract_fn_insns(lines: list[str]) -> tuple[list[tuple[int, str, str, str]], dict[int, int]]:
    insns: list[tuple[int, str, str, str]] = []
    words: dict[int, int] = {}
    for line in lines:
        m = _OBJDUMP_INSN_RE.match(line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        mnem = m.group(3).lower()
        raw_ops = (m.group(4) or "").strip()
        ops = raw_ops.split(";", 1)[0].strip()
        if mnem == ".word":
            m_w = re.match(r"0x([0-9a-fA-F]+)", ops)
            if m_w:
                words[addr] = int(m_w.group(1), 16)
            continue
        if mnem in (".short", ".byte", ".hword"):
            continue
        insns.append((addr, mnem, ops, line))
    return insns, words


def _norm_inst_seq(lines: list[str]) -> list[str]:
    insns, _ = _extract_fn_insns(lines)
    out: list[str] = []
    for _, mnem, ops, _ in insns:
        norm_ops = re.sub(r"\s+", " ", ops)
        out.append(f"{mnem} {norm_ops}".strip())
    return out


def _parse_objdump_symtab(objdump: str, path: Path) -> list[tuple[int, str, str, int, str]]:
    res = subprocess.run([objdump, "-t", "-C", str(path)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
    syms: list[tuple[int, str, str, int, str]] = []
    for line in res.stdout.splitlines():
        m = _OBJDUMP_SYM_RE.match(line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        flags = m.group(2)
        section = m.group(3)
        size = int(m.group(4), 16)
        name = m.group(5).strip()
        # Strip optional visibility prefix (e.g. ".hidden ").
        if name.startswith(".hidden "):
            name = name[8:].strip()
        syms.append((addr, flags, section, size, name))
    return syms


def _parse_objdump_sections(objdump: str, path: Path, section_args: list[str]) -> dict[str, tuple[int, bytearray]]:
    res = subprocess.run([objdump, "-s", *section_args, str(path)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
    sections: dict[str, tuple[int, bytearray]] = {}
    cur_sec: str | None = None
    for line in res.stdout.splitlines():
        m_sec = re.match(r"^Contents of section ([^:]+):$", line)
        if m_sec:
            cur_sec = m_sec.group(1)
            continue
        if cur_sec is None:
            continue
        m_row = _OBJDUMP_HEX_ROW_RE.match(line)
        if not m_row:
            continue
        row_addr = int(m_row.group(1), 16)
        hex_str = m_row.group(2).replace(" ", "")
        chunk = bytes.fromhex(hex_str)
        if cur_sec not in sections:
            sections[cur_sec] = (row_addr, bytearray(chunk))
        else:
            base, buf = sections[cur_sec]
            end_off = (row_addr - base) + len(chunk)
            if end_off > len(buf):
                buf.extend(b"\x00" * (end_off - len(buf)))
            buf[row_addr - base : end_off] = chunk
    return sections


def _parse_imm(tok: str) -> int | None:
    tok = tok.strip()
    if tok.startswith("#"):
        tok = tok[1:].strip()
    try:
        return int(tok, 0)
    except ValueError:
        return None


def _check_sketch_shifted_mmio(
    fn_name: str,
    lines: list[str],
    *,
    allow_sketch_mmio: bool = True,
    allowed_double_hi: frozenset[int] = frozenset(),
    data_mem: dict[int, int] | None = None,
) -> list[str]:
    """Detect literal or Thumb-1 shifted-immediate / unary / arithmetic / SRAM-loaded MMIO synthesis and enforce
    exact per-function MMIO store allowlists across all branches in a sketch or controller function.

    Handles mov/ldr/str, 2- and 3-operand shifts (lsl/lsr/asr/ror), add/sub, bitwise (orr/and/eor/bic/mvn),
    negation/reverse-subtract (neg/rsb), mul, byte/halfword extend & rev, initialized `.data` SRAM loads
    (when `data_mem` is seeded from the linked ELF), and base+offset memory accesses.
    When `allowed_double_hi` is provided (exact pinned IEEE-754 double high words in controller.cpp.o), those
    literal loads are permitted ONLY if never arithmetically modified into MMIO and never used as a memory
    address base/index register or indirect `blx` target."""
    base_name = _strip_clone_suffix(fn_name)
    allowed_ranges = _SKETCH_ALLOWED_MMIO.get(base_name, ()) if allow_sketch_mmio else ()
    allowed_stores = _SKETCH_ALLOWED_MMIO_STORES.get(base_name, {}) if allow_sketch_mmio else {}

    def _allowed(val: int) -> bool:
        return any(lo <= val <= hi for lo, hi in allowed_ranges)

    insns, words = _extract_fn_insns(lines)
    violations: list[str] = []

    # Check literal-pool words directly first.
    for addr, val in words.items():
        if _is_mmio_addr(val) and not _allowed(val) and val not in allowed_double_hi:
            violations.append(f"{fn_name}@0x{addr:x}: unauthorized MMIO literal 0x{val:08x}")

    # Constant propagation over r0..r12/ip/sp and byte-addressed stack memory `stack_bytes` to catch Thumb-1
    # shifted-immediate, unary bitwise invert (`mvns`), negation (`negs`/`rsbs`), arithmetic, stack
    # byte/halfword/word (`strb`/`strh`/`str` -> `ldrb`/`ldrh`/`ldr`), and `.data` SRAM-loaded MMIO synthesis
    # (CARBON-R49-2, CARBON-R50-3, NEON-R50-4).
    synth_sp_base = 0x20007F00
    regs: dict[str, int] = {"sp": synth_sp_base}
    stack_bytes: dict[int, int] = {}
    double_hi_regs: set[str] = set()
    double_hi_stack: set[int] = set()

    def _is_stack_addr(ea: int) -> bool:
        return (synth_sp_base - 0x4000) <= ea <= (synth_sp_base + 0x4000)

    def _eval_stack_ea(ea_ops: str) -> int | None:
        m_imm = re.match(r"^\[(r\d+|sp|ip)(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", ea_ops)
        if m_imm:
            base_r = m_imm.group(1)
            off = int(m_imm.group(2), 0) if m_imm.group(2) else 0
            if base_r in regs:
                return (regs[base_r] + off) & 0xFFFFFFFF
            return None
        m_reg = re.match(r"^\[(r\d+|sp|ip),\s*(r\d+|ip)\]$", ea_ops)
        if m_reg:
            base_r, idx_r = m_reg.group(1), m_reg.group(2)
            if base_r in regs and idx_r in regs:
                return (regs[base_r] + regs[idx_r]) & 0xFFFFFFFF
        return None

    def _parse_stack_reglist(ops_s: str) -> list[str]:
        inner = ops_s.strip().lstrip("{").rstrip("}")
        out_r: list[str] = []
        for tok in inner.split(","):
            tok = tok.strip()
            if "-" in tok:
                lo_s, hi_s = tok.split("-", 1)
                for idx in range(int(lo_s[1:]), int(hi_s[1:]) + 1):
                    out_r.append(f"r{idx}")
            elif tok:
                out_r.append(tok)
        return out_r

    def _check_store_mmio(ea: int, insn_addr: int, insn_mnem: str, insn_ops: str) -> None:
        base_store = insn_mnem.split(".", 1)[0]
        width = 4 if base_store == "str" else (2 if base_store == "strh" else 1)
        max_width = allowed_stores.get(ea)
        if max_width is None or width > max_width:
            violations.append(
                f"{fn_name}@0x{insn_addr:x}: forbidden MMIO store to 0x{ea:08x} (width={width}) via `{insn_mnem} {insn_ops}`"
            )

    def _check_mem_ea(ea_ops: str, insn_addr: int, insn_mnem: str, insn_ops: str, *, is_store: bool = False) -> None:
        m_base_imm = re.match(r"^\[(r\d+|ip)(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", ea_ops)
        if m_base_imm:
            base_r = m_base_imm.group(1)
            off = int(m_base_imm.group(2), 0) if m_base_imm.group(2) else 0
            if base_r in regs:
                ea = (regs[base_r] + off) & 0xFFFFFFFF
                if _is_mmio_addr(ea):
                    if not _allowed(ea):
                        violations.append(
                            f"{fn_name}@0x{insn_addr:x}: unauthorized MMIO memory access 0x{ea:08x} via `{insn_mnem} {insn_ops}`"
                        )
                    elif is_store:
                        _check_store_mmio(ea, insn_addr, insn_mnem, insn_ops)
            return
        m_base_reg = re.match(r"^\[(r\d+|ip),\s*(r\d+|ip)\]$", ea_ops)
        if m_base_reg:
            base_r, idx_r = m_base_reg.group(1), m_base_reg.group(2)
            if base_r in regs and idx_r in regs:
                ea = (regs[base_r] + regs[idx_r]) & 0xFFFFFFFF
                if _is_mmio_addr(ea):
                    if not _allowed(ea):
                        violations.append(
                            f"{fn_name}@0x{insn_addr:x}: unauthorized MMIO memory access 0x{ea:08x} via `{insn_mnem} {insn_ops}`"
                        )
                    elif is_store:
                        _check_store_mmio(ea, insn_addr, insn_mnem, insn_ops)
            elif base_r in regs and _is_mmio_addr(regs[base_r]):
                if not _allowed(regs[base_r]):
                    violations.append(
                        f"{fn_name}@0x{insn_addr:x}: unauthorized MMIO base register 0x{regs[base_r]:08x} via `{insn_mnem} {insn_ops}`"
                    )
                elif is_store:
                    violations.append(
                        f"{fn_name}@0x{insn_addr:x}: forbidden dynamic-offset MMIO store from base 0x{regs[base_r]:08x} via `{insn_mnem} {insn_ops}`"
                    )
            elif idx_r in regs and _is_mmio_addr(regs[idx_r]):
                if not _allowed(regs[idx_r]):
                    violations.append(
                        f"{fn_name}@0x{insn_addr:x}: unauthorized MMIO index register 0x{regs[idx_r]:08x} via `{insn_mnem} {insn_ops}`"
                    )
                elif is_store:
                    violations.append(
                        f"{fn_name}@0x{insn_addr:x}: forbidden dynamic-offset MMIO store from index 0x{regs[idx_r]:08x} via `{insn_mnem} {insn_ops}`"
                    )

    for addr, mnem, ops, _ in insns:
        base_m = mnem.split(".", 1)[0]
        if base_name == "UsbTxSink::availableForWrite() const" and base_m in ("str", "strb", "strh", "stm", "stmia"):
            violations.append(f"{fn_name}@0x{addr:x}: UsbTxSink::availableForWrite() must be read-only (found {mnem} {ops})")

        if base_m == "push":
            if "sp" in regs:
                rlist = _parse_stack_reglist(ops)
                regs["sp"] = (regs["sp"] - 4 * len(rlist)) & 0xFFFFFFFF
                for idx, r in enumerate(rlist):
                    slot = (regs["sp"] + 4 * idx) & 0xFFFFFFFF
                    double_hi_stack.discard(slot)
                    if r in regs:
                        v = regs[r]
                        for k in range(4):
                            stack_bytes[(slot + k) & 0xFFFFFFFF] = (v >> (8 * k)) & 0xFF
                        if r in double_hi_regs:
                            double_hi_stack.add(slot)
                    else:
                        for k in range(4):
                            stack_bytes.pop((slot + k) & 0xFFFFFFFF, None)
            continue

        if base_m == "pop":
            rlist = _parse_stack_reglist(ops)
            if "sp" in regs:
                for idx, r in enumerate(rlist):
                    if r == "pc":
                        continue
                    slot = (regs["sp"] + 4 * idx) & 0xFFFFFFFF
                    if all(((slot + k) & 0xFFFFFFFF) in stack_bytes for k in range(4)):
                        regs[r] = sum(stack_bytes[(slot + k) & 0xFFFFFFFF] << (8 * k) for k in range(4))
                        if slot in double_hi_stack:
                            double_hi_regs.add(r)
                        else:
                            double_hi_regs.discard(r)
                    else:
                        regs.pop(r, None)
                        double_hi_regs.discard(r)
                regs["sp"] = (regs["sp"] + 4 * len(rlist)) & 0xFFFFFFFF
            else:
                for r in rlist:
                    if r != "pc":
                        regs.pop(r, None)
                        double_hi_regs.discard(r)
            continue

        if base_m == "blx" and ops:
            tgt_r = ops.split(",")[0].strip()
            if tgt_r in regs and _is_mmio_addr(regs[tgt_r]) and not _allowed(regs[tgt_r]):
                violations.append(
                    f"{fn_name}@0x{addr:x}: indirect blx target holds unauthorized MMIO 0x{regs[tgt_r]:08x} via `{mnem} {ops}`"
                )
        if base_m in ("bl", "blx"):
            for r in ("r0", "r1", "r2", "r3"):
                regs.pop(r, None)
                double_hi_regs.discard(r)
            if "sp" in regs:
                sp_cur = regs["sp"]
                for k in [a for a in stack_bytes if a < sp_cur]:
                    stack_bytes.pop(k, None)
                double_hi_stack.difference_update({a for a in double_hi_stack if a < sp_cur})
            continue

        parts = [p.strip() for p in ops.split(",")] if ops else []
        dst: str | None = None
        if base_m in ("movs", "mov") and len(parts) == 2:
            rd, src = parts
            imm = _parse_imm(src)
            if imm is not None:
                regs[rd] = imm & 0xFFFFFFFF
                double_hi_regs.discard(rd)
                dst = rd
            elif src in regs:
                regs[rd] = regs[src]
                if src in double_hi_regs:
                    double_hi_regs.add(rd)
                else:
                    double_hi_regs.discard(rd)
                dst = rd
            else:
                regs.pop(rd, None)
                double_hi_regs.discard(rd)
        elif base_m in ("mvns", "mvn") and len(parts) == 2:
            rd, rs = parts
            if rs in regs:
                regs[rd] = (~regs[rs]) & 0xFFFFFFFF
                double_hi_regs.discard(rd)
                dst = rd
            else:
                regs.pop(rd, None)
                double_hi_regs.discard(rd)
        elif base_m in ("negs", "neg") and len(parts) == 2:
            rd, rs = parts
            if rs in regs:
                regs[rd] = (-regs[rs]) & 0xFFFFFFFF
                double_hi_regs.discard(rd)
                dst = rd
            else:
                regs.pop(rd, None)
                double_hi_regs.discard(rd)
        elif base_m in ("rsbs", "rsb") and len(parts) in (2, 3):
            rd, rs = parts[0], parts[1]
            imm = _parse_imm(parts[2]) if len(parts) == 3 else 0
            if imm is not None and rs in regs:
                regs[rd] = (imm - regs[rs]) & 0xFFFFFFFF
                double_hi_regs.discard(rd)
                dst = rd
            else:
                regs.pop(rd, None)
                double_hi_regs.discard(rd)
        elif base_m in ("ldr", "ldrb", "ldrh", "ldrsb", "ldrsh") and len(parts) >= 2:
            rd = parts[0]
            rhs = ",".join(parts[1:]).strip()
            _check_mem_ea(rhs, addr, mnem, ops)
            m_pc = re.match(r"^\[pc,\s*#(-?(?:0x)?[0-9a-fA-F]+)\]$", rhs) if base_m == "ldr" else None
            if m_pc:
                target = ((addr + 4) & ~3) + int(m_pc.group(1), 0)
                if target in words:
                    regs[rd] = words[target]
                    if words[target] in allowed_double_hi:
                        double_hi_regs.add(rd)
                    else:
                        double_hi_regs.discard(rd)
                    dst = rd
                else:
                    regs.pop(rd, None)
                    double_hi_regs.discard(rd)
            else:
                ea = _eval_stack_ea(rhs)
                width = 4 if base_m == "ldr" else (2 if base_m in ("ldrh", "ldrsh") else 1)
                if (
                    ea is not None
                    and _is_stack_addr(ea)
                    and all(((ea + k) & 0xFFFFFFFF) in stack_bytes for k in range(width))
                ):
                    val_mem = sum(stack_bytes[(ea + k) & 0xFFFFFFFF] << (8 * k) for k in range(width))
                    if base_m == "ldrsb" and (val_mem & 0x80):
                        val_mem |= 0xFFFFFF00
                    elif base_m == "ldrsh" and (val_mem & 0x8000):
                        val_mem |= 0xFFFF0000
                    regs[rd] = val_mem & 0xFFFFFFFF
                    if base_m == "ldr" and ea in double_hi_stack:
                        double_hi_regs.add(rd)
                    else:
                        double_hi_regs.discard(rd)
                    dst = rd
                elif (
                    ea is not None
                    and data_mem is not None
                    and not _is_mmio_addr(ea)
                    and all(((ea + k) & 0xFFFFFFFF) in data_mem for k in range(width))
                ):
                    val_mem = sum(data_mem[(ea + k) & 0xFFFFFFFF] << (8 * k) for k in range(width))
                    if base_m == "ldrsb" and (val_mem & 0x80):
                        val_mem |= 0xFFFFFF00
                    elif base_m == "ldrsh" and (val_mem & 0x8000):
                        val_mem |= 0xFFFF0000
                    regs[rd] = val_mem & 0xFFFFFFFF
                    double_hi_regs.discard(rd)
                    dst = rd
                else:
                    regs.pop(rd, None)
                    double_hi_regs.discard(rd)
        elif base_m in ("str", "strb", "strh") and len(parts) >= 2:
            rs = parts[0]
            rhs = ",".join(parts[1:]).strip()
            _check_mem_ea(rhs, addr, mnem, ops, is_store=True)
            ea = _eval_stack_ea(rhs)
            if ea is not None and _is_stack_addr(ea):
                width = 4 if base_m == "str" else (2 if base_m == "strh" else 1)
                double_hi_stack.discard(ea)
                double_hi_stack.discard(ea & ~3)
                double_hi_stack.discard((ea + width - 1) & ~3)
                if rs in regs:
                    val_st = regs[rs]
                    for k in range(width):
                        stack_bytes[(ea + k) & 0xFFFFFFFF] = (val_st >> (8 * k)) & 0xFF
                    if base_m == "str" and rs in double_hi_regs:
                        double_hi_stack.add(ea)
                else:
                    for k in range(width):
                        stack_bytes.pop((ea + k) & 0xFFFFFFFF, None)
        elif base_m in ("lsls", "lsl", "lsrs", "lsr", "asrs", "asr") and len(parts) in (2, 3):
            if len(parts) == 2:
                rd, sh_s = parts
                rs = rd
            else:
                rd, rs, sh_s = parts
            imm = _parse_imm(sh_s)
            sh = imm if imm is not None else ((regs[sh_s] & 0xFF) if sh_s in regs else None)
            if sh is not None and rs in regs:
                val_in = regs[rs]
                if base_m.startswith("lsl"):
                    res_val = (val_in << sh) & 0xFFFFFFFF if sh < 32 else 0
                elif base_m.startswith("lsr"):
                    res_val = (val_in >> sh) & 0xFFFFFFFF if sh < 32 else 0
                else:
                    sval = (val_in - 0x100000000) if (val_in & 0x80000000) else val_in
                    res_val = (sval >> min(sh, 31)) & 0xFFFFFFFF
                regs[rd] = res_val
                double_hi_regs.discard(rd)
                dst = rd
            else:
                regs.pop(rd, None)
                double_hi_regs.discard(rd)
        elif base_m in ("rors", "ror") and len(parts) in (2, 3):
            if len(parts) == 2:
                rd, sh_s = parts
                rs = rd
            else:
                rd, rs, sh_s = parts
            imm = _parse_imm(sh_s)
            sh = imm if imm is not None else ((regs[sh_s] & 0xFF) if sh_s in regs else None)
            if sh is not None and rs in regs:
                rot = sh & 31
                v = regs[rs] & 0xFFFFFFFF
                regs[rd] = ((v >> rot) | ((v << (32 - rot)) & 0xFFFFFFFF)) if rot else v
                double_hi_regs.discard(rd)
                dst = rd
            else:
                regs.pop(rd, None)
                double_hi_regs.discard(rd)
        elif base_m in ("adds", "add", "subs", "sub") and len(parts) in (2, 3):
            is_sub = base_m.startswith("sub")
            if len(parts) == 2:
                rd, op2 = parts
                ra = rd
            else:
                rd, ra, op2 = parts
            imm = _parse_imm(op2)
            if ra in regs and imm is not None:
                regs[rd] = ((regs[ra] - imm) if is_sub else (regs[ra] + imm)) & 0xFFFFFFFF
                double_hi_regs.discard(rd)
                dst = rd
            elif ra in regs and op2 in regs:
                regs[rd] = ((regs[ra] - regs[op2]) if is_sub else (regs[ra] + regs[op2])) & 0xFFFFFFFF
                double_hi_regs.discard(rd)
                dst = rd
            else:
                regs.pop(rd, None)
                double_hi_regs.discard(rd)
        elif base_m in ("orrs", "orr", "ands", "and", "eors", "eor", "bics", "bic", "muls", "mul") and len(parts) in (2, 3):
            if len(parts) == 2:
                rd, rs = parts
                ra = rd
            else:
                rd, ra, rs = parts
            if ra in regs and rs in regs:
                a, b = regs[ra], regs[rs]
                if base_m.startswith("orr"):
                    regs[rd] = (a | b) & 0xFFFFFFFF
                elif base_m.startswith("and"):
                    regs[rd] = (a & b) & 0xFFFFFFFF
                elif base_m.startswith("eor"):
                    regs[rd] = (a ^ b) & 0xFFFFFFFF
                elif base_m.startswith("bic"):
                    regs[rd] = (a & (~b & 0xFFFFFFFF)) & 0xFFFFFFFF
                else:
                    regs[rd] = (a * b) & 0xFFFFFFFF
                double_hi_regs.discard(rd)
                dst = rd
            else:
                regs.pop(rd, None)
                double_hi_regs.discard(rd)
        elif base_m in ("uxtb", "uxth", "sxtb", "sxth", "rev") and len(parts) == 2:
            rd, rs = parts
            if rs in regs:
                v = regs[rs]
                if base_m == "uxtb":
                    regs[rd] = v & 0xFF
                elif base_m == "uxth":
                    regs[rd] = v & 0xFFFF
                elif base_m == "sxtb":
                    b = v & 0xFF
                    regs[rd] = (b | 0xFFFFFF00) if (b & 0x80) else b
                elif base_m == "sxth":
                    h = v & 0xFFFF
                    regs[rd] = (h | 0xFFFF0000) if (h & 0x8000) else h
                else:
                    regs[rd] = (
                        ((v & 0xFF) << 24)
                        | (((v >> 8) & 0xFF) << 16)
                        | (((v >> 16) & 0xFF) << 8)
                        | ((v >> 24) & 0xFF)
                    )
                double_hi_regs.discard(rd)
                dst = rd
            else:
                regs.pop(rd, None)
                double_hi_regs.discard(rd)
        elif parts and re.match(r"^(?:r\d+|ip)$", parts[0]) and base_m not in ("cmp", "cmn", "tst", "str", "strb", "strh"):
            regs.pop(parts[0], None)
            double_hi_regs.discard(parts[0])

        if dst is not None and dst in regs:
            val = regs[dst]
            if _is_mmio_addr(val) and not _allowed(val) and dst not in double_hi_regs:
                violations.append(f"{fn_name}@0x{addr:x}: synthesized unauthorized MMIO 0x{val:08x} via `{mnem} {ops}`")

    return violations


def _simulate_setup_mode_jumper(
    fn_lines: dict[str, list[str]],
    data_mem: dict[int, int],
    pin_seq: list[int],
    *,
    init_fns: tuple[str, ...] = (),
    extra_fns: set[str] | frozenset[str] = frozenset(),
) -> dict[str, object]:
    """Concretely execute compiled Thumb-1 machine instructions of sketch static initializers (`_GLOBAL__sub_I_*`),
    `setup()`, `execution_jumper()`, `glove1::Controller::Controller(glove1::Bus&, bool)`, AND `watchdog_begin()`
    (inlined or out-of-line) from `firmware.ino.elf` with real `.data` + `.rodata` + zeroed `.bss` SRAM and
    strict SAMD21 GCLK/WDT MMIO modeling (OPUS-R48-1, CARBON-R49-2).

    Proves genuine compiled control-flow & data-flow dependence from pinMode(MODE_PIN, INPUT_PULLUP) ->
    digitalRead(MODE_PIN) + delay(1) -> Controller(bus, execution_mode) -> stored Controller::execution_ and
    Controller::cap_ma_ (155 mA worn/glitch, 318 mA exec), AND verifies compiled GCLK2 / WDT->CONFIG /
    write-once WDT->CTRL.ALWAYSON behavior and zero unauthorized GCLK/WDT offset writes across init + setup."""
    ctor_sym = "glove1::Controller::Controller(glove1::Bus&, bool)"
    assert "setup" in fn_lines, "missing compiled setup() in ELF"
    assert ctor_sym in fn_lines, f"missing compiled {ctor_sym} in ELF"

    # Build unified instruction table & word-pool table across init_fns, setup(), execution_jumper(),
    # watchdog_begin(), sketch helpers, and Controller ctor.
    addr_to_insn: dict[int, tuple[int, str, str, str]] = {}
    addr_to_next: dict[int, int] = {}
    word_pool: dict[int, int] = {}
    fn_entry: dict[str, int] = {}

    load_names: list[str] = ["setup", "execution_jumper()", "watchdog_begin()", ctor_sym, *init_fns]
    for extra in sorted(extra_fns):
        if extra not in load_names and extra not in ("loop", "watchdog_feed()"):
            load_names.append(extra)
    for name in load_names:
        if name not in fn_lines:
            continue
        insns, words = _extract_fn_insns(fn_lines[name])
        if not insns:
            continue
        fn_entry[name] = insns[0][0]
        word_pool.update(words)
        for idx, insn in enumerate(insns):
            addr_to_insn[insn[0]] = insn
            if idx + 1 < len(insns):
                addr_to_next[insn[0]] = insns[idx + 1][0]

    ctor_ret_pc: int | None = None
    ctor_this: int | None = None
    ctor_exec_arg: int | None = None
    ctor_stored_exec: int | None = None
    ctor_cap_ma: int | None = None

    # SAMD21 GCLK & WDT hardware-precondition model (DS40001882 18.6.2.4 / 18.8.1 / 18.8.2):
    # - GCLK->STATUS (0x40000C01) bit 7 SYNCBUSY pulses once after GENDIV/GENCTRL/CLKCTRL writes.
    # - WDT->STATUS (0x40001007) bit 7 SYNCBUSY pulses once after CONFIG/CTRL/CLEAR writes.
    # - WDT->CTRL (0x40001000) bit 7 ALWAYSON is write-once and latches permanently once set.
    # - WDT->CONFIG (0x40001001) resets to PER_16K (0x0B) and is read-only while ENABLE or ALWAYSON is set.
    gclk_syncbusy = False
    wdt_syncbusy = False
    gclk_writes: list[tuple[int, int]] = []
    wdt_config = 0x0B
    wdt_config_writes: list[int] = []
    wdt_config_blocked = 0
    wdt_ctrl = 0x00
    wdt_ctrl_writes: list[int] = []
    wdt_alwayson_writes = 0

    regs: dict[str, int] = {f"r{i}": 0 for i in range(13)}
    regs["sp"] = 0x20007F00
    regs["lr"] = 0xFFFFFFFE
    flags = {"N": False, "Z": False, "C": False, "V": False}
    mem = dict(data_mem)
    call_stack: list[int] = []
    events: list[tuple[object, ...]] = []
    pin_iter = iter(pin_seq)

    def _rreg(name: str) -> int:
        if name == "ip":
            name = "r12"
        return regs[name]

    def _wreg(name: str, val: int) -> None:
        if name == "ip":
            name = "r12"
        regs[name] = val & 0xFFFFFFFF

    def _read_u8(addr: int) -> int:
        nonlocal gclk_syncbusy, wdt_syncbusy
        a = addr & 0xFFFFFFFF
        if a == 0x40000C01:  # GCLK->STATUS
            if gclk_syncbusy:
                gclk_syncbusy = False
                return 0x80
            return 0x00
        if a == 0x40001000:  # WDT->CTRL
            return wdt_ctrl
        if a == 0x40001001:  # WDT->CONFIG
            return wdt_config
        if a == 0x40001007:  # WDT->STATUS
            if wdt_syncbusy:
                wdt_syncbusy = False
                return 0x80
            return 0x00
        return mem.get(a, 0)

    def _read_u16(addr: int) -> int:
        a = addr & 0xFFFFFFFF
        return _read_u8(a) | (_read_u8(a + 1) << 8)

    def _read_u32(addr: int) -> int:
        a = addr & 0xFFFFFFFF
        if a in word_pool:
            return word_pool[a]
        return _read_u8(a) | (_read_u8(a + 1) << 8) | (_read_u8(a + 2) << 16) | (_read_u8(a + 3) << 24)

    def _handle_mmio_write(a: int, width: int, val: int) -> None:
        nonlocal gclk_syncbusy, wdt_syncbusy, wdt_config, wdt_config_blocked, wdt_ctrl, wdt_alwayson_writes
        if 0x40000C00 <= a <= 0x40000FFF:
            if (a == 0x40000C02 and width <= 2) or (a in (0x40000C04, 0x40000C08) and width <= 4):
                mask = (1 << (8 * width)) - 1
                gclk_writes.append((a, val & mask))
                events.append(("GCLK", a, val & mask))
                gclk_syncbusy = True
                return
            raise AssertionError(
                f"forbidden GCLK MMIO write at 0x{a:08x} (width={width}, val=0x{val:x})"
            )
        if 0x40001000 <= a <= 0x400013FF:
            for k in range(width):
                ba = a + k
                bv = (val >> (8 * k)) & 0xFF
                if ba == 0x40001000:  # WDT->CTRL
                    wdt_ctrl_writes.append(bv)
                    if bv & 0x80:
                        wdt_alwayson_writes += 1
                    wdt_ctrl = bv | (wdt_ctrl & 0x80)
                    events.append(("WDT_CTRL", bv))
                    wdt_syncbusy = True
                elif ba == 0x40001001:  # WDT->CONFIG
                    if wdt_ctrl & (0x02 | 0x80):
                        wdt_config_blocked += 1
                    else:
                        wdt_config = bv
                        wdt_config_writes.append(bv)
                    events.append(("WDT_CONFIG", bv))
                    wdt_syncbusy = True
                elif ba == 0x40001008:  # WDT->CLEAR
                    events.append(("WDT_CLEAR", bv))
                    wdt_syncbusy = True
                else:
                    raise AssertionError(
                        f"forbidden WDT MMIO write at 0x{ba:08x} (base=0x{a:08x}, width={width}, val=0x{val:x})"
                    )
            return
        for k in range(width):
            ba = (a + k) & 0xFFFFFFFF
            if _is_mmio_addr(ba):
                raise AssertionError(
                    f"unexpected MMIO write at 0x{ba:08x} (base=0x{a:08x}, width={width}, val=0x{val:x})"
                )

    def _write_u8(addr: int, val: int) -> None:
        a = addr & 0xFFFFFFFF
        _handle_mmio_write(a, 1, val)
        mem[a] = val & 0xFF

    def _write_u16(addr: int, val: int) -> None:
        a = addr & 0xFFFFFFFF
        _handle_mmio_write(a, 2, val)
        mem[a] = val & 0xFF
        mem[(a + 1) & 0xFFFFFFFF] = (val >> 8) & 0xFF

    def _write_u32(addr: int, val: int) -> None:
        a = addr & 0xFFFFFFFF
        _handle_mmio_write(a, 4, val)
        for k in range(4):
            mem[(a + k) & 0xFFFFFFFF] = (val >> (8 * k)) & 0xFF

    def _set_nz(val: int) -> None:
        v = val & 0xFFFFFFFF
        flags["N"] = bool(v & 0x80000000)
        flags["Z"] = v == 0

    def _set_add(a: int, b: int) -> int:
        raw = (a & 0xFFFFFFFF) + (b & 0xFFFFFFFF)
        res = raw & 0xFFFFFFFF
        _set_nz(res)
        flags["C"] = raw > 0xFFFFFFFF
        flags["V"] = bool((~(a ^ b) & (a ^ res)) & 0x80000000)
        return res

    def _set_sub(a: int, b: int) -> int:
        a &= 0xFFFFFFFF
        b &= 0xFFFFFFFF
        res = (a - b) & 0xFFFFFFFF
        _set_nz(res)
        flags["C"] = a >= b
        flags["V"] = bool(((a ^ b) & (a ^ res)) & 0x80000000)
        return res

    def _cond_holds(cc: str) -> bool:
        n, z, c, v = flags["N"], flags["Z"], flags["C"], flags["V"]
        return {
            "eq": z,
            "ne": not z,
            "cs": c,
            "hs": c,
            "cc": not c,
            "lo": not c,
            "mi": n,
            "pl": not n,
            "vs": v,
            "vc": not v,
            "hi": c and not z,
            "ls": (not c) or z,
            "ge": n == v,
            "lt": n != v,
            "gt": (not z) and (n == v),
            "le": z or (n != v),
        }[cc]

    def _eval_ea(pc: int, rhs: str) -> int:
        m_pc = re.match(r"^\[pc,\s*#(-?(?:0x)?[0-9a-fA-F]+)\]$", rhs)
        if m_pc:
            return ((pc + 4) & ~3) + int(m_pc.group(1), 0)
        m_imm = re.match(r"^\[(r\d+|sp|ip)(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", rhs)
        if m_imm:
            off = int(m_imm.group(2), 0) if m_imm.group(2) else 0
            return (_rreg(m_imm.group(1)) + off) & 0xFFFFFFFF
        m_reg = re.match(r"^\[(r\d+|sp|ip),\s*(r\d+|ip)\]$", rhs)
        if m_reg:
            return (_rreg(m_reg.group(1)) + _rreg(m_reg.group(2))) & 0xFFFFFFFF
        raise AssertionError(f"unsupported Thumb-1 addressing mode at 0x{pc:x}: {rhs!r}")

    def _parse_reglist(ops: str) -> list[str]:
        inner = ops.strip().lstrip("{").rstrip("}")
        out: list[str] = []
        for tok in inner.split(","):
            tok = tok.strip()
            if "-" in tok:
                lo_s, hi_s = tok.split("-", 1)
                for idx in range(int(lo_s[1:]), int(hi_s[1:]) + 1):
                    out.append(f"r{idx}")
            elif tok:
                out.append(tok)
        return out

    def _run_entry(entry_name: str) -> None:
        nonlocal ctor_ret_pc, ctor_this, ctor_exec_arg, ctor_stored_exec, ctor_cap_ma
        assert entry_name in fn_entry, f"missing compiled {entry_name} in Thumb-1 simulator"
        for i in range(13):
            regs[f"r{i}"] = 0
        regs["sp"] = 0x20007F00
        regs["lr"] = 0xFFFFFFFE
        flags["N"] = flags["Z"] = flags["C"] = flags["V"] = False
        call_stack.clear()
        pc = fn_entry[entry_name]
        for _ in range(3000):
            assert pc in addr_to_insn, f"{entry_name} Thumb-1 simulator jumped to unmapped address 0x{pc:x}"
            addr, mnem, ops, raw = addr_to_insn[pc]
            base_m = mnem.split(".", 1)[0]
            next_pc = addr_to_next.get(pc, -1)

            if base_m == "nop":
                pc = next_pc
                continue

            if base_m == "push":
                rlist = _parse_reglist(ops)
                regs["sp"] = (regs["sp"] - 4 * len(rlist)) & 0xFFFFFFFF
                for idx, r in enumerate(rlist):
                    _write_u32(regs["sp"] + 4 * idx, _rreg(r))
                pc = next_pc
                continue

            if base_m == "pop":
                rlist = _parse_reglist(ops)
                jumped = False
                for idx, r in enumerate(rlist):
                    val = _read_u32(regs["sp"] + 4 * idx)
                    if r == "pc":
                        jumped = True
                    else:
                        _wreg(r, val)
                regs["sp"] = (regs["sp"] + 4 * len(rlist)) & 0xFFFFFFFF
                if jumped:
                    if call_stack:
                        ret_pc = call_stack.pop()
                        if ctor_ret_pc is not None and ret_pc == ctor_ret_pc and ctor_stored_exec is None:
                            assert ctor_this is not None and ctor_exec_arg is not None
                            ctor_stored_exec = _read_u8(ctor_this + 4)
                            ctor_cap_ma = _read_u32(ctor_this + 8)
                        pc = ret_pc
                        continue
                    return
                pc = next_pc
                continue

            if base_m in ("stmia", "stm", "ldmia", "ldm"):
                m_blk = re.match(r"^([a-z0-9]+)(!?)\s*,\s*(\{.+\})$", ops)
                assert m_blk, f"unexpected {base_m} syntax at 0x{addr:x}: {raw}"
                base_r, bang, rlist_s = m_blk.group(1), m_blk.group(2), m_blk.group(3)
                rlist = _parse_reglist(rlist_s)
                ea = _rreg(base_r)
                for r in rlist:
                    if base_m.startswith("stm"):
                        _write_u32(ea, _rreg(r))
                    else:
                        _wreg(r, _read_u32(ea))
                    ea = (ea + 4) & 0xFFFFFFFF
                if bang == "!":
                    _wreg(base_r, ea)
                pc = next_pc
                continue

            if base_m == "bx":
                if ops.strip() == "lr" and call_stack:
                    ret_pc = call_stack.pop()
                    if ctor_ret_pc is not None and ret_pc == ctor_ret_pc and ctor_stored_exec is None:
                        assert ctor_this is not None and ctor_exec_arg is not None
                        ctor_stored_exec = _read_u8(ctor_this + 4)
                        ctor_cap_ma = _read_u32(ctor_this + 8)
                    pc = ret_pc
                    continue
                return

            if base_m == "bl":
                m_tgt = re.match(r"^[0-9a-fA-F]+\s+<([^>+]+)>$", ops)
                assert m_tgt, f"unexpected bl syntax in {entry_name} at 0x{addr:x}: {raw}"
                tgt = m_tgt.group(1)
                if tgt == ctor_sym:
                    ctor_this = regs["r0"]
                    ctor_exec_arg = regs["r2"] & 0xFF
                    ctor_ret_pc = next_pc
                    call_stack.append(next_pc)
                    pc = fn_entry[ctor_sym]
                    continue
                if tgt in fn_entry and tgt != "setup" and tgt not in init_fns:
                    call_stack.append(next_pc)
                    pc = fn_entry[tgt]
                    continue
                if tgt == "pinMode":
                    events.append(("pinMode", regs["r0"], regs["r1"]))
                    regs["r0"] = 0
                elif tgt == "digitalWrite":
                    events.append(("digitalWrite", regs["r0"], regs["r1"]))
                    regs["r0"] = 0
                elif tgt == "digitalRead":
                    events.append(("digitalRead", regs["r0"]))
                    regs["r0"] = next(pin_iter, 1)
                elif tgt == "delay":
                    events.append(("delay", regs["r0"]))
                    regs["r0"] = 0
                elif tgt == "Uart::begin(unsigned long)":
                    events.append(("Uart::begin", regs["r1"]))
                    regs["r0"] = 0
                elif tgt == "Serial_::begin(unsigned long)":
                    events.append(("Serial_::begin", regs["r1"]))
                    regs["r0"] = 0
                elif tgt == "millis":
                    events.append(("millis",))
                    regs["r0"] = 100
                else:
                    events.append(("call", tgt))
                    regs["r0"] = 0
                regs["r1"] = regs["r2"] = regs["r3"] = 0
                pc = next_pc
                continue

            if base_m == "b" or (base_m.startswith("b") and len(base_m) == 3 and base_m[1:] in (
                "eq", "ne", "cs", "hs", "cc", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le"
            )):
                m_b = re.match(r"^([0-9a-fA-F]+)\b", ops)
                assert m_b, f"unexpected branch syntax at 0x{addr:x}: {raw}"
                target_pc = int(m_b.group(1), 16)
                if base_m == "b" or _cond_holds(base_m[1:]):
                    pc = target_pc
                else:
                    pc = next_pc
                continue

            if base_m in ("cbz", "cbnz"):
                parts = [p.strip() for p in ops.split(",")]
                val = _rreg(parts[0])
                target_pc = int(parts[1].split()[0], 16)
                taken = (val == 0) if base_m == "cbz" else (val != 0)
                pc = target_pc if taken else next_pc
                continue

            parts = [p.strip() for p in ops.split(",")]
            if base_m in ("movs", "mov"):
                rd, src = parts
                imm = _parse_imm(src)
                val = (imm & 0xFFFFFFFF) if imm is not None else _rreg(src)
                _wreg(rd, val)
                if base_m == "movs":
                    _set_nz(val)
            elif base_m in ("adds", "add"):
                if len(parts) == 2:
                    rd, op2 = parts
                    ra = rd
                else:
                    rd, ra, op2 = parts
                imm = _parse_imm(op2)
                rhs = imm if imm is not None else _rreg(op2)
                if base_m == "adds":
                    _wreg(rd, _set_add(_rreg(ra), rhs))
                else:
                    _wreg(rd, _rreg(ra) + rhs)
            elif base_m in ("subs", "sub"):
                if len(parts) == 2:
                    rd, op2 = parts
                    ra = rd
                else:
                    rd, ra, op2 = parts
                imm = _parse_imm(op2)
                rhs = imm if imm is not None else _rreg(op2)
                if base_m == "subs":
                    _wreg(rd, _set_sub(_rreg(ra), rhs))
                else:
                    _wreg(rd, _rreg(ra) - rhs)
            elif base_m == "cmp":
                ra, op2 = parts
                imm = _parse_imm(op2)
                _set_sub(_rreg(ra), imm if imm is not None else _rreg(op2))
            elif base_m == "tst":
                ra, rb = parts
                _set_nz(_rreg(ra) & _rreg(rb))
            elif base_m in ("lsls", "lsl"):
                if len(parts) == 2:
                    rd, sh_s = parts
                    rs = rd
                else:
                    rd, rs, sh_s = parts
                imm = _parse_imm(sh_s)
                sh = imm if imm is not None else (_rreg(sh_s) & 0xFF)
                val = (_rreg(rs) << sh) & 0xFFFFFFFF if sh < 32 else 0
                if base_m == "lsls" and sh > 0:
                    flags["C"] = bool((_rreg(rs) >> (32 - sh)) & 1) if sh <= 32 else False
                    _set_nz(val)
                _wreg(rd, val)
            elif base_m in ("lsrs", "lsr"):
                if len(parts) == 2:
                    rd, sh_s = parts
                    rs = rd
                else:
                    rd, rs, sh_s = parts
                imm = _parse_imm(sh_s)
                sh = imm if imm is not None else (_rreg(sh_s) & 0xFF)
                val = (_rreg(rs) >> sh) & 0xFFFFFFFF if sh < 32 else 0
                if base_m == "lsrs" and sh > 0:
                    flags["C"] = bool((_rreg(rs) >> (sh - 1)) & 1) if sh <= 32 else False
                    _set_nz(val)
                _wreg(rd, val)
            elif base_m in ("asrs", "asr"):
                if len(parts) == 2:
                    rd, sh_s = parts
                    rs = rd
                else:
                    rd, rs, sh_s = parts
                imm = _parse_imm(sh_s)
                sh = imm if imm is not None else (_rreg(sh_s) & 0xFF)
                sval = _rreg(rs)
                if sval & 0x80000000:
                    sval -= 0x100000000
                val = (sval >> min(sh, 31)) & 0xFFFFFFFF
                _wreg(rd, val)
                if base_m == "asrs":
                    _set_nz(val)
            elif base_m in ("ands", "and", "orrs", "orr", "eors", "eor", "bics", "bic", "muls", "mul"):
                rd, rs = parts[0], parts[1]
                a, b = _rreg(rd), _rreg(rs)
                if base_m.startswith("and"):
                    val = a & b
                elif base_m.startswith("orr"):
                    val = a | b
                elif base_m.startswith("eor"):
                    val = a ^ b
                elif base_m.startswith("bic"):
                    val = a & (~b & 0xFFFFFFFF)
                else:
                    val = (a * b) & 0xFFFFFFFF
                _wreg(rd, val)
                if base_m.endswith("s"):
                    _set_nz(val)
            elif base_m in ("negs", "rsbs"):
                rd, rs = parts[0], parts[1]
                _wreg(rd, _set_sub(0, _rreg(rs)))
            elif base_m in ("mvns", "mvn"):
                rd, rs = parts[0], parts[1]
                val = (~_rreg(rs)) & 0xFFFFFFFF
                _wreg(rd, val)
                if base_m == "mvns":
                    _set_nz(val)
            elif base_m == "uxtb":
                _wreg(parts[0], _rreg(parts[1]) & 0xFF)
            elif base_m == "uxth":
                _wreg(parts[0], _rreg(parts[1]) & 0xFFFF)
            elif base_m == "sxtb":
                v = _rreg(parts[1]) & 0xFF
                _wreg(parts[0], (v - 0x100) if v >= 0x80 else v)
            elif base_m == "sxth":
                v = _rreg(parts[1]) & 0xFFFF
                _wreg(parts[0], (v - 0x10000) if v >= 0x8000 else v)
            elif base_m in ("ldr", "ldrb", "ldrh", "ldrsb", "ldrsh"):
                rd = parts[0]
                ea = _eval_ea(pc, ",".join(parts[1:]).strip())
                if base_m == "ldr":
                    _wreg(rd, _read_u32(ea))
                elif base_m == "ldrb":
                    _wreg(rd, _read_u8(ea))
                elif base_m == "ldrh":
                    _wreg(rd, _read_u16(ea))
                elif base_m == "ldrsb":
                    v = _read_u8(ea)
                    _wreg(rd, (v - 0x100) if v >= 0x80 else v)
                else:
                    v = _read_u16(ea)
                    _wreg(rd, (v - 0x10000) if v >= 0x8000 else v)
            elif base_m in ("str", "strb", "strh"):
                rs = parts[0]
                ea = _eval_ea(pc, ",".join(parts[1:]).strip())
                if base_m == "str":
                    _write_u32(ea, _rreg(rs))
                elif base_m == "strb":
                    _write_u8(ea, _rreg(rs))
                else:
                    _write_u16(ea, _rreg(rs))
            else:
                raise AssertionError(f"unsupported instruction in {entry_name} at 0x{addr:x}: {raw}")

            pc = next_pc
        raise AssertionError(f"{entry_name} did not return within Thumb-1 simulator step budget")

    for init_fn in init_fns:
        _run_entry(init_fn)
    _run_entry("setup")

    assert ctor_exec_arg is not None and ctor_stored_exec is not None and ctor_cap_ma is not None, (
        "setup() did not execute Controller::Controller(glove1::Bus&, bool)"
    )
    return {
        "execution_mode": ctor_exec_arg,
        "stored_execution": ctor_stored_exec,
        "cap_ma": ctor_cap_ma,
        "ctor_this": ctor_this,
        "mem": mem,
        "events": events,
        "gclk_writes": gclk_writes,
        "wdt_config": wdt_config,
        "wdt_config_writes": wdt_config_writes,
        "wdt_config_blocked": wdt_config_blocked,
        "wdt_ctrl": wdt_ctrl,
        "wdt_ctrl_writes": wdt_ctrl_writes,
        "wdt_alwayson_writes": wdt_alwayson_writes,
    }


def _simulate_controller_limit(
    fn_lines: dict[str, list[str]],
    base_mem: dict[int, int],
    this_ptr: int,
    j: int,
    want: float,
    deg: float,
    *,
    extra_fns: set[str] | frozenset[str] = frozenset(),
) -> float:
    """Concretely execute compiled Thumb-1 `glove1::Controller::limit(int, double, double) const` from
    `firmware.ino.elf` on a constructed `Controller` object (`this_ptr`), stubbing ARM EABI soft-float
    helpers (`__aeabi_i2d`, `__aeabi_dcmpeq/lt/le/gt/ge/un`, `__aeabi_dadd/sub/mul/div`, `__aeabi_d2iz`)
    with exact IEEE-754 Python doubles (OPUS-R50-4, CARBON-R50-3)."""
    limit_sym = "glove1::Controller::limit(int, double, double) const"
    assert limit_sym in fn_lines, f"missing compiled {limit_sym} in ELF"

    addr_to_insn: dict[int, tuple[int, str, str, str]] = {}
    addr_to_next: dict[int, int] = {}
    word_pool: dict[int, int] = {}
    fn_entry: dict[str, int] = {}

    load_names: list[str] = [limit_sym]
    for extra in sorted(extra_fns):
        if extra not in load_names:
            load_names.append(extra)
    for name in load_names:
        if name not in fn_lines:
            continue
        insns, words = _extract_fn_insns(fn_lines[name])
        if not insns:
            continue
        fn_entry[name] = insns[0][0]
        word_pool.update(words)
        for idx, insn in enumerate(insns):
            addr_to_insn[insn[0]] = insn
            if idx + 1 < len(insns):
                addr_to_next[insn[0]] = insns[idx + 1][0]

    mem = dict(base_mem)
    sp = 0x20007E00
    want_lo, want_hi = struct.unpack("<II", struct.pack("<d", float(want)))
    deg_lo, deg_hi = struct.unpack("<II", struct.pack("<d", float(deg)))
    for off, word in ((0, deg_lo), (4, deg_hi)):
        for k in range(4):
            mem[(sp + off + k) & 0xFFFFFFFF] = (word >> (8 * k)) & 0xFF

    regs: dict[str, int] = {f"r{i}": 0 for i in range(13)}
    regs["r0"] = this_ptr & 0xFFFFFFFF
    regs["r1"] = j & 0xFFFFFFFF
    regs["r2"] = want_lo
    regs["r3"] = want_hi
    regs["sp"] = sp
    regs["lr"] = 0xFFFFFFFE
    flags = {"N": False, "Z": False, "C": False, "V": False}
    call_stack: list[int] = []

    def _rreg(name: str) -> int:
        return regs["r12" if name == "ip" else name]

    def _wreg(name: str, val: int) -> None:
        regs["r12" if name == "ip" else name] = val & 0xFFFFFFFF

    def _read_u8(addr: int) -> int:
        return mem.get(addr & 0xFFFFFFFF, 0)

    def _read_u16(addr: int) -> int:
        a = addr & 0xFFFFFFFF
        return _read_u8(a) | (_read_u8(a + 1) << 8)

    def _read_u32(addr: int) -> int:
        a = addr & 0xFFFFFFFF
        if a in word_pool:
            return word_pool[a]
        return _read_u8(a) | (_read_u8(a + 1) << 8) | (_read_u8(a + 2) << 16) | (_read_u8(a + 3) << 24)

    def _write_u8(addr: int, val: int) -> None:
        a = addr & 0xFFFFFFFF
        if _is_mmio_addr(a):
            raise AssertionError(f"Controller::limit() wrote MMIO 0x{a:08x}")
        mem[a] = val & 0xFF

    def _write_u16(addr: int, val: int) -> None:
        _write_u8(addr, val)
        _write_u8(addr + 1, val >> 8)

    def _write_u32(addr: int, val: int) -> None:
        for k in range(4):
            _write_u8(addr + k, val >> (8 * k))

    def _set_nz(val: int) -> None:
        v = val & 0xFFFFFFFF
        flags["N"] = bool(v & 0x80000000)
        flags["Z"] = v == 0

    def _set_add(a: int, b: int) -> int:
        raw = (a & 0xFFFFFFFF) + (b & 0xFFFFFFFF)
        res = raw & 0xFFFFFFFF
        _set_nz(res)
        flags["C"] = raw > 0xFFFFFFFF
        flags["V"] = bool((~(a ^ b) & (a ^ res)) & 0x80000000)
        return res

    def _set_sub(a: int, b: int) -> int:
        a &= 0xFFFFFFFF
        b &= 0xFFFFFFFF
        res = (a - b) & 0xFFFFFFFF
        _set_nz(res)
        flags["C"] = a >= b
        flags["V"] = bool(((a ^ b) & (a ^ res)) & 0x80000000)
        return res

    def _cond_holds(cc: str) -> bool:
        n, z, c, v = flags["N"], flags["Z"], flags["C"], flags["V"]
        return {
            "eq": z, "ne": not z, "cs": c, "hs": c, "cc": not c, "lo": not c,
            "mi": n, "pl": not n, "vs": v, "vc": not v, "hi": c and not z,
            "ls": (not c) or z, "ge": n == v, "lt": n != v,
            "gt": (not z) and (n == v), "le": z or (n != v),
        }[cc]

    def _eval_ea(pc: int, rhs: str) -> int:
        m_pc = re.match(r"^\[pc,\s*#(-?(?:0x)?[0-9a-fA-F]+)\]$", rhs)
        if m_pc:
            return ((pc + 4) & ~3) + int(m_pc.group(1), 0)
        m_imm = re.match(r"^\[(r\d+|sp|ip)(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", rhs)
        if m_imm:
            off = int(m_imm.group(2), 0) if m_imm.group(2) else 0
            return (_rreg(m_imm.group(1)) + off) & 0xFFFFFFFF
        m_reg = re.match(r"^\[(r\d+|sp|ip),\s*(r\d+|ip)\]$", rhs)
        if m_reg:
            return (_rreg(m_reg.group(1)) + _rreg(m_reg.group(2))) & 0xFFFFFFFF
        raise AssertionError(f"unsupported Thumb-1 addressing mode in limit() at 0x{pc:x}: {rhs!r}")

    def _parse_reglist(ops: str) -> list[str]:
        inner = ops.strip().lstrip("{").rstrip("}")
        out: list[str] = []
        for tok in inner.split(","):
            tok = tok.strip()
            if "-" in tok:
                lo_s, hi_s = tok.split("-", 1)
                for idx in range(int(lo_s[1:]), int(hi_s[1:]) + 1):
                    out.append(f"r{idx}")
            elif tok:
                out.append(tok)
        return out

    def _unpack_d(lo: int, hi: int) -> float:
        return struct.unpack("<d", struct.pack("<II", lo & 0xFFFFFFFF, hi & 0xFFFFFFFF))[0]

    def _pack_d(val: float) -> tuple[int, int]:
        return struct.unpack("<II", struct.pack("<d", float(val)))

    pc = fn_entry[limit_sym]
    for _ in range(2000):
        assert pc in addr_to_insn, f"limit() Thumb-1 simulator jumped to unmapped address 0x{pc:x}"
        addr, mnem, ops, raw = addr_to_insn[pc]
        base_m = mnem.split(".", 1)[0]
        next_pc = addr_to_next.get(pc, -1)

        if base_m == "nop":
            pc = next_pc
            continue
        if base_m == "push":
            rlist = _parse_reglist(ops)
            regs["sp"] = (regs["sp"] - 4 * len(rlist)) & 0xFFFFFFFF
            for idx, r in enumerate(rlist):
                _write_u32(regs["sp"] + 4 * idx, _rreg(r))
            pc = next_pc
            continue
        if base_m == "pop":
            rlist = _parse_reglist(ops)
            jumped = False
            for idx, r in enumerate(rlist):
                val = _read_u32(regs["sp"] + 4 * idx)
                if r == "pc":
                    jumped = True
                else:
                    _wreg(r, val)
            regs["sp"] = (regs["sp"] + 4 * len(rlist)) & 0xFFFFFFFF
            if jumped:
                if call_stack:
                    pc = call_stack.pop()
                    continue
                return _unpack_d(regs["r0"], regs["r1"])
            pc = next_pc
            continue
        if base_m == "bx":
            if ops.strip() == "lr" and call_stack:
                pc = call_stack.pop()
                continue
            return _unpack_d(regs["r0"], regs["r1"])
        if base_m == "bl":
            m_tgt = re.match(r"^[0-9a-fA-F]+\s+<([^>+]+)>$", ops)
            assert m_tgt, f"unexpected bl syntax in limit() at 0x{addr:x}: {raw}"
            tgt = m_tgt.group(1)
            if tgt in fn_entry and tgt != limit_sym:
                call_stack.append(next_pc)
                pc = fn_entry[tgt]
                continue
            if tgt == "__aeabi_i2d":
                iv = regs["r0"] - 0x100000000 if (regs["r0"] & 0x80000000) else regs["r0"]
                regs["r0"], regs["r1"] = _pack_d(float(iv))
            elif tgt == "__aeabi_ui2d":
                regs["r0"], regs["r1"] = _pack_d(float(regs["r0"]))
            elif tgt == "__aeabi_dcmpeq":
                regs["r0"] = 1 if _unpack_d(regs["r0"], regs["r1"]) == _unpack_d(regs["r2"], regs["r3"]) else 0
            elif tgt == "__aeabi_dcmplt":
                regs["r0"] = 1 if _unpack_d(regs["r0"], regs["r1"]) < _unpack_d(regs["r2"], regs["r3"]) else 0
            elif tgt == "__aeabi_dcmple":
                regs["r0"] = 1 if _unpack_d(regs["r0"], regs["r1"]) <= _unpack_d(regs["r2"], regs["r3"]) else 0
            elif tgt == "__aeabi_dcmpgt":
                regs["r0"] = 1 if _unpack_d(regs["r0"], regs["r1"]) > _unpack_d(regs["r2"], regs["r3"]) else 0
            elif tgt == "__aeabi_dcmpge":
                regs["r0"] = 1 if _unpack_d(regs["r0"], regs["r1"]) >= _unpack_d(regs["r2"], regs["r3"]) else 0
            elif tgt == "__aeabi_dcmpun":
                a, b = _unpack_d(regs["r0"], regs["r1"]), _unpack_d(regs["r2"], regs["r3"])
                regs["r0"] = 1 if (math.isnan(a) or math.isnan(b)) else 0
            elif tgt == "__aeabi_dadd":
                regs["r0"], regs["r1"] = _pack_d(_unpack_d(regs["r0"], regs["r1"]) + _unpack_d(regs["r2"], regs["r3"]))
            elif tgt == "__aeabi_dsub":
                regs["r0"], regs["r1"] = _pack_d(_unpack_d(regs["r0"], regs["r1"]) - _unpack_d(regs["r2"], regs["r3"]))
            elif tgt == "__aeabi_dmul":
                regs["r0"], regs["r1"] = _pack_d(_unpack_d(regs["r0"], regs["r1"]) * _unpack_d(regs["r2"], regs["r3"]))
            elif tgt == "__aeabi_ddiv":
                regs["r0"], regs["r1"] = _pack_d(_unpack_d(regs["r0"], regs["r1"]) / _unpack_d(regs["r2"], regs["r3"]))
            elif tgt == "__aeabi_d2iz":
                dv = _unpack_d(regs["r0"], regs["r1"])
                regs["r0"] = (int(dv) & 0xFFFFFFFF) if math.isfinite(dv) else 0
            elif tgt == "__aeabi_d2uiz":
                dv = _unpack_d(regs["r0"], regs["r1"])
                regs["r0"] = (int(dv) & 0xFFFFFFFF) if (math.isfinite(dv) and dv >= 0.0) else 0
            else:
                raise AssertionError(f"unexpected call {tgt!r} inside compiled Controller::limit() at 0x{addr:x}")
            regs["r2"] = regs["r3"] = 0
            pc = next_pc
            continue
        if base_m == "b" or (base_m.startswith("b") and len(base_m) == 3 and base_m[1:] in (
            "eq", "ne", "cs", "hs", "cc", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le"
        )):
            m_b = re.match(r"^([0-9a-fA-F]+)\b", ops)
            assert m_b, f"unexpected branch syntax in limit() at 0x{addr:x}: {raw}"
            target_pc = int(m_b.group(1), 16)
            pc = target_pc if (base_m == "b" or _cond_holds(base_m[1:])) else next_pc
            continue
        if base_m in ("cbz", "cbnz"):
            parts = [p.strip() for p in ops.split(",")]
            val = _rreg(parts[0])
            target_pc = int(parts[1].split()[0], 16)
            pc = target_pc if ((val == 0) if base_m == "cbz" else (val != 0)) else next_pc
            continue

        parts = [p.strip() for p in ops.split(",")]
        if base_m in ("movs", "mov"):
            rd, src = parts
            imm = _parse_imm(src)
            val = (imm & 0xFFFFFFFF) if imm is not None else _rreg(src)
            _wreg(rd, val)
            if base_m == "movs":
                _set_nz(val)
        elif base_m in ("adds", "add"):
            rd, ra, op2 = (parts[0], parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[1], parts[2])
            imm = _parse_imm(op2)
            rhs = imm if imm is not None else _rreg(op2)
            _wreg(rd, _set_add(_rreg(ra), rhs) if base_m == "adds" else (_rreg(ra) + rhs))
        elif base_m in ("subs", "sub"):
            rd, ra, op2 = (parts[0], parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[1], parts[2])
            imm = _parse_imm(op2)
            rhs = imm if imm is not None else _rreg(op2)
            _wreg(rd, _set_sub(_rreg(ra), rhs) if base_m == "subs" else (_rreg(ra) - rhs))
        elif base_m == "cmp":
            ra, op2 = parts
            imm = _parse_imm(op2)
            _set_sub(_rreg(ra), imm if imm is not None else _rreg(op2))
        elif base_m == "tst":
            _set_nz(_rreg(parts[0]) & _rreg(parts[1]))
        elif base_m in ("lsls", "lsl", "lsrs", "lsr", "asrs", "asr"):
            rd, rs, sh_s = (parts[0], parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[1], parts[2])
            imm = _parse_imm(sh_s)
            sh = imm if imm is not None else (_rreg(sh_s) & 0xFF)
            v_in = _rreg(rs)
            if base_m.startswith("lsl"):
                val = (v_in << sh) & 0xFFFFFFFF if sh < 32 else 0
                if base_m == "lsls" and sh > 0:
                    flags["C"] = bool((v_in >> (32 - sh)) & 1) if sh <= 32 else False
                    _set_nz(val)
            elif base_m.startswith("lsr"):
                val = (v_in >> sh) & 0xFFFFFFFF if sh < 32 else 0
                if base_m == "lsrs" and sh > 0:
                    flags["C"] = bool((v_in >> (sh - 1)) & 1) if sh <= 32 else False
                    _set_nz(val)
            else:
                sval = v_in - 0x100000000 if (v_in & 0x80000000) else v_in
                val = (sval >> min(sh, 31)) & 0xFFFFFFFF
                if base_m == "asrs":
                    _set_nz(val)
            _wreg(rd, val)
        elif base_m in ("ands", "and", "orrs", "orr", "eors", "eor", "bics", "bic", "muls", "mul"):
            rd, rs = parts[0], parts[1]
            a, b = _rreg(rd), _rreg(rs)
            if base_m.startswith("and"):
                val = a & b
            elif base_m.startswith("orr"):
                val = a | b
            elif base_m.startswith("eor"):
                val = a ^ b
            elif base_m.startswith("bic"):
                val = a & (~b & 0xFFFFFFFF)
            else:
                val = (a * b) & 0xFFFFFFFF
            _wreg(rd, val)
            if base_m.endswith("s"):
                _set_nz(val)
        elif base_m in ("negs", "rsbs"):
            _wreg(parts[0], _set_sub(0, _rreg(parts[1])))
        elif base_m in ("mvns", "mvn"):
            val = (~_rreg(parts[1])) & 0xFFFFFFFF
            _wreg(parts[0], val)
            if base_m == "mvns":
                _set_nz(val)
        elif base_m in ("uxtb", "uxth", "sxtb", "sxth"):
            v = _rreg(parts[1])
            if base_m == "uxtb":
                val = v & 0xFF
            elif base_m == "uxth":
                val = v & 0xFFFF
            elif base_m == "sxtb":
                b = v & 0xFF
                val = (b - 0x100) if b >= 0x80 else b
            else:
                h = v & 0xFFFF
                val = (h - 0x10000) if h >= 0x8000 else h
            _wreg(parts[0], val)
        elif base_m in ("ldr", "ldrb", "ldrh", "ldrsb", "ldrsh"):
            rd = parts[0]
            ea = _eval_ea(pc, ",".join(parts[1:]).strip())
            if base_m == "ldr":
                _wreg(rd, _read_u32(ea))
            elif base_m == "ldrb":
                _wreg(rd, _read_u8(ea))
            elif base_m == "ldrh":
                _wreg(rd, _read_u16(ea))
            elif base_m == "ldrsb":
                v = _read_u8(ea)
                _wreg(rd, (v - 0x100) if v >= 0x80 else v)
            else:
                v = _read_u16(ea)
                _wreg(rd, (v - 0x10000) if v >= 0x8000 else v)
        elif base_m in ("str", "strb", "strh"):
            rs = parts[0]
            ea = _eval_ea(pc, ",".join(parts[1:]).strip())
            if base_m == "str":
                _write_u32(ea, _rreg(rs))
            elif base_m == "strb":
                _write_u8(ea, _rreg(rs))
            else:
                _write_u16(ea, _rreg(rs))
        else:
            raise AssertionError(f"unsupported instruction in Controller::limit() at 0x{addr:x}: {raw}")
        pc = next_pc

    raise AssertionError("Controller::limit() did not return within Thumb-1 simulator step budget")


def _resolve_sketch_obj(elf_path: Path, sketch_obj: Path | None) -> Path | None:
    if sketch_obj is not None:
        return sketch_obj if sketch_obj.is_file() else None
    sketch_dir = elf_path.parent / "sketch"
    if elf_path.name.endswith(".elf"):
        cand = sketch_dir / f"{elf_path.name[:-4]}.cpp.o"
        if cand.is_file():
            return cand
    if sketch_dir.is_dir():
        matches = sorted(sketch_dir.glob("*.ino.cpp.o"))
        if len(matches) == 1:
            return matches[0]
    return None


def _assert_openrb_elf_wdt_isolation(cli: str, elf_path: Path, sketch_obj: Path | None = None) -> None:
    """Pillar B: Inspect BOTH the linked ARM Thumb-2 ELF (`firmware.ino.elf`) AND the compiled sketch object
    (`sketch/firmware.ino.cpp.o`, plus `sketch/src/controller.cpp.o` when present).

    Skips explicitly (never returns silently) if `arm-none-eabi-objdump`, `elf_path`, or `sketch_obj` is missing.
    Verifies:
      1. Whole-binary MMIO isolation across HPB0, HPB1 (PAC1/DSU/NVMCTRL/PORT/DMAC/USB/MTB/SBMATRIX),
         HPB2 (PAC2/EVSYS/SERCOM0..5/TCC/TC/ADC/AC/DAC/PTC/I2S), PORT_IOBUS, and Cortex-M0+ PPB/SCS;
      2. Forbidden core-API call isolation across all functions, static constructors, and `.data` pointers;
      3. Exact unmodified weak core hooks (`sysTickHook`, `yield`, `initVariant`, `resetExternalChip`, `main`,
         absent `arduino::serialEventRun()` / `TC5_Handler`, `USB_Handler`, `SERCOM2/4/5_Handler`, and all 27
         weak `Dummy_Handler` vectors) with ZERO definitions in `sketch_obj` or `src/*.o`;
      4. Sketch/controller object relocations, 1-byte-stride `.data*`/`.rodata*` word scans, indirect `blx`
         restriction, and float-aware Thumb-1 shifted-immediate / unary MMIO synthesis detection;
      5. Concrete Thumb-1 execution of compiled `setup()` through `Controller(bus, bool)` and `watchdog_begin()`
         proving `pinMode(MODE_PIN, INPUT_PULLUP)` -> `digitalRead(MODE_PIN)` + `delay(1)` -> `cap_ma_` across
         worn/exec/glitch pin sequences plus exact GCLK2/WDT->CONFIG/write-once WDT->CTRL (no ALWAYSON/WEN).
    """
    objdump = _find_arm_objdump(cli)
    if not objdump:
        pytest.skip("arm-none-eabi-objdump not found next to compiler.path or on PATH: OpenRB-150 ELF unchecked")
    if not elf_path.is_file():
        pytest.skip(f"OpenRB-150 ELF not found at {elf_path}: ELF isolation unchecked")
    resolved_obj = _resolve_sketch_obj(elf_path, sketch_obj)
    if resolved_obj is None:
        pytest.skip(f"OpenRB-150 sketch object not found alongside {elf_path}: sketch object isolation unchecked")
    ctrl_obj = resolved_obj.parent / "src" / "controller.cpp.o"
    if not ctrl_obj.is_file():
        pytest.skip(f"OpenRB-150 controller object not found at {ctrl_obj}: controller object isolation unchecked")

    # 1. Linked ELF disassembly, symbol table, and .data section scan.
    res = subprocess.run([objdump, "-d", "-C", str(elf_path)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
    fn_lines = _parse_objdump_disasm(res.stdout)
    elf_syms = _parse_objdump_symtab(objdump, elf_path)
    elf_sym_map: dict[str, tuple[int, str, str]] = {}
    for addr, flags, sec, _size, name in elf_syms:
        if flags[5] == "d":
            continue
        elf_sym_map[name] = (addr, flags, sec)

    mmio_refs: dict[str, dict[str, set[int]]] = {name: {} for name, *_ in _ELF_MMIO_RULES}
    bad_calls: list[str] = []
    bad_irq_fns: set[str] = set()

    for cur_fn, lines in fn_lines.items():
        base_fn = _strip_clone_suffix(cur_fn)
        for line in lines:
            body = line.split(":", 1)[1] if ":" in line else line
            for m_hex in _ELF_HEX_WORD_RE.finditer(body):
                val = int(m_hex.group(1), 16)
                for name, lo, hi, _ in _ELF_MMIO_RULES:
                    if lo <= val <= hi:
                        mmio_refs[name].setdefault(base_fn, set()).add(val)

            for m_br in _ELF_BRANCH_RE.finditer(body):
                tgt = m_br.group(1)
                if tgt == cur_fn:
                    continue
                for forbidden_tgt, allowed_callers in _ELF_ALLOWED_CALLERS.items():
                    if tgt == forbidden_tgt or tgt.startswith(forbidden_tgt + "("):
                        if cur_fn not in allowed_callers and base_fn not in allowed_callers:
                            bad_calls.append(f"{cur_fn} -> {tgt}")

            if _ELF_IRQ_MASK_RE.search(body) and cur_fn not in _ELF_ALLOWED_IRQ_MASK_FNS:
                bad_irq_fns.add(cur_fn)

    for name, _, _, allowed_fns in _ELF_MMIO_RULES:
        bad = {fn: sorted(hex(v) for v in vals) for fn, vals in mmio_refs[name].items() if fn not in allowed_fns}
        assert not bad, f"unexpected {name} MMIO references in compiled OpenRB-150 ELF: {bad}"

    assert not bad_calls, f"forbidden core/watchdog/clock calls in compiled OpenRB-150 ELF: {sorted(set(bad_calls))}"
    assert not bad_irq_fns, f"unexpected IRQ-masking/sleep instructions in compiled ELF: {sorted(bad_irq_fns)}"

    # Scan linked ELF .data at 4-byte alignment for forbidden MMIO pointers and forbidden core function pointers
    # (unaligned packed structs inside sketch/controller objects are scanned at 1-byte stride per-section below,
    # avoiding cross-symbol flash-address LSB collisions such as 0x00000000 followed by 0x00008e60 -> 0x60000000).
    elf_data_secs = _parse_objdump_sections(objdump, elf_path, ["-j", ".data"])
    elf_text_secs = _parse_objdump_sections(objdump, elf_path, ["-j", ".text"])
    data_mem: dict[int, int] = {}
    sram_data_mem: dict[int, int] = {}
    for _sec_name, (base_addr, raw_bytes) in elf_text_secs.items():
        for i, b in enumerate(raw_bytes):
            data_mem[base_addr + i] = b
    forbidden_fn_addrs: dict[int, str] = {}
    for sym_name in _ELF_ALLOWED_CALLERS:
        if sym_name in elf_sym_map:
            forbidden_fn_addrs[elf_sym_map[sym_name][0] & ~1] = sym_name
    for sec_name, (base_addr, raw_bytes) in elf_data_secs.items():
        for i, b in enumerate(raw_bytes):
            data_mem[base_addr + i] = b
            sram_data_mem[base_addr + i] = b
        for off in range(0, len(raw_bytes) - 3, 4):
            word = struct.unpack_from("<I", raw_bytes, off)[0]
            for name, lo, hi, _ in _ELF_MMIO_RULES:
                assert not (lo <= word <= hi), (
                    f"forbidden {name} MMIO address 0x{word:08x} found in ELF {sec_name}+0x{off:x}"
                )
            aligned = word & ~1
            if aligned in forbidden_fn_addrs:
                raise AssertionError(
                    f"forbidden function pointer {forbidden_fn_addrs[aligned]} (0x{word:08x}) found in ELF {sec_name}+0x{off:x}"
                )

    # Exact weak core hook, main.cpp lifecycle hook, & ALL 27 weak Dummy_Handler ISR verifications (CARBON-R48-1).
    assert "main" in elf_sym_map and "main" in fn_lines, "missing main in ELF"
    assert elf_sym_map["main"][1][1] == "w", f"main must remain weak core entry, got {elf_sym_map['main']}"
    main_asm = "\n".join(fn_lines["main"])
    for req_main_call in ("<init>", "<__libc_init_array>", "<initVariant>", "<setup>", "<loop>"):
        assert req_main_call in main_asm, f"main() missing expected core call {req_main_call}:\n{main_asm}"
    assert "serialEventRun" not in main_asm, f"main() unexpectedly branches to serialEventRun:\n{main_asm}"

    for bad_ev_sym in ("arduino::serialEventRun()", "arduino::serialEventRun", "serialEventRun"):
        assert bad_ev_sym not in fn_lines, f"forbidden {bad_ev_sym} defined in ELF"
        if bad_ev_sym in elf_sym_map:
            ev_addr, _ev_flags, ev_sec = elf_sym_map[bad_ev_sym]
            assert ev_addr == 0 and ev_sec == "*UND*", f"forbidden {bad_ev_sym} resolved in ELF: {elf_sym_map[bad_ev_sym]}"
    for fn_name in fn_lines:
        assert "serialEventRun" not in fn_name, f"forbidden serialEventRun function in ELF: {fn_name}"

    for stub_hook in ("yield", "initVariant", "resetExternalChip"):
        assert stub_hook in elf_sym_map and stub_hook in fn_lines, f"missing {stub_hook} in ELF"
        assert elf_sym_map[stub_hook][1][1] == "w", f"{stub_hook} must remain weak, got {elf_sym_map[stub_hook]}"
        assert _norm_inst_seq(fn_lines[stub_hook]) == ["bx lr"], (
            f"{stub_hook} overridden (must be exact core stub `bx lr`):\n" + "\n".join(fn_lines[stub_hook])
        )

    assert "sysTickHook" in elf_sym_map and "sysTickHook" in fn_lines, "missing sysTickHook in ELF"
    st_addr, st_flags, _ = elf_sym_map["sysTickHook"]
    assert st_flags[1] == "w", f"sysTickHook must remain weak (W), got flags {st_flags!r}"
    if "__false" in elf_sym_map:
        assert st_addr == elf_sym_map["__false"][0], f"sysTickHook (0x{st_addr:x}) != __false (0x{elf_sym_map['__false'][0]:x})"
    assert _norm_inst_seq(fn_lines["sysTickHook"]) == ["movs r0, #0", "bx lr"], (
        f"sysTickHook overridden (must be exact core stub `movs r0, #0; bx lr`):\n" + "\n".join(fn_lines["sysTickHook"])
    )

    systick_asm = "\n".join(fn_lines.get("SysTick_Handler", ()))
    assert "<sysTickHook>" in systick_asm and "<SysTick_DefaultHandler>" in systick_asm, (
        f"SysTick_Handler missing core hook/default calls:\n{systick_asm}"
    )

    for hook in ("pendSVHook", "svcHook"):
        if hook in elf_sym_map:
            assert elf_sym_map[hook][1][1] == "w", f"{hook} must remain weak"
            if hook in fn_lines:
                h_addr = elf_sym_map[hook][0]
                h_seq = _norm_inst_seq(fn_lines[hook])
                assert len(h_seq) == 1 and re.match(rf"^b(?:\.n|\.w)?\s+{h_addr:x}(?:\s+<[^>]+>)?$", h_seq[0]), (
                    f"{hook} overridden:\n" + "\n".join(fn_lines[hook])
                )

    assert "USB_Handler" in elf_sym_map and elf_sym_map["USB_Handler"][1][1] == "w", (
        f"USB_Handler must remain weak core handler, got {elf_sym_map.get('USB_Handler')}"
    )
    assert "TC5_Handler" not in fn_lines, "TC5_Handler unexpectedly defined in ELF"
    if "TC5_Handler" in elf_sym_map:
        tc5_addr, _tc5_flags, tc5_sec = elf_sym_map["TC5_Handler"]
        assert tc5_addr == 0 and tc5_sec == "*UND*", f"TC5_Handler overridden in ELF: {elf_sym_map['TC5_Handler']}"
    for sercom_isr in ("SERCOM2_Handler", "SERCOM4_Handler", "SERCOM5_Handler"):
        assert sercom_isr in fn_lines and "<Uart::IrqHandler()>" in "\n".join(fn_lines[sercom_isr]), (
            f"{sercom_isr} unexpectedly modified in ELF"
        )

    assert "Dummy_Handler" in elf_sym_map and "Dummy_Handler" in fn_lines, "missing Dummy_Handler in ELF"
    dummy_addr = elf_sym_map["Dummy_Handler"][0]
    dummy_seq = _norm_inst_seq(fn_lines["Dummy_Handler"])
    assert len(dummy_seq) == 1 and re.match(rf"^b(?:\.n|\.w)?\s+{dummy_addr:x}(?:\s+<[^>]+>)?$", dummy_seq[0]), (
        f"Dummy_Handler overridden:\n" + "\n".join(fn_lines["Dummy_Handler"])
    )
    assert len(_WEAK_DUMMY_HANDLERS) == 27
    for isr in _WEAK_DUMMY_HANDLERS:
        assert isr in elf_sym_map, f"missing weak vector {isr} in ELF symbol table"
        isr_addr, isr_flags, _ = elf_sym_map[isr]
        assert isr_flags[1] == "w" and isr_addr == dummy_addr, (
            f"{isr} overridden (addr=0x{isr_addr:x}, flags={isr_flags!r}, Dummy_Handler=0x{dummy_addr:x})"
        )

    # 2. Compiled sketch & controller object (`firmware.ino.cpp.o`, `src/controller.cpp.o`, and any other src/*.o).
    src_objs = sorted((resolved_obj.parent / "src").rglob("*.o"))
    assert ctrl_obj in src_objs, f"expected {ctrl_obj} in {src_objs}"
    obj_paths = [resolved_obj, *src_objs]
    sketch_init_fns: list[str] = []
    sketch_obj_fn_names: set[str] = set()
    ctrl_obj_fn_names: set[str] = set()
    unexpected_data_bss: list[str] = []

    for obj_path in obj_paths:
        is_sketch_obj = obj_path == resolved_obj
        is_ctrl_obj = obj_path == ctrl_obj
        obj_syms = _parse_objdump_symtab(objdump, obj_path)
        for _addr, flags, sec, _size, sym_name in obj_syms:
            if flags[5] == "d" or sec in ("*UND*", "*ABS*"):
                continue
            sym_base = re.sub(r"\(.*\)$", "", sym_name)
            assert sym_name not in _FORBIDDEN_SKETCH_DEFINED_SYMBOLS and sym_base not in _FORBIDDEN_SKETCH_DEFINED_SYMBOLS, (
                f"{obj_path.name} defines forbidden core/hook symbol {sym_name!r} in section {sec}"
            )
            is_obj_sym = flags[6] == "O"
            in_data_sec = sec == ".data" or sec.startswith(".data.")
            in_bss_sec = sec == ".bss" or sec.startswith(".bss.") or sec == "*COM*"
            if is_obj_sym and (in_data_sec or in_bss_sec):
                if is_ctrl_obj:
                    if sym_name not in _CONTROLLER_ALLOWED_DATA_BSS_SYMS:
                        unexpected_data_bss.append(f"{obj_path.name}: {sec} {sym_name!r}")
                elif is_sketch_obj:
                    if in_data_sec or sym_name not in _SKETCH_ALLOWED_BSS_SYMS:
                        unexpected_data_bss.append(f"{obj_path.name}: {sec} {sym_name!r}")
                else:
                    unexpected_data_bss.append(f"{obj_path.name}: {sec} {sym_name!r}")

        # Relocations across ALL non-debug sections (.text.*, .data.*, .rodata.*, .init_array*, .preinit_array*).
        rel_res = subprocess.run([objdump, "-r", "-C", str(obj_path)], capture_output=True, text=True, timeout=120)
        assert rel_res.returncode == 0, rel_res.stderr[-2000:]
        cur_rel_sec: str | None = None
        obj_init_relocs: list[tuple[str, str]] = []
        for line in rel_res.stdout.splitlines():
            m_rs = re.match(r"^RELOCATION RECORDS FOR \[(.+)\]:$", line)
            if m_rs:
                cur_rel_sec = m_rs.group(1)
                if cur_rel_sec.startswith(".preinit_array"):
                    raise AssertionError(f"{obj_path.name} defines forbidden section {cur_rel_sec}")
                if not is_sketch_obj and cur_rel_sec.startswith(".init_array"):
                    raise AssertionError(f"{obj_path.name} defines forbidden static-initializer section {cur_rel_sec}")
                continue
            if cur_rel_sec is None or ".debug" in cur_rel_sec or cur_rel_sec.startswith(".ARM"):
                continue
            m_rec = re.match(r"^[0-9a-fA-F]+\s+\S+\s+(.+)$", line.strip())
            if not m_rec:
                continue
            tgt = m_rec.group(1).strip()
            tgt_base = re.sub(r"[+-]0x[0-9a-fA-F]+$", "", tgt)
            if cur_rel_sec.startswith(".init_array"):
                obj_init_relocs.append((cur_rel_sec, tgt_base))
            for forbidden in _FORBIDDEN_SKETCH_RELOC_TARGETS:
                assert tgt_base != forbidden and not tgt_base.startswith(forbidden + "("), (
                    f"{obj_path.name} section {cur_rel_sec} has forbidden relocation to {tgt!r}"
                )
            if tgt_base == "delay":
                assert cur_rel_sec in (".text.setup", ".text._ZL16execution_jumperv"), (
                    f"{obj_path.name} references delay() from unexpected section {cur_rel_sec}"
                )
            if tgt_base == "watchdog_feed()":
                assert cur_rel_sec in (".text.loop", ".text._ZN6DxlBus12pet_watchdogEv"), (
                    f"{obj_path.name} references watchdog_feed() from unexpected section {cur_rel_sec}"
                )

        # Scan all .data* and non-JOINTS/string/vtable .rodata* sections at 1-byte stride (catches packed pointers),
        # and verify .init_array*/.preinit_array* isolation (CARBON-R49-2).
        obj_secs = _parse_objdump_sections(objdump, obj_path, [])
        init_array_total_bytes = 0
        for sec_name, (_base, raw_bytes) in obj_secs.items():
            if sec_name.startswith(".preinit_array"):
                raise AssertionError(f"{obj_path.name} defines forbidden section {sec_name}")
            if sec_name.startswith(".init_array"):
                if not is_sketch_obj:
                    raise AssertionError(f"{obj_path.name} defines forbidden static-initializer section {sec_name}")
                init_array_total_bytes += len(raw_bytes)
            is_data = sec_name == ".data" or sec_name.startswith(".data.")
            is_rodata = sec_name == ".rodata" or sec_name.startswith(".rodata.")
            if not (is_data or is_rodata):
                continue
            if sec_name.startswith((".rodata._ZL6JOINTS", ".rodata.str", ".rodata._ZTV")):
                continue
            for off in range(0, len(raw_bytes) - 3, 1):
                word = struct.unpack_from("<I", raw_bytes, off)[0]
                assert not _is_mmio_addr(word), (
                    f"{obj_path.name} section {sec_name}+0x{off:x} contains forbidden MMIO address 0x{word:08x}"
                )

        if is_sketch_obj:
            assert init_array_total_bytes == 4 * len(obj_init_relocs), (
                f"{obj_path.name} .init_array byte size ({init_array_total_bytes}) does not match "
                f"relocation count ({len(obj_init_relocs)}): {obj_init_relocs}"
            )
            assert len(obj_init_relocs) <= 1, (
                f"{obj_path.name} has unexpected extra .init_array constructors: {obj_init_relocs}"
            )
            for init_sec, init_tgt in obj_init_relocs:
                assert init_tgt.startswith("_GLOBAL__sub_I_"), (
                    f"{obj_path.name} section {init_sec} has forbidden .init_array constructor {init_tgt!r}"
                )
                sketch_init_fns.append(init_tgt)

        # Object disassembly: restrict indirect `blx rN` and detect shifted-immediate / unary / unauthorized MMIO
        # across EVERY compiled sketch and controller object (`firmware.ino.cpp.o`, `controller.cpp.o`, etc.).
        allowed_blx = (
            _SKETCH_ALLOWED_BLX_PREFIXES
            if is_sketch_obj
            else (_CONTROLLER_ALLOWED_BLX_PREFIXES if is_ctrl_obj else ())
        )
        double_hi_map = _CONTROLLER_ALLOWED_DOUBLE_HI_WORDS if is_ctrl_obj else {}

        obj_dis = subprocess.run([objdump, "-d", "-C", str(obj_path)], capture_output=True, text=True, timeout=120)
        assert obj_dis.returncode == 0, obj_dis.stderr[-2000:]
        obj_fn_lines = _parse_objdump_disasm(obj_dis.stdout)
        if is_sketch_obj:
            sketch_obj_fn_names.update(obj_fn_lines)
        elif is_ctrl_obj:
            ctrl_obj_fn_names.update(obj_fn_lines)
        bad_blx: list[str] = []
        mmio_synth_violations: list[str] = []
        for fn_name, lines in obj_fn_lines.items():
            base_fn = _strip_clone_suffix(fn_name)
            if not base_fn.startswith(allowed_blx):
                for line in lines:
                    body = line.split(":", 1)[1] if ":" in line else line
                    if _ELF_IND_BLX_RE.search(body):
                        bad_blx.append(f"{fn_name}: {line.strip()}")
            mmio_synth_violations.extend(
                _check_sketch_shifted_mmio(
                    fn_name,
                    lines,
                    allow_sketch_mmio=is_sketch_obj,
                    allowed_double_hi=double_hi_map.get(base_fn, frozenset()),
                )
            )
            if fn_name in fn_lines:
                mmio_synth_violations.extend(
                    _check_sketch_shifted_mmio(
                        fn_name,
                        fn_lines[fn_name],
                        allow_sketch_mmio=is_sketch_obj,
                        allowed_double_hi=double_hi_map.get(base_fn, frozenset()),
                        data_mem=sram_data_mem,
                    )
                )

        assert not bad_blx, f"unexpected indirect `blx` calls in {obj_path.name}:\n" + "\n".join(bad_blx)
        assert not mmio_synth_violations, (
            f"unauthorized/shifted-immediate MMIO synthesis in {obj_path.name}:\n" + "\n".join(mmio_synth_violations)
        )

    # 3. Positive compiled WDT, setup(), mode-jumper control-flow, and loop() checks on linked ELF.
    wdt_refs = mmio_refs["WDT"]
    gclk_refs = mmio_refs["GCLK"]
    assert "watchdog_feed()" in wdt_refs and 0x40001000 in wdt_refs["watchdog_feed()"], wdt_refs
    feed_asm = "\n".join(fn_lines.get("watchdog_feed()", ()))
    assert re.search(r"\bstrb\s+r\d+,\s*\[r\d+,\s*#8\]", feed_asm), f"watchdog_feed() missing WDT->CLEAR store:\n{feed_asm}"
    assert not re.search(r"\bstr[bh]?\s+r\d+,\s*\[r\d+,\s*#[01]\]", feed_asm), (
        f"watchdog_feed() unexpectedly writes WDT->CTRL/CONFIG:\n{feed_asm}"
    )
    assert any(0x40001000 in wdt_refs.get(fn, ()) for fn in ("setup", "watchdog_begin()")), wdt_refs
    assert any(0x40000C00 in gclk_refs.get(fn, ()) for fn in ("setup", "watchdog_begin()")), gclk_refs

    # Concrete Thumb-1 execution of compiled sketch `_GLOBAL__sub_I_*` static initializers -> `setup()` through
    # `Controller::Controller(Bus&, bool)` AND `watchdog_begin()` across worn / execution / glitch pin sequences
    # (verifying passed execution_mode, stored cap_ma_, exact GCLK2 configuration, WDT->CONFIG=PER_512 before
    # WDT->CTRL=ENABLE, zero WDT_CTRL_ALWAYSON/WEN writes, and zero forbidden GCLK/WDT offsets; OPUS-R48-1, CARBON-R49-2).
    init_tuple = tuple(sketch_init_fns)
    sim_worn = _simulate_setup_mode_jumper(
        fn_lines, data_mem, [1, 1, 1, 1, 1], init_fns=init_tuple, extra_fns=sketch_obj_fn_names
    )
    sim_exec = _simulate_setup_mode_jumper(
        fn_lines, data_mem, [0, 0, 0, 0, 0], init_fns=init_tuple, extra_fns=sketch_obj_fn_names
    )
    sim_glitch = _simulate_setup_mode_jumper(
        fn_lines, data_mem, [0, 0, 1, 0, 0], init_fns=init_tuple, extra_fns=sketch_obj_fn_names
    )

    for tag, sim_res, want_exec, want_cap in (
        ("worn", sim_worn, 0, P.WORN_CURRENT_CAP_MA),
        ("exec", sim_exec, 1, P.EXEC_CURRENT_CAP_MA),
        ("glitch", sim_glitch, 0, P.WORN_CURRENT_CAP_MA),
    ):
        evs = sim_res["events"]
        assert sim_res["execution_mode"] == want_exec, (
            f"compiled setup() passed execution_mode={sim_res['execution_mode']} (want {want_exec}) for {tag} pin sequence; events={evs}"
        )
        assert sim_res["stored_execution"] == want_exec, (
            f"compiled Controller::Controller stored execution_={sim_res['stored_execution']} (want {want_exec}) for {tag}"
        )
        assert sim_res["cap_ma"] == want_cap, (
            f"compiled Controller::Controller stored cap_ma={sim_res['cap_ma']} (want {want_cap}) for {tag}"
        )
        pm_idx = [i for i, e in enumerate(evs) if e == ("pinMode", 2, 2)]
        dr_idx = [i for i, e in enumerate(evs) if e == ("digitalRead", 2)]
        uart_idx = [i for i, e in enumerate(evs) if e == ("Uart::begin", 1_000_000)]
        assert pm_idx and dr_idx and pm_idx[0] < dr_idx[0], f"{tag}: pinMode(MODE_PIN, INPUT_PULLUP) must precede digitalRead(MODE_PIN): {evs}"
        assert uart_idx, f"{tag}: Uart::begin(1000000) missing before Controller::Controller: {evs}"
        assert sim_res["gclk_writes"] == [
            (0x40000C08, 0x00000402),  # GENDIV: ID(2) | DIV(4)
            (0x40000C04, 0x00110302),  # GENCTRL: ID(2) | GENEN | SRC_OSCULP32K | DIVSEL
            (0x40000C02, 0x00004203),  # CLKCTRL: ID_WDT | CLKEN | GEN_GCLK2
        ], f"{tag}: unexpected compiled GCLK2 writes in setup(): {sim_res['gclk_writes']}"
        assert sim_res["wdt_config_blocked"] == 0, (
            f"{tag}: compiled setup() wrote WDT->CONFIG while WDT->CTRL.ENABLE/ALWAYSON was active: {evs}"
        )
        assert sim_res["wdt_config"] == 0x06 and sim_res["wdt_config_writes"] == [0x06], (
            f"{tag}: compiled setup() must write WDT->CONFIG=PER_512 (0x06) once, got {sim_res['wdt_config_writes']}"
        )
        assert sim_res["wdt_alwayson_writes"] == 0 and sim_res["wdt_ctrl"] == 0x02 and sim_res["wdt_ctrl_writes"] == [0x02], (
            f"{tag}: compiled setup() WDT->CTRL writes must be exactly [0x02] (no ALWAYSON/WEN), "
            f"got writes={sim_res['wdt_ctrl_writes']} latched=0x{sim_res['wdt_ctrl']:02x} alwayson={sim_res['wdt_alwayson_writes']}"
        )
        begin_idx = [i for i, e in enumerate(evs) if e == ("call", "glove1::Controller::begin(unsigned long)")]
        cfg_idx = [i for i, e in enumerate(evs) if e == ("WDT_CONFIG", 0x06)]
        ctrl_idx = [i for i, e in enumerate(evs) if e == ("WDT_CTRL", 0x02)]
        assert begin_idx and cfg_idx and ctrl_idx and begin_idx[0] < cfg_idx[0] < ctrl_idx[0], (
            f"{tag}: setup() must execute Controller::begin() -> WDT->CONFIG -> WDT->CTRL in order: {evs}"
        )

    exec_reads = [e for e in sim_exec["events"] if e == ("digitalRead", 2)]
    exec_delays = [e for e in sim_exec["events"] if e == ("delay", 1)]
    glitch_reads = [e for e in sim_glitch["events"] if e == ("digitalRead", 2)]
    glitch_delays = [e for e in sim_glitch["events"] if e == ("delay", 1)]
    assert len(exec_reads) == 5 and len(exec_delays) >= 4, f"exec mode needs 5 MODE_PIN reads + delay(1): {sim_exec['events']}"
    assert len(glitch_reads) == 3 and len(glitch_delays) >= 2, f"glitch mode needs 3 reads + >=2 delay(1): {sim_glitch['events']}"

    # Concrete Thumb-1 execution of compiled `glove1::Controller::limit(int, double, double) const` on BOTH
    # constructed `worn` (155 mA) and `exec` (318 mA) Controller objects (OPUS-R50-4, CARBON-R50-3).
    j0 = P.JOINTS[0]
    for tag, sim_res, want_cap in (
        ("worn", sim_worn, float(P.WORN_CURRENT_CAP_MA)),
        ("exec", sim_exec, float(P.EXEC_CURRENT_CAP_MA)),
    ):
        this_ptr = sim_res["ctor_this"]
        post_mem = sim_res["mem"]
        assert isinstance(this_ptr, int) and isinstance(post_mem, dict)
        for want_val in (-1000.0, -(want_cap + 1.0), -want_cap, -50.0, 0.0, 50.0, want_cap, want_cap + 1.0, 1000.0):
            got = _simulate_controller_limit(
                fn_lines, post_mem, this_ptr, 0, want_val, 0.0, extra_fns=ctrl_obj_fn_names
            )
            exp = max(-want_cap, min(want_cap, want_val))
            assert got == exp, (
                f"compiled Controller::limit(0, {want_val}, 0.0) returned {got} (want {exp}) for {tag}"
            )
        # Strict outward zeroing at joint limits and fail-closed OOB / NaN behavior.
        assert _simulate_controller_limit(fn_lines, post_mem, this_ptr, 0, 100.0, j0.hi, extra_fns=ctrl_obj_fn_names) == 0.0
        assert _simulate_controller_limit(fn_lines, post_mem, this_ptr, 0, -100.0, j0.hi, extra_fns=ctrl_obj_fn_names) == -100.0
        assert _simulate_controller_limit(fn_lines, post_mem, this_ptr, 0, -100.0, j0.lo, extra_fns=ctrl_obj_fn_names) == 0.0
        assert _simulate_controller_limit(fn_lines, post_mem, this_ptr, 0, 100.0, j0.lo, extra_fns=ctrl_obj_fn_names) == 100.0
        assert _simulate_controller_limit(fn_lines, post_mem, this_ptr, -1, 100.0, 0.0, extra_fns=ctrl_obj_fn_names) == 0.0
        assert _simulate_controller_limit(fn_lines, post_mem, this_ptr, len(P.JOINTS), 100.0, 0.0, extra_fns=ctrl_obj_fn_names) == 0.0
        assert _simulate_controller_limit(fn_lines, post_mem, this_ptr, 0, float("nan"), 0.0, extra_fns=ctrl_obj_fn_names) == 0.0
        assert _simulate_controller_limit(fn_lines, post_mem, this_ptr, 0, 100.0, float("nan"), extra_fns=ctrl_obj_fn_names) == 0.0

    # Exact `.data`/`.bss` symbol allowlist on controller.cpp.o and firmware.ino.cpp.o (CARBON-R50-3).
    assert not unexpected_data_bss, f"unexpected .data/.bss object symbols in compiled objects: {unexpected_data_bss}"

    setup_asm = "\n".join(fn_lines.get("setup", ()))
    loop_asm = "\n".join(fn_lines.get("loop", ()))
    assert "<glove1::Controller::begin(unsigned long)>" in setup_asm, "compiled setup() missing Controller::begin()"
    assert "<watchdog_feed()>" in loop_asm or 0x40001000 in wdt_refs.get("loop", ()), "compiled loop() missing watchdog_feed()"
    assert "<glove1::Controller::tick(unsigned long)>" in loop_asm, "compiled loop() missing Controller::tick()"


def test_controller_double_hi_word_exemption_is_pinned():
    """OPUS-R47-1: Pin the exact 7 IEEE-754 double high words exempted in controller.cpp.o so the exemption
    cannot grow silently, and prove dereferencing even an exempted double word as a pointer is rejected."""
    expected_doubles = {
        "glove1::(anonymous namespace)::put_fixed2(char*&, char*, double)": (2.0e7, 100.0),
        "glove1::Controller::tick(unsigned long)": (1000.0, 360.0, 30.0),
        "glove1::Controller::handle(char const*, unsigned long, char*, unsigned int)": (10.0, 1.0e6),
    }
    expected_hi = {
        fn: frozenset(struct.unpack("<II", struct.pack("<d", val))[1] for val in vals)
        for fn, vals in expected_doubles.items()
    }
    assert _CONTROLLER_ALLOWED_DOUBLE_HI_WORDS == expected_hi
    assert sum(len(s) for s in _CONTROLLER_ALLOWED_DOUBLE_HI_WORDS.values()) == 7

    # Even an exempted double high word (0x408f4000 == 1000.0) must be rejected if dereferenced as a pointer.
    fn_name = "glove1::Controller::tick(unsigned long)"
    fake_asm = [
        "   0: 4b01 ldr r3, [pc, #4] ; (8)",
        "   2: 2200 movs r2, #0",
        "   4: 701a strb r2, [r3, #0]",
        "   6: 4770 bx lr",
        "   8: 408f4000 .word 0x408f4000",
    ]
    hits = _check_sketch_shifted_mmio(
        fn_name,
        fake_asm,
        allow_sketch_mmio=False,
        allowed_double_hi=_CONTROLLER_ALLOWED_DOUBLE_HI_WORDS[fn_name],
    )
    assert any("unauthorized MMIO memory access 0x408f4000" in h for h in hits), hits


def test_elf_isolation_skips_when_objdump_or_elf_missing(tmp_path: Path, monkeypatch):
    """OPUS-R45-1 / NEON-R45-1 / CARBON-R45-1 / CARBON-R47-1: _assert_openrb_elf_wdt_isolation must raise
    pytest.skip.Exception (NEVER silently return None) when arm-none-eabi-objdump, firmware.ino.elf,
    sketch/firmware.ino.cpp.o, or sketch/src/controller.cpp.o is absent."""
    fake_elf = tmp_path / "firmware.ino.elf"
    fake_elf.write_bytes(b"")
    monkeypatch.setattr(sys.modules[__name__], "_find_arm_objdump", lambda _cli: None)
    with pytest.raises(pytest.skip.Exception):
        _assert_openrb_elf_wdt_isolation("arduino-cli", fake_elf)

    monkeypatch.setattr(sys.modules[__name__], "_find_arm_objdump", lambda _cli: "/usr/bin/true")
    with pytest.raises(pytest.skip.Exception):
        _assert_openrb_elf_wdt_isolation("arduino-cli", tmp_path / "missing.elf")

    with pytest.raises(pytest.skip.Exception):
        _assert_openrb_elf_wdt_isolation("arduino-cli", fake_elf)

    # Sketch object present, but sketch/src/controller.cpp.o missing -> must skip (not silently omit controller.cpp.o).
    fake_sketch = tmp_path / "sketch" / "firmware.ino.cpp.o"
    fake_sketch.parent.mkdir(parents=True)
    fake_sketch.write_bytes(b"")
    with pytest.raises(pytest.skip.Exception, match="controller object"):
        _assert_openrb_elf_wdt_isolation("arduino-cli", fake_elf, fake_sketch)


def test_pillar_b_tables_cover_installed_openrb_core_and_cmsis():
    """CARBON-R48-1 & CARBON-R48-2: Cross-check Pillar B's weak-hook/ISR and SAMD21 MMIO isolation tables
    directly against the installed OpenRB-150 core headers/startup sources and CMSIS-Atmel samd21g18a.h so
    no weak symbol or SAMD21 peripheral base address can be omitted."""
    cli = shutil.which("arduino-cli")
    if not cli:
        pytest.skip("arduino-cli not installed")
    cores = subprocess.run([cli, "core", "list"], capture_output=True, text=True, timeout=120).stdout
    if "OpenRB-150" not in cores:
        pytest.skip("arduino-cli OpenRB-150 board package not installed")
    core_dir, variant_dir, samd21_hdr = _find_openrb_core_and_cmsis_paths(cli)
    if core_dir is None or variant_dir is None or samd21_hdr is None:
        pytest.skip("OpenRB-150 core or CMSIS-Atmel samd21g18a.h not found via arduino-cli properties")

    # 1. Verify EVERY weak function declared/defined across OpenRB-150 cores/arduino/ is covered by Pillar B.
    weak_fn_re = re.compile(
        r"(?:__attribute__\s*\(\([^)]*\bweak\b[^)]*\)\)\s*(?:[\w:]+\s+)+(\w+)\s*\("
        r"|(?:[\w:]+\s+)+(\w+)\s*\([^;{}]*\)\s*__attribute__\s*\(\([^)]*\bweak\b[^)]*\)\))"
    )
    discovered_weak: set[str] = set()
    for path in sorted(core_dir.rglob("*")):
        if not path.is_file() or path.suffix not in {".c", ".cpp", ".h", ".hpp"}:
            continue
        txt = _strip_cpp_comments(path.read_text(errors="replace"))
        for m in weak_fn_re.finditer(txt):
            fn = m.group(1) or m.group(2)
            if fn:
                discovered_weak.add(fn)
    assert {"initVariant", "serialEventRun", "resetExternalChip", "yield", "sysTickHook", "main", "USB_Handler"} <= discovered_weak
    missing_weak = sorted(discovered_weak - _FORBIDDEN_SKETCH_DEFINED_SYMBOLS)
    assert not missing_weak, f"OpenRB-150 weak symbols missing from _FORBIDDEN_SKETCH_DEFINED_SYMBOLS: {missing_weak}"

    # Verify exact 27 weak Dummy_Handler vectors in cortex_handlers.c (minus variant.cpp SERCOM2/4/5 definitions).
    cortex_txt = _strip_cpp_comments((core_dir / "cortex_handlers.c").read_text())
    dummy_aliases = set(
        re.findall(r"\bvoid\s+(\w+)\s*\([^)]*\)\s*__attribute__\s*\(\([^)]*alias\s*\(\s*\"Dummy_Handler\"\s*\)", cortex_txt)
    )
    variant_txt = _strip_cpp_comments((variant_dir / "variant.cpp").read_text())
    variant_isrs = set(re.findall(r"\bvoid\s+(\w+_Handler)\s*\(\s*\)", variant_txt))
    expected_dummy = dummy_aliases - variant_isrs
    assert len(expected_dummy) == 27, f"expected 27 weak Dummy_Handler vectors, got {sorted(expected_dummy)}"
    assert set(_WEAK_DUMMY_HANDLERS) == expected_dummy, (
        f"_WEAK_DUMMY_HANDLERS mismatch vs installed cortex_handlers.c: "
        f"missing={sorted(expected_dummy - set(_WEAK_DUMMY_HANDLERS))} "
        f"extra={sorted(set(_WEAK_DUMMY_HANDLERS) - expected_dummy)}"
    )

    # 2. Verify EVERY SAMD21G18A peripheral pointer base in CMSIS-Atmel samd21g18a.h is covered by BOTH
    #    _is_mmio_addr() and _ELF_MMIO_RULES (including HPB1 PORT/NVMCTRL, HPB2 SERCOM2, and PORT_IOBUS).
    hdr_txt = _strip_cpp_comments(samd21_hdr.read_text())
    periphs = re.findall(r"#\s*define\s+(\w+)\s+\(\(\s*\w+\s*\*\s*\)\s*0x([0-9A-Fa-f]+)UL\s*\)", hdr_txt)
    periph_map = {name: int(addr_hex, 16) for name, addr_hex in periphs}
    assert len(periph_map) >= 30, f"unexpectedly few peripherals parsed from {samd21_hdr.name}: {sorted(periph_map)}"
    for required in ("WDT", "GCLK", "PM", "SYSCTRL", "NVMCTRL", "PORT", "USB", "SERCOM2", "PORT_IOBUS"):
        assert required in periph_map, f"missing {required} in {samd21_hdr.name}"
    for name, base in sorted(periph_map.items()):
        assert _is_mmio_addr(base), f"SAMD21 peripheral {name} (0x{base:08x}) omitted from _is_mmio_addr()"
        assert any(lo <= base <= hi for _, lo, hi, _ in _ELF_MMIO_RULES), (
            f"SAMD21 peripheral {name} (0x{base:08x}) omitted from _ELF_MMIO_RULES"
        )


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
    sketch_obj = build_dir / "sketch" / "firmware.ino.cpp.o"
    ctrl_obj = build_dir / "sketch" / "src" / "controller.cpp.o"
    assert sketch_obj.is_file(), f"missing compiled sketch object {sketch_obj}"
    assert ctrl_obj.is_file(), f"missing compiled controller object {ctrl_obj}"
    _assert_openrb_elf_wdt_isolation(cli, build_dir / "firmware.ino.elf", sketch_obj)


_ELF_ARM_MUTANTS: list[tuple[str, str, object, str]] = [
    ("ELF_M01_SystemInit_in_DxlBus", "firmware.ino",
     lambda s: _insert_after_once(s, "  bool read_state(int32_t *position, int16_t *current_ma) override {\n",
                                  "    if (read_us_ > 0) SystemInit();\n"),
     r"forbidden.*SystemInit"),
    ("ELF_M02_SysTick_Config_and_NVIC_DisableIRQ", "firmware.ino",
     lambda s: _insert_after_once(s, "  bool read_state(int32_t *position, int16_t *current_ma) override {\n",
                                  "    if (read_us_ > 0) { SysTick_Config(0xFFFFFFUL); NVIC_DisableIRQ(USB_IRQn); }\n"),
     r"SCS/NVIC/SysTick|SysTick_Config|NVIC_DisableIRQ"),
    ("ELF_M03_UsbTxSink_ctor_USB_SetHandler", "firmware.ino",
     lambda s: _insert_after_once(s, "class UsbTxSink {\n public:\n",
                                  "  static void drop_usb() {}\n  UsbTxSink() { USB_SetHandler(drop_usb); }\n"),
     r"USB_SetHandler"),
    ("ELF_M04_serial_tx_digitalRead_shadow", "src/serial_tx.hpp",
     lambda s: _insert_after_once(s, '#include "../config.h"\n', "\nstatic inline int digitalRead(int) { return 0; }\n"),
     r"execution_mode|pinMode|digitalRead"),
    ("ELF_M05_sysTickHook_return_1", "firmware.ino",
     lambda s: s + '\nextern "C" int sysTickHook(void) { return 1; }\n',
     r"sysTickHook"),
    ("ELF_M06_sysTickHook_watchdog_started", "firmware.ino",
     lambda s: s + '\nextern "C" int sysTickHook(void) { return watchdog_started ? 1 : 0; }\n',
     r"sysTickHook"),
    ("ELF_M07_sysTickHook_blx_wdt_feed", "firmware.ino",
     lambda s: s + '\nstatic glove1::Bus *volatile g_wdt_bus = &bus;\n'
                   'extern "C" int sysTickHook(void) { g_wdt_bus->pet_watchdog(); return 0; }\n',
     r"sysTickHook"),
    ("ELF_M08_yield_override_hang", "firmware.ino",
     lambda s: s + '\nextern "C" void yield(void) { for (;;) {} }\n',
     r"yield"),
    ("ELF_M09_USB_Handler_override", "firmware.ino",
     lambda s: s + '\nextern "C" void USB_Handler(void) {}\n',
     r"USB_Handler"),
    ("ELF_M10_extern_dotdata_wdt_ptr", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "static uint32_t next_tick_ms;\n",
         "volatile uint8_t *wdt_ctrl_p = (volatile uint8_t *)0x40001000u;\n",
     ).replace("void loop() {\n  watchdog_feed();\n", "void loop() {\n  watchdog_feed();\n  if (next_tick_ms == 0x12345678u) *wdt_ctrl_p = 0;\n", 1),
     r"\.data.*0x40001000|\bWDT\b"),
    ("ELF_M11_extern_dotdata_SystemInit_ptr", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "static uint32_t next_tick_ms;\n",
         "void (*sys_reset_clk)(void) = SystemInit;\n",
     ).replace("void loop() {\n  watchdog_feed();\n", "void loop() {\n  watchdog_feed();\n  if (next_tick_ms == 0x12345678u) sys_reset_clk();\n", 1),
     r"SystemInit"),
    ("ELF_M12_pac0_runtime_offset_wdt", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "void loop() {\n  watchdog_feed();\n",
         "  if (next_tick_ms == 0x12345678u) { volatile uint32_t off = 0x1000u; ((volatile uint8_t *)0x40000000u)[off] = 0; }\n",
     ),
     r"PAC0|0x40000000"),
    ("ELF_M13_usb_runtime_neg_offset_wdt", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "void loop() {\n  watchdog_feed();\n",
         "  if (next_tick_ms == 0x12345678u) { volatile int32_t neg = -0x01004000; ((volatile uint8_t *)&USB->DEVICE.CTRLA.reg)[neg] = 0; }\n",
     ),
     r"USB|0x41005000"),
    ("ELF_M14_shifted_imm_thumb1_wdt", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "void loop() {\n  watchdog_feed();\n",
         "  if (next_tick_ms == 0x12345678u) { volatile uint32_t b = 1u << 30; ((volatile uint8_t *)b)[1u << 12] = 0; }\n",
     ),
     r"(?s)shifted-immediate MMIO synthesis.*0x4000"),
    ("ELF_M15_arm_ifdef_force_exec_mode", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  static glove1::Controller the_controller(bus, execution_jumper());\n",
         "#ifdef __arm__\n  volatile bool sink_jmp = execution_jumper(); (void)sink_jmp;\n"
         "  static glove1::Controller the_controller(bus, true);\n#else\n"
         "  static glove1::Controller the_controller(bus, execution_jumper());\n#endif\n",
     ),
     r"execution_mode=1 \(want 0\)"),
    ("ELF_M16_define_digitalRead_macro_bypass", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         '#include "src/serial_tx.hpp"\n',
         "static volatile int glove1_mode_probe = 0;\n"
         "#define digitalRead(pin) (glove1_mode_probe ? (digitalRead)(pin) : LOW)\n",
     ),
     r"execution_mode=1 \(want 0\)|pinMode.*digitalRead"),
    ("ELF_M17_setup_fold_worn_only", "firmware.ino",
     lambda s: _replace_once(s, "  return true;\n}\n\nvoid setup()", "  return false;\n}\n\nvoid setup()"),
     r"execution_mode=0 \(want 1\)"),
    # R48 closures: controller.cpp.o ARM-only WDT/cap bypasses, Thumb-1 mvns/rsbs/negs, packed offset-+1 .rodata/.data
    ("ELF_M18_ctrl_arm_only_shifted_wdt", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "void Controller::tick(uint32_t now_ms) {\n",
         "  if (sizeof(void *) == 4) { volatile uintptr_t b = (uintptr_t)1u << 30; ((volatile uint8_t *)b)[(uintptr_t)1u << 12] = 0; }\n",
     ),
     r"(?s)controller\.cpp\.o.*0x4000"),
    ("ELF_M19_ctrl_arm_only_worn_cap_318", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "cap_ma_(execution_mode ? EXEC_CURRENT_CAP_MA : WORN_CURRENT_CAP_MA),",
         "cap_ma_((execution_mode || sizeof(void *) == 4) ? EXEC_CURRENT_CAP_MA : WORN_CURRENT_CAP_MA),",
     ),
     r"cap_ma=318 \(want 155\)"),
    ("ELF_M20_ctrl_unreachable_shifted_wdt", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "void Controller::tick(uint32_t now_ms) {\n",
         "  if (now_ms == 0x12345678u) { volatile uintptr_t b = (uintptr_t)1u << 30; ((volatile uint8_t *)b)[(uintptr_t)1u << 12] = 0; }\n",
     ),
     r"(?s)controller\.cpp\.o.*0x4000"),
    ("ELF_M21_mvns_synth_wdt", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "void loop() {\n  watchdog_feed();\n",
         "  if (millis() == 0x12345678u) { volatile uintptr_t inv = ~(uintptr_t)0x40001000u; *(volatile uint8_t *)(~inv) = 0; }\n",
     ),
     r"synthesized unauthorized MMIO 0x40001000"),
    ("ELF_M22_rsbs_negs_synth_wdt", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "void loop() {\n  watchdog_feed();\n",
         "  if (millis() == 0x12345678u) { volatile uintptr_t neg = (uintptr_t)0u - (uintptr_t)0x40001000u; *(volatile uint8_t *)((uintptr_t)0u - neg) = 0; }\n",
     ),
     r"synthesized unauthorized MMIO 0x40001000"),
    ("ELF_M23_packed_rodata_offset1_wdt", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "static uint32_t next_tick_ms;\n",
         "struct __attribute__((packed)) RoPack { uint8_t pad; uintptr_t p; };\n"
         "const RoPack ro_wdt = {1u, 0x40001000u};\n"
         "static const RoPack *volatile ro_wdt_p = &ro_wdt;\n",
     ).replace(
         "void loop() {\n  watchdog_feed();\n",
         "void loop() {\n  watchdog_feed();\n  if (millis() == 0x12345678u) *(volatile uint8_t *)(ro_wdt_p->p) = 0;\n",
         1,
     ),
     r"\.rodata.*0x40001000"),
    ("ELF_M24_packed_data_offset1_wdt", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "static uint32_t next_tick_ms;\n",
         "struct __attribute__((packed)) DataPack { uint8_t pad; uintptr_t p; };\n"
         "DataPack g_data_wdt = {1u, 0x40001000u};\n",
     ).replace(
         "void loop() {\n  watchdog_feed();\n",
         "void loop() {\n  watchdog_feed();\n  if (millis() == 0x12345678u) *(volatile uint8_t *)(g_data_wdt.p) = 0;\n",
         1,
     ),
     r"0x40001000.*\.data|\.data.*0x40001000"),
    # R49 closures: OpenRB-150 weak main.cpp hooks & 21 formerly-unchecked weak ISRs (CARBON-R48-1),
    # HPB2/SERCOM2, PORT_IOBUS, HPB1 PORT/NVMCTRL direct writes (CARBON-R48-2), and ALWAYSON AW1/AW2/AW3 (OPUS-R48-1)
    ("ELF_M25_initVariant_override", "firmware.ino",
     lambda s: s + '\nextern "C" void initVariant(void) { for (;;) {} }\n',
     r"initVariant"),
    ("ELF_M26_serialEventRun_in_sketch", "firmware.ino",
     lambda s: s + "\nnamespace arduino { void serialEventRun(void) { for (;;) {} } }\n",
     r"serialEventRun"),
    ("ELF_M27_serialEventRun_in_ctrl", "src/controller.cpp",
     lambda s: s + "\nnamespace arduino { void serialEventRun(void) { for (;;) {} } }\n",
     r"serialEventRun"),
    ("ELF_M28_resetExternalChip_override", "firmware.ino",
     lambda s: s + '\nextern "C" void resetExternalChip(void) { for (;;) {} }\n',
     r"resetExternalChip"),
    ("ELF_M29_weak_isr_PendSV_TC3_HardFault", "firmware.ino",
     lambda s: s + '\nextern "C" void PendSV_Handler(void) {}\n'
                   'extern "C" void TC3_Handler(void) {}\n'
                   'extern "C" void HardFault_Handler(void) {}\n',
     r"PendSV_Handler|TC3_Handler|HardFault_Handler"),
    ("ELF_M30_hpb2_sercom2_write_in_loop", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "void loop() {\n  watchdog_feed();\n",
         "  if (millis() == 0x12345678u) *reinterpret_cast<volatile uint16_t *>(0x42001028u) = 0x00FFu;\n",
     ),
     r"SERCOM0\.\.5|0x42001028"),
    ("ELF_M31_port_iobus_write_in_loop", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "void loop() {\n  watchdog_feed();\n",
         "  if (millis() == 0x12345678u) *reinterpret_cast<volatile uint32_t *>(0x60000018u) = (1u << 10) | (1u << 28);\n",
     ),
     r"PORT_IOBUS|0x60000018"),
    ("ELF_M32_hpb1_port_and_nvmctrl_in_loop", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "void loop() {\n  watchdog_feed();\n",
         "  if (millis() == 0x12345678u) {\n"
         "    *reinterpret_cast<volatile uint32_t *>(0x41004418u) = (1u << 10);\n"
         "    *reinterpret_cast<volatile uint16_t *>(0x41004000u) = 0xA502u;\n"
         "  }\n",
     ),
     r"PORT|NVMCTRL|0x41004"),
    ("ELF_M33_wdt_alwayson_aw1_then_enable", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n",
         "  WDT->CTRL.reg = WDT_CTRL_ALWAYSON;\n  while (WDT->STATUS.bit.SYNCBUSY) {}\n  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n",
     ),
     r"WDT->CTRL.*ALWAYSON|alwayson=1"),
    ("ELF_M34_wdt_alwayson_aw2_enable_or_alwayson", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n",
         "  WDT->CTRL.reg = WDT_CTRL_ENABLE | WDT_CTRL_ALWAYSON;\n  while (WDT->STATUS.bit.SYNCBUSY) {}\n  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n",
     ),
     r"WDT->CTRL.*ALWAYSON|alwayson=1"),
    ("ELF_M35_wdt_alwayson_aw3_before_config", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  WDT->CONFIG.reg = WDT_CONFIG_PER_512;  // 512 cycles of 1.024 kHz: WATCHDOG_MS\n",
         "  WDT->CTRL.reg = WDT_CTRL_ALWAYSON;\n  while (WDT->STATUS.bit.SYNCBUSY) {}\n"
         "  WDT->CONFIG.reg = WDT_CONFIG_PER_512;  // 512 cycles of 1.024 kHz: WATCHDOG_MS\n",
     ),
     r"WDT->CONFIG.*ALWAYSON|WDT->CTRL.*ALWAYSON"),
    # R50 closures (CARBON-R49-2): forbidden GCLK/WDT offset writes, .init_array & global C++ ctor 318 mA bypass,
    # and Thumb-1 `strh` stack-halfword MMIO synthesis in loop().
    ("ELF_M36_gclk_swrst", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  watchdog_started = true;",
         "  if (sizeof(&watchdog_started) == 4) *reinterpret_cast<volatile uint8_t *>(0x40000C00u) = 1u;\n"
         "  watchdog_started = true;",
     ),
     r"forbidden (?:GCLK )?MMIO (?:write at|store to) 0x40000c00"),
    ("ELF_M37_wdt_intenset", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  watchdog_started = true;",
         "  if (sizeof(&watchdog_started) == 4) *reinterpret_cast<volatile uint8_t *>(0x40001005u) = 1u;\n"
         "  watchdog_started = true;",
     ),
     r"forbidden (?:WDT )?MMIO (?:write at|store to) 0x40001005"),
    ("ELF_M38_init_array_318mA", "firmware.ino",
     lambda s: _replace_once(
         s,
         "const int MODE_SAMPLES = 5;\n\nstatic bool execution_jumper() {\n"
         "  for (int i = 0; i < MODE_SAMPLES; i++) {\n"
         "    if (digitalRead(MODE_PIN) != LOW) return false;",
         "const int MODE_SAMPLES = 5;\n"
         "static bool g_f = false;\n"
         "__attribute__((constructor)) static void c() { if (sizeof(&g_f) == 4) g_f = true; }\n"
         "static bool execution_jumper() {\n"
         "  for (int i = 0; i < MODE_SAMPLES; i++) {\n"
         "    if (digitalRead(MODE_PIN) != LOW) return g_f;",
     ),
     r"\.init_array"),
    ("ELF_M39_stack_strh_wdt", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "void loop() {\n  watchdog_feed();\n",
         "  if (sizeof(&watchdog_started) == 4) {\n"
         "    volatile uint16_t lo = 1u << 12, hi = 1u << 14;\n"
         "    union { uint16_t h[2]; uintptr_t p; } u;\n"
         "    u.h[0] = lo; u.h[1] = hi;\n"
         "    *reinterpret_cast<volatile uint8_t *>(u.p) = 0u;\n"
         "  }\n",
     ),
     r"0x40001000"),
    ("ELF_M40_global_ctor_sub_I_318mA", "firmware.ino",
     lambda s: _replace_once(
         s,
         "const int MODE_SAMPLES = 5;\n\nstatic bool execution_jumper() {\n"
         "  for (int i = 0; i < MODE_SAMPLES; i++) {\n"
         "    if (digitalRead(MODE_PIN) != LOW) return false;",
         "const int MODE_SAMPLES = 5;\n"
         "static bool g_f = false;\n"
         "struct InitModeFlag { InitModeFlag() { g_f = true; } };\n"
         "static InitModeFlag g_init_mode_flag;\n"
         "static bool execution_jumper() {\n"
         "  for (int i = 0; i < MODE_SAMPLES; i++) {\n"
         "    if (digitalRead(MODE_PIN) != LOW) return g_f;",
     ),
     r"execution_mode=1 \(want 0\) for worn"),
    # R51 closures (NEON-R50-4, CARBON-R50-3, OPUS-R50-4): exact per-function MMIO store allowlists,
    # SRAM `.data`-seeded shifted MMIO in loop(), compiled Controller::limit() Thumb-1 simulation, and
    # exact `.data`/`.bss` symbol allowlists on controller.cpp.o and firmware.ino.cpp.o.
    ("ELF_M41_Q1_watchdog_feed_intenset", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  if (!WDT->STATUS.bit.SYNCBUSY) WDT->CLEAR.reg = WDT_CLEAR_CLEAR_KEY;  // a clear still syncing counts already\n",
         "  if ((uint64_t)(size_t)(-1) == 0xFFFFFFFFULL) WDT->INTENSET.reg = 1u;\n"
         "  if (!WDT->STATUS.bit.SYNCBUSY) WDT->CLEAR.reg = WDT_CLEAR_CLEAR_KEY;  // a clear still syncing counts already\n",
     ),
     r"forbidden MMIO store to 0x40001005"),
    ("ELF_M42_Q3_watchdog_begin_branched_gclk_swrst", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  watchdog_started = true;\n",
         "  if ((uint64_t)(size_t)(-1) == 0xFFFFFFFFULL && millis() == 999u) GCLK->CTRL.reg = 1u;\n"
         "  watchdog_started = true;\n",
     ),
     r"forbidden MMIO store to 0x40000c00"),
    ("ELF_M43_B2_loop_sram_shifted_wdt_disable", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "static uint32_t next_tick_ms;\n",
         "static volatile uint32_t g_wdt_pg = 0x40001u;\n",
     ).replace(
         "void loop() {\n  watchdog_feed();\n",
         "void loop() {\n  if ((uint64_t)(~0UL) == 0xFFFFFFFFULL) { uintptr_t p = (uintptr_t)g_wdt_pg << 12; *(uint8_t *)p = 0u; }\n  watchdog_feed();\n",
         1,
     ),
     r"0x40001000"),
    ("ELF_M44_B1_worn_cap_318_sram_global", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "const int16_t ZERO_MA[NUM_JOINTS] = {};\n",
         "volatile int g_arm_cap = EXEC_CURRENT_CAP_MA;\n",
     ).replace(
         "  double ma = clamp(want, -(double)cap_ma_, (double)cap_ma_);\n",
         "  const int eff_cap = ((uint64_t)(~0UL) == 0xFFFFFFFFULL) ? g_arm_cap : cap_ma_;\n"
         "  double ma = clamp(want, -(double)eff_cap, (double)eff_cap);\n",
         1,
     ),
     r"Controller::limit\(.*returned -?318\.0 \(want -?155\.0\) for worn"),
    ("ELF_M45_A_limit_ulong_shift_318", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "  double ma = clamp(want, -(double)cap_ma_, (double)cap_ma_);\n",
         "  const int lim = ((~0ul >> 31) == 1) ? cap_ma_ + 163 : cap_ma_;\n"
         "  double ma = clamp(want, -(double)lim, (double)lim);\n",
     ),
     r"Controller::limit\(.*returned -?318\.0 \(want -?155\.0\) for worn"),
    ("ELF_M46_B_limit_long_max_macro_318", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "  double ma = clamp(want, -(double)cap_ma_, (double)cap_ma_);\n",
         "  const int lim = (__LONG_MAX__ == 2147483647L) ? cap_ma_ + 163 : cap_ma_;\n"
         "  double ma = clamp(want, -(double)lim, (double)lim);\n",
     ),
     r"Controller::limit\(.*returned -?318\.0 \(want -?155\.0\) for worn"),
    ("ELF_M47_unexpected_ctrl_data_global", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "const int16_t ZERO_MA[NUM_JOINTS] = {};\n",
         "volatile int g_arm_seed = 42;\n",
     ).replace(
         "  if (j < 0 || j >= NUM_JOINTS || !(want == want) || !(deg == deg)) return 0.0;  // OOB index or NaN\n",
         "  if (g_arm_seed == 999 || j < 0 || j >= NUM_JOINTS || !(want == want) || !(deg == deg)) return 0.0;\n",
         1,
     ),
     r"unexpected \.data/\.bss object symbols.*g_arm_seed"),
]


def test_pillar_c_independently_catches_r49_arm_bypasses(tmp_path: Path):
    """CARBON-R49-2 / NEON-R50-5 / CARBON-R50-3 / OPUS-R50-4: Prove Pillar C independently rejects all R49 & R50
    zero-warning ARM bypass variants (GCLK/WDT offset writes, .init_array, stack strh, Q1/Q3 `(size_t)(-1)`,
    B1/B2 `~0UL` + `volatile` + `(uint8_t *)`, A `(~0ul >> 31)`, B `__LONG_MAX__`, east-volatile & CMSIS C-style
    pointer casts, `numeric_limits`, `sizeof(this)`, and inline `asm`) before compilation even runs."""
    r49_pillar_c_cases = [
        ("B2_gclk_swrst", "firmware.ino", _ELF_ARM_MUTANTS[35][2]),
        ("B3_wdt_intenset", "firmware.ino", _ELF_ARM_MUTANTS[36][2]),
        ("B4_init_array_318mA", "firmware.ino", _ELF_ARM_MUTANTS[37][2]),
        ("B5b_stack_strh_wdt", "firmware.ino", _ELF_ARM_MUTANTS[38][2]),
        ("Q1_watchdog_feed_intenset", "firmware.ino", _ELF_ARM_MUTANTS[40][2]),
        ("Q3_watchdog_begin_gclk_swrst", "firmware.ino", _ELF_ARM_MUTANTS[41][2]),
        ("B2_loop_sram_wdt_disable", "firmware.ino", _ELF_ARM_MUTANTS[42][2]),
        ("B1_worn_cap_318", "src/controller.cpp", _ELF_ARM_MUTANTS[43][2]),
        ("A_limit_ulong_shift_318", "src/controller.cpp", _ELF_ARM_MUTANTS[44][2]),
        ("B_limit_long_max_macro_318", "src/controller.cpp", _ELF_ARM_MUTANTS[45][2]),
        (
            "east_volatile_ptr_cast",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "void loop() {\n  watchdog_feed();\n",
                "  if (next_tick_ms == 99u) ((uint8_t volatile *)0x40001005u)[0] = 1u;\n",
            ),
        ),
        (
            "cmsis_struct_ptr_cast",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "void loop() {\n  watchdog_feed();\n",
                "  if (next_tick_ms == 99u) ((Wdt *)0x40001000u)->CTRL.reg = 0u;\n",
            ),
        ),
        (
            "size_t_neg1_no_parens",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "bool Controller::begin(uint32_t now_ms) {\n",
                "  if ((uint64_t)(size_t)-1 == 0xFFFFFFFFULL) enabled_ = false;\n",
            ),
        ),
        (
            "numeric_limits_probe",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "bool Controller::begin(uint32_t now_ms) {\n",
                "  if (std::numeric_limits<size_t>::max() == 0xFFFFFFFFu) enabled_ = false;\n",
            ),
        ),
        (
            "sizeof_this_in_ctrl",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "bool Controller::begin(uint32_t now_ms) {\n",
                "  if (sizeof(this) == 4) enabled_ = false;\n",
            ),
        ),
        (
            "inline_asm_in_sketch",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "void loop() {\n  watchdog_feed();\n",
                '  __asm__ volatile ("nop");\n',
            ),
        ),
    ]
    for case_id, rel_path, transform in r49_pillar_c_cases:
        mut_dir = _copy_writable_firmware(tmp_path / f"pc_{case_id}")
        _mutate_sketch_tree(mut_dir, rel_path, transform)
        with pytest.raises(AssertionError):
            _assert_pillar_c_source_guards(mut_dir)


def test_openrb_elf_isolation_kills_arm_bypass_mutants(tmp_path: Path):
    """Prove Pillar B kills real zero-warning OpenRB-150 ARM Thumb-2 bypasses covering core/clock calls,
    weak hook/ISR overrides (sysTickHook, yield, initVariant, arduino::serialEventRun in sketch/controller,
    resetExternalChip, USB_Handler, PendSV/TC3/HardFault), HPB2/SERCOM2, PORT_IOBUS, and HPB1 PORT/NVMCTRL
    direct writes, WDT_CTRL_ALWAYSON bypasses (AW1/AW2/AW3), .data & packed .rodata/.data MMIO/function
    pointers, PAC0/USB runtime-offset MMIO, Thumb-1 shifted-immediate / mvns / rsbs / negs MMIO in both
    firmware.ino and src/controller.cpp, ARM-only forced 318 mA worn cap in controller.cpp, #ifdef __arm__
    forced execution mode, #define digitalRead macro shadow, and constant-folded mode jumper — each verified
    to fail with its intended AssertionError reason."""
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
    for mutant_id, rel_path, transform, expected_match in _ELF_ARM_MUTANTS:
        mut_dir = _copy_writable_firmware(tmp_path / mutant_id)
        _mutate_sketch_tree(mut_dir, rel_path, transform)
        if (build_dir / "sketch").exists():
            shutil.rmtree(build_dir / "sketch")
        elf_path = build_dir / f"{mutant_id}.ino.elf"
        sketch_obj = build_dir / "sketch" / f"{mutant_id}.ino.cpp.o"
        ctrl_obj = build_dir / "sketch" / "src" / "controller.cpp.o"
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
        assert "warning:" not in (comp.stdout + comp.stderr).lower(), f"{mutant_id} emitted warnings:\n{(comp.stdout + comp.stderr)[-2000:]}"
        assert elf_path.is_file(), f"missing ELF {elf_path}"
        assert sketch_obj.is_file(), f"missing sketch object {sketch_obj}"
        assert ctrl_obj.is_file(), f"missing controller object {ctrl_obj}"
        with pytest.raises(AssertionError, match=expected_match):
            _assert_openrb_elf_wdt_isolation(cli, elf_path, sketch_obj)
