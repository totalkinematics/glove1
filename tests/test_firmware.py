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


_SPLICE = r"(?:\\\r?\n)"
_OPT_SPLICE = r"(?:\\\r?\n)*"
_STR_PFX = rf"(?:u{_OPT_SPLICE}8|[uUL]){_OPT_SPLICE}"

# Single-pass ISO C++11 Phase-2/Phase-3 scanner:
# - Raw string literals preserve inner backslash-newlines verbatim ([lex.phases]/2, [lex.pptoken]/3).
# - Normal string/char literals forbid bare newlines and consume Phase-2 splices cleanly.
# - Identifiers and pp-numbers ([lex.ppnumber]) include GNU '$' and float exponents with digit separators.
_CPP_PHASE23_RE = re.compile(
    rf'(?P<raw>(?:{_STR_PFX})?R{_OPT_SPLICE}"(?P<delim>[^\s()\\]{{0,16}})\(.*?\)(?P=delim)")'
    rf'|(?P<str>(?:{_STR_PFX})?"(?:{_SPLICE}|\\{_OPT_SPLICE}[^\r\n]|[^"\\\n])*")'
    rf"|(?P<chr>(?:{_STR_PFX})?'(?:{_SPLICE}|\\{_OPT_SPLICE}[^\r\n]|[^'\\\n])*')"
    rf"|(?P<lcom>/{_OPT_SPLICE}/(?:{_SPLICE}|[^\n])*)"
    rf"|(?P<bcom>/{_OPT_SPLICE}\*.*?\*{_OPT_SPLICE}/)"
    rf"|(?P<num>(?:\.{_OPT_SPLICE}[0-9]|[0-9])(?:{_SPLICE}|[eEpP]{_OPT_SPLICE}[+-]|'{_OPT_SPLICE}[A-Za-z0-9_]|[A-Za-z0-9_.])*)"
    rf"|(?P<ident>[A-Za-z_$](?:{_OPT_SPLICE}[A-Za-z0-9_$])*)",
    re.S,
)


def _strip_c_comments(src: str) -> str:
    """Apply ISO C++11 Phase-1 EOL normalization, Phase-2 line splicing (reverted inside raw string literals),
    and Phase-3 comment stripping (each comment replaced by a single space)."""
    src = src.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    pos = 0
    for m in _CPP_PHASE23_RE.finditer(src):
        if m.start() > pos:
            out.append(re.sub(_SPLICE, "", src[pos : m.start()]))
        kind = m.lastgroup
        tok = m.group(0)
        if kind == "lcom":
            out.append(" ")
        elif kind == "bcom":
            # ISO C++11 [lex.phases]/3: each comment (single- or multi-line) is replaced by one space character.
            out.append(" ")
        elif kind == "raw":
            q = tok.index('"')
            out.append(re.sub(_SPLICE, "", tok[:q]) + tok[q:])
        else:
            out.append(re.sub(_SPLICE, "", tok))
        pos = m.end()
    if pos < len(src):
        out.append(re.sub(_SPLICE, "", src[pos:]))
    return "".join(out)


def _cpp_code_only(code: str) -> str:
    """Replace C++11 raw/normal string and char literals with equal-length spaces/newlines so offsets match `code`."""

    def _repl(m: re.Match[str]) -> str:
        if m.lastgroup in ("raw", "str", "chr"):
            return "".join("\n" if ch == "\n" else " " for ch in m.group(0))
        return m.group(0)

    masked = _CPP_PHASE23_RE.sub(_repl, code)
    assert "/*" not in masked, "unterminated block comment in sketch"
    assert '"' not in masked, "unterminated string or raw string literal in sketch"
    assert "'" not in re.sub(r"(?<=[0-9A-Za-z_])'(?=[0-9A-Za-z_])", "", masked), (
        "unterminated char literal in sketch"
    )
    return masked


def _keep_brace_depth(masked: str, target_depth: int) -> str:
    """Return `masked` with characters outside brace depth `target_depth` replaced by spaces/newlines."""
    out: list[str] = []
    depth = 0
    for ch in masked:
        if ch == "{":
            out.append(ch if depth == target_depth else " ")
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, "unbalanced '}' in sketch"
            out.append(ch if depth == target_depth else " ")
        elif depth == target_depth or ch == "\n":
            out.append(ch)
        else:
            out.append(" ")
    assert depth == 0, "unbalanced '{' in sketch"
    return "".join(out)


def _top_level_blocks_and_decls(masked: str) -> tuple[list[str], list[str]]:
    """Return `(brace_headers, semicolon_decls)` for all file-scope `{ ... }` blocks and `;`-terminated declarations."""
    headers: list[str] = []
    decls: list[str] = []
    buf: list[str] = []
    depth = 0
    in_pp = False
    at_line_start = True
    for ch in masked:
        if depth == 0:
            if ch == "\n":
                in_pp = False
                at_line_start = True
                buf.append(" ")
            elif in_pp:
                continue
            elif ch == "#" and at_line_start:
                assert not "".join(buf).strip(), f"stray tokens before preprocessor directive: {''.join(buf)!r}"
                in_pp = True
                at_line_start = False
            elif ch == "{":
                headers.append(" ".join("".join(buf).split()))
                buf.clear()
                depth = 1
                at_line_start = False
            elif ch == ";":
                stmt = " ".join("".join(buf).split())
                if stmt:
                    decls.append(stmt + ";")
                buf.clear()
                at_line_start = False
            else:
                if not ch.isspace():
                    at_line_start = False
                buf.append(ch)
        else:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                assert depth >= 0, "unbalanced '}' in sketch"
                if depth == 0:
                    at_line_start = False
    assert depth == 0, "unbalanced '{' in sketch"
    tail = " ".join("".join(buf).split())
    assert not tail, f"unexpected trailing file-scope tokens in sketch: {tail!r}"
    return headers, decls


def _find_paren_args(masked: str, kw_re: str) -> list[tuple[int, int, str]]:
    """Return `(start, end, inner)` for every balanced-parenthesis `kw_re(...)` in string/comment-masked C++."""
    found: list[tuple[int, int, str]] = []
    n = len(masked)
    for m in re.finditer(kw_re + r"\s*\(", masked):
        depth = 1
        i = m.end()
        while i < n and depth > 0:
            ch = masked[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        assert depth == 0, f"unbalanced parentheses in {kw_re!r} at offset {m.start()}"
        found.append((m.start(), i, masked[m.end() : i - 1]))
    return found


def _find_brackets(masked: str) -> list[tuple[int, int, str]]:
    """Return `(start, end, inner)` for every top-level balanced `[...]` span in string/comment-masked C++."""
    found: list[tuple[int, int, str]] = []
    n = len(masked)
    i = 0
    while i < n:
        if masked[i] == "[":
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if masked[j] == "[":
                    depth += 1
                elif masked[j] == "]":
                    depth -= 1
                j += 1
            assert depth == 0, f"unbalanced '[' at offset {i}"
            found.append((i, j, masked[i + 1 : j - 1]))
            i = j
        elif masked[i] == "]":
            raise AssertionError(f"unmatched ']' at offset {i}")
        else:
            i += 1
    return found


def _brace_depth_at(code: str, pos: int) -> int:
    """Return C++ brace nesting depth at offset pos in comment-stripped code."""
    masked = _cpp_code_only(code)
    return masked[:pos].count("{") - masked[:pos].count("}")


def _split_top_level_statements(body: str) -> list[str]:
    """Split a comment-stripped C++ function body (with no preprocessor directives) into normalized top-level statements."""
    masked = _cpp_code_only(body)
    assert "#" not in masked and "%:" not in masked, f"unexpected preprocessor directive in function body:\n{body}"
    stmts: list[str] = []
    buf: list[str] = []
    paren_depth = 0
    brace_depth = 0
    for raw_ch, mask_ch in zip(body, masked, strict=True):
        if mask_ch == "(":
            paren_depth += 1
            buf.append(raw_ch)
        elif mask_ch == ")":
            paren_depth -= 1
            assert paren_depth >= 0, f"unbalanced ')' in body:\n{body}"
            buf.append(raw_ch)
        elif mask_ch == "{":
            brace_depth += 1
            buf.append(raw_ch)
        elif mask_ch == "}":
            brace_depth -= 1
            assert brace_depth >= 0, f"unbalanced '}}' in body:\n{body}"
            buf.append(raw_ch)
            if brace_depth == 0 and paren_depth == 0:
                stmts.append(" ".join("".join(buf).split()))
                buf = []
        elif mask_ch == ";" and brace_depth == 0 and paren_depth == 0:
            buf.append(raw_ch)
            stmts.append(" ".join("".join(buf).split()))
            buf = []
        else:
            buf.append(raw_ch)
    assert paren_depth == 0 and brace_depth == 0, f"unbalanced tokens in body:\n{body}"
    tail = " ".join("".join(buf).split())
    assert not tail, f"unexpected trailing tokens in function body: {tail!r}"
    return stmts


def _parse_cpp_int(lit: str) -> int:
    s = lit.replace("'", "")
    if s.startswith(("0x", "0X")):
        return int(s, 16)
    if s.startswith(("0b", "0B")):
        return int(s, 2)
    if len(s) > 1 and s.startswith("0"):
        return int(s, 8)
    return int(s, 10)


_FORBIDDEN_OUTSIDE_WDT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:REG_)?(?:WDT|GCLK)[A-Za-z0-9_]*"
    r"|\b(?:Wdt|Gclk|PM|Pm|SYSCTRL|Sysctrl|PAC0|Pac|RTC|Rtc|EIC|Eic"
    r"|SERCOM\d*|PORT|PORT_IOBUS|TC\d+|TCC\d+|ADC|DMAC|EVSYS|AC|DAC|I2S|MTB"
    r"|SysTick|SCB|NVIC|DSU|NVMCTRL|SCS_BASE|SysTick_BASE"
    r"|APBAMASK|OSCULP32K|HPB0_ADDR|HPB1_ADDR|HPB2_ADDR|USB_ADDR|PORT_ADDR|DMAC_ADDR"
    r"|typedef|using|union|nullptr|NULL|volatile|mutable|extern|auto|operator|friend|new|delete"
    r"|reinterpret_cast|static_cast|const_cast|dynamic_cast|bit_cast|uintptr_t|intptr_t|offsetof"
    r"|memcpy|memmove|memset|bcopy|alloca|setjmp|longjmp|exit|_Exit|abort"
    r"|__builtin_memcpy|__builtin_memmove|__builtin_memset|__attribute__"
    r"|noInterrupts|__disable_irq|__set_PRIMASK|__WFI|__WFE|NVIC_SystemReset"
    r"|sysTickHook|attachInterrupt|serialEvent|yield|while|do|goto|switch)\b"
    r"|(?<![A-Za-z0-9_])(?:REG_PM|PM_APBAMASK|REG_SYSCTRL|REG_PAC0|REG_RTC|REG_EIC|GCM_"
    r"|REG_USB|REG_PORT|REG_SERCOM|REG_TC|REG_TCC|REG_ADC|REG_DMAC|REG_EVSYS|REG_AC|REG_DAC|REG_I2S|REG_MTB)[A-Za-z0-9_]*"
    r"|\b[A-Za-z0-9_]*_Handler\b"
    r"|\(\s*(?:(?:const|volatile|struct|class|union|unsigned|signed)\s+)*[A-Za-z_][A-Za-z0-9_:]*(?:\s+(?:const|volatile))*\s*\*+(?:\s*(?:const|volatile|__restrict__|restrict))*\s*\)"
    r"|\b0[xX](?:4000|E000)[0-9A-Fa-f']{4,}(?![0-9A-Fa-f])"
    r"|\b(?:__asm__|__asm|asm)\b"
)

_ALLOWED_INCLUDES = frozenset({
    '"config.h"',
    '"src/controller.h"',
    '"src/dxl2.h"',
    '"src/serial_tx.hpp"',
})

_ALLOWED_TOP_LEVEL_BLOCK_RES = (
    re.compile(r"^static void watchdog_begin\s*\(\s*\)$"),
    re.compile(r"^static void watchdog_feed\s*\(\s*\)$"),
    re.compile(r"^struct ArduinoClock$"),
    re.compile(r"^class DxlBus\s*:\s*public glove1::Bus$"),
    re.compile(r"^class UsbTxSink$"),
    re.compile(r"^static bool execution_jumper\s*\(\s*\)$"),
    re.compile(r"^void setup\s*\(\s*\)$"),
    re.compile(r"^void loop\s*\(\s*\)$"),
)

_ALLOWED_TOP_LEVEL_DECL_RES = (
    re.compile(r"^const uint32_t DXL_TIMEOUT_MS = \d+;$"),
    re.compile(r"^const uint32_t DXL_EEPROM_TIMEOUT_MS = \d+;$"),
    re.compile(r"^const uint16_t DXL_EEPROM_END_ADDR = \d+;$"),
    re.compile(r"^const uint32_t DXL_SYNC_READ_TIMEOUT_MS = \d+;$"),
    re.compile(r"^const uint32_t WATCHDOG_MS = \d+;$"),
    re.compile(r"^static bool watchdog_started = false;$"),
    re.compile(r"^static const uint16_t STATE_BLOCK_LEN = \d+;$"),
    re.compile(r"^static ArduinoClock bus_clock;$"),
    re.compile(r"^static_assert\s*\(\s*glove1::ReplyTx::MAX_CHUNK\s*<=\s*EPX_SIZE\s*-\s*1\s*,\s*\);$"),
    re.compile(r"^static DxlBus bus;$"),
    re.compile(r"^static glove1::Controller\s*\*\s*controller;$"),
    re.compile(r"^static UsbTxSink usb_tx;$"),
    re.compile(r"^static glove1::ReplyTx reply_tx;$"),
    re.compile(r"^static char reply\[\d+\];$"),
    re.compile(r"^static uint32_t next_tick_ms;$"),
    re.compile(r"^const int MODE_SAMPLES = \d+;$"),
)

_INT_TYPE_CAST_RE = re.compile(
    r"\(\s*(?:(?:unsigned|signed|const|volatile)\s+)*"
    r"(?:long(?:\s+long)?|int|short|char|u?int(?:8|16|32|64)_t|size_t|ssize_t|ptrdiff_t|uintptr_t|intptr_t)\s*\)"
)
_INT_FUNC_CAST_RE = re.compile(
    r"\b(?:u?int(?:8|16|32|64)_t|size_t|ssize_t|ptrdiff_t|uintptr_t|intptr_t|unsigned|signed|long|int|short|char)\s*\("
)
_ALLOWED_INT_CAST_TARGET_RE = re.compile(
    r"^\s*(?:j\b|b\s*\[\s*[016789]\s*\]|current_ma\s*\[\s*j\s*\]"
    r"|\(\s*(?:\(\s*uint(?:16|32)_t\s*\)\s*b\s*\[\s*[06]\s*\]|raw\s*(?:&|>>)))"
)
_PTR_ARITH_VAR_RE = re.compile(
    r"\b(?:position|current_ma|data|b|reply|raw_state_|goal_bytes_|joint_ids_|controller)\s*(?:\+=|-=|\+\+|--)"
    r"|(?:\+\+|--)\s*(?:position|current_ma|data|b|reply|raw_state_|goal_bytes_|joint_ids_|controller)\b"
    r"|\b(?:position|current_ma|data|b|reply|raw_state_|goal_bytes_|joint_ids_)\s*[+-]\s*"
    r"|\b(?:position|current_ma|data|reply|raw_state_|goal_bytes_|joint_ids_)\s*=[^=]"
)

_ALLOWED_OUTSIDE_STAR_RES = (
    ("DxlBus::read_state params", re.compile(r"\bbool\s+read_state\s*\(\s*int32_t\s*\*\s*position\s*,\s*int16_t\s*\*\s*current_ma\s*\)\s*override\b")),
    ("DxlBus::read_state b ptr/mul", re.compile(r"\bconst\s+uint8_t\s*\*\s*b\s*=\s*&raw_state_\[\s*\(\s*size_t\s*\)\s*j\s*\*\s*STATE_BLOCK_LEN\s*\]\s*;")),
    ("DxlBus::write_currents param", re.compile(r"\bbool\s+write_currents\s*\(\s*const\s+int16_t\s*\*\s*current_ma\s*\)\s*override\b")),
    ("DxlBus::write_currents goal_bytes_[2*j]", re.compile(r"\bgoal_bytes_\[\s*2\s*\*\s*j\s*\]")),
    ("DxlBus::write_currents goal_bytes_[2*j+1]", re.compile(r"\bgoal_bytes_\[\s*2\s*\*\s*j\s*\+\s*1\s*\]")),
    ("DxlBus raw_state_ array size", re.compile(r"\buint8_t\s+raw_state_\[\s*NUM_JOINTS\s*\*\s*STATE_BLOCK_LEN\s*\]\s*;")),
    ("DxlBus goal_bytes_ array size", re.compile(r"\buint8_t\s+goal_bytes_\[\s*NUM_JOINTS\s*\*\s*2\s*\]\s*;")),
    ("UsbTxSink::write param", re.compile(r"\bsize_t\s+write\s*\(\s*const\s+uint8_t\s*\*\s*data\s*,\s*size_t\s+len\s*\)")),
    ("file-scope controller ptr", re.compile(r"\bstatic\s+glove1::Controller\s*\*\s*controller\s*;")),
)

_ALLOWED_OUTSIDE_AMP_RES = (
    ("DxlBus::read ref param", re.compile(r"\bbool\s+read\s*\(\s*uint8_t\s+id\s*,\s*uint16_t\s+addr\s*,\s*uint8_t\s+size\s*,\s*uint32_t\s*&\s*value\s*\)\s*override\b")),
    ("DxlBus::read_state &hw_alert_", re.compile(r",\s*&hw_alert_\s*\)")),
    ("DxlBus::read_state &raw_state_", re.compile(r"\bconst\s+uint8_t\s*\*\s*b\s*=\s*&raw_state_\[\s*\(\s*size_t\s*\)\s*j\s*\*\s*STATE_BLOCK_LEN\s*\]\s*;")),
    ("DxlBus::write_currents raw & 0xFFu", re.compile(r"\(\s*raw\s*&\s*0xFFu\s*\)")),
    ("setup() &the_controller", re.compile(r"\bcontroller\s*=\s*&the_controller\s*;")),
)

_ALLOWED_FOR_HEADER_RE = re.compile(
    r"^(?:int\s+j\s*=\s*0\s*;\s*j\s*<\s*NUM_JOINTS\s*;\s*(?:j\+\+|\+\+j)"
    r"|uint8_t\s+ep\s*=\s*1\s*;\s*ep\s*<\s*USB_EPT_NUM\s*;\s*(?:ep\+\+|\+\+ep)"
    r"|int\s+i\s*=\s*0\s*;\s*i\s*<\s*MODE_SAMPLES\s*;\s*(?:i\+\+|\+\+i))$"
)

_CPP_INT_LIT_RE = re.compile(
    r"\b(0[xX][0-9A-Fa-f](?:'?[0-9A-Fa-f])*|0[bB][01](?:'?[01])*|0(?:'?[0-7])+|[1-9](?:'?[0-9])*)[uUlL]*\b"
)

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


def _assert_no_forbidden_wdt_aliases(text: str, context: str) -> None:
    scan = _cpp_code_only(text)
    assert "$" not in scan, f"forbidden GNU '$' identifier character in {context}"
    m = _FORBIDDEN_OUTSIDE_WDT_RE.search(scan)
    assert m is None, f"forbidden WDT/GCLK/clock/MMIO/alias/loop token {m.group(0)!r} in {context}"
    m_func_cast = _INT_FUNC_CAST_RE.search(scan)
    assert m_func_cast is None, f"forbidden functional integer cast {m_func_cast.group(0)!r} in {context}"
    for m_cast in _INT_TYPE_CAST_RE.finditer(scan):
        preceding = scan[max(0, m_cast.start() - 32) : m_cast.start()]
        tail = scan[m_cast.end() : m_cast.end() + 48]
        if (
            re.search(r"\buint32_t\s+now_ms\s*$", preceding)
            and re.fullmatch(r"\(\s*uint32_t\s*\)", m_cast.group(0))
            and re.match(r"^\s*const\s+override\b", tail)
        ):
            continue
        assert _ALLOWED_INT_CAST_TARGET_RE.match(tail), (
            f"forbidden integer/pointer-to-int cast {m_cast.group(0)!r} before {tail.strip()!r} in {context}"
        )
    m_pa = _PTR_ARITH_VAR_RE.search(scan)
    assert m_pa is None, f"forbidden pointer/buffer arithmetic {m_pa.group(0)!r} in {context}"
    m_serial_bool = re.search(r"(?:!\s*Serial\b|\bbool\s*\(\s*Serial\s*\)|\bif\s*\(\s*Serial\b)", scan)
    assert m_serial_bool is None, f"forbidden Serial boolean wait/check {m_serial_bool.group(0)!r} in {context}"
    for m_num in _CPP_INT_LIT_RE.finditer(scan):
        val = _parse_cpp_int(m_num.group(1))
        assert not (0x40000000 <= val <= 0x4000FFFF or 0xE000E000 <= val <= 0xE000EFFF), (
            f"forbidden SAMD21 APBA/SCS peripheral address literal {m_num.group(0)!r} (0x{val:08X}) in {context}"
        )


def _assert_only_allowed_stars_and_amps(outside_wdt: str) -> None:
    rem_star = outside_wdt
    for label, pat in _ALLOWED_OUTSIDE_STAR_RES:
        hits = list(pat.finditer(rem_star))
        assert len(hits) == 1, f"expected unique allowed '*' construct ({label}), found {len(hits)}"
        rem_star = rem_star[: hits[0].start()] + " " + rem_star[hits[0].end() :]
    assert "*" not in rem_star, (
        f"forbidden pointer declaration, dereference, or multiplication '*' outside allowlist: "
        f"{rem_star[max(0, rem_star.index('*') - 30) : rem_star.index('*') + 30]!r}"
    )

    rem_amp = outside_wdt
    for label, pat in _ALLOWED_OUTSIDE_AMP_RES:
        hits = list(pat.finditer(rem_amp))
        assert len(hits) == 1, f"expected unique allowed '&' construct ({label}), found {len(hits)}"
        rem_amp = rem_amp[: hits[0].start()] + " " + rem_amp[hits[0].end() :]
    assert "&" not in rem_amp, (
        f"forbidden address-of/reference/logical-AND '&' outside allowlist: "
        f"{rem_amp[max(0, rem_amp.index('&') - 30) : rem_amp.index('&') + 30]!r}"
    )


def _assert_only_allowed_subscripts(
    masked: str,
    wdt_spans: list[tuple[int, int]],
    dxl_span: tuple[int, int],
    avail_span: tuple[int, int],
    loop_span: tuple[int, int],
) -> None:
    dxl_allowed = {
        ("joint_ids_", "j"),
        ("JOINTS", "j"),
        ("joint_ids_", "NUM_JOINTS"),
        ("raw_state_", "(size_t)j * STATE_BLOCK_LEN"),
        ("raw_state_", "NUM_JOINTS * STATE_BLOCK_LEN"),
        ("current_ma", "j"),
        ("position", "j"),
        ("b", "0"),
        ("b", "1"),
        ("b", "6"),
        ("b", "7"),
        ("b", "8"),
        ("b", "9"),
        ("goal_bytes_", "2 * j"),
        ("goal_bytes_", "2 * j + 1"),
        ("goal_bytes_", "NUM_JOINTS * 2"),
    }
    for start, end, inner in _find_brackets(masked):
        if any(s <= start < e for s, e in wdt_spans):
            continue
        norm_inner = " ".join(inner.split())
        prefix = masked[max(0, start - 64) : start].rstrip()
        suffix = masked[end : min(len(masked), end + 48)].lstrip()
        # 1. Lambda introducer [] in loop()'s run_due_tick call.
        if norm_inner == "" and loop_span[0] <= start < loop_span[1] and re.search(r"\bmillis\s*,$", prefix):
            continue
        # 2. File-scope `static char reply[512];` declaration only (no reply[...] accesses anywhere).
        if re.search(r"\bstatic\s+char\s+reply$", prefix) and re.fullmatch(r"\d+", norm_inner) and suffix.startswith(";"):
            continue
        # 3. Read-only `USB->DEVICE.DeviceEndpoint[ep]` strictly inside UsbTxSink::availableForWrite().
        if (
            avail_span[0] <= start < avail_span[1]
            and norm_inner == "ep"
            and re.search(r"\bUSB\s*->\s*DEVICE\.DeviceEndpoint$", prefix)
            and (suffix.startswith(".EPCFG.bit.EPTYPE1") or suffix.startswith(".EPSTATUS.bit.BK1RDY"))
        ):
            continue
        # 4. Bounded DxlBus member/parameter indexing strictly inside class DxlBus.
        m_id = re.search(r"(?<![A-Za-z0-9_.>])([A-Za-z_][A-Za-z0-9_]*)$", prefix)
        if dxl_span[0] <= start < dxl_span[1] and m_id and (m_id.group(1), norm_inner) in dxl_allowed:
            continue
        raise AssertionError(
            f"forbidden array subscript [{norm_inner}] after {prefix[-32:]!r} at offset {start}"
        )


def _assert_sketch_watchdog_contract(sketch: str, host_test: str | None = None) -> dict[str, int]:
    """Static regression and closed positive structural allowlist guard on firmware/firmware.ino's SAM D21
    GCLK/WDT contract (OPUS-R41-1, OPUS-R42-1, CARBON-R42-1/2, NEON-R43-3, CARBON-R43-2, OPUS-R43-3,
    NEON-R44-1/2, CARBON-R44-2, OPUS-R44-1)."""
    code = _strip_c_comments(sketch)
    masked = _cpp_code_only(code)
    assert "$" not in masked, "GNU '$' identifier extension is forbidden in firmware.ino"
    assert "\\u" not in masked and "\\U" not in masked, "UCN escapes outside string literals are forbidden in firmware.ino"
    for dg in ("<%", "%>", "<:", ":>", "%:", "??"):
        assert dg not in masked, f"C++ digraph/trigraph {dg!r} is forbidden in firmware.ino"

    # 0. Strict file-scope block & declaration allowlist: firmware.ino defines only its 8 known types/functions
    #    and 16 known file-scope declarations (blocks stray helpers, ISRs, global aliases, and static ctors).
    top_headers, top_decls = _top_level_blocks_and_decls(masked)
    assert len(top_headers) == len(_ALLOWED_TOP_LEVEL_BLOCK_RES), (
        f"firmware.ino must define only the {len(_ALLOWED_TOP_LEVEL_BLOCK_RES)} allowed top-level blocks, "
        f"found {len(top_headers)}: {top_headers!r}"
    )
    unmatched = list(top_headers)
    for pat in _ALLOWED_TOP_LEVEL_BLOCK_RES:
        hits = [h for h in unmatched if pat.fullmatch(h)]
        assert len(hits) == 1, f"expected unique top-level block matching {pat.pattern!r}, found {hits!r} in {top_headers!r}"
        unmatched.remove(hits[0])
    assert not unmatched, f"unexpected top-level blocks in firmware.ino: {unmatched!r}"

    assert len(top_decls) == len(_ALLOWED_TOP_LEVEL_DECL_RES), (
        f"firmware.ino must define only the {len(_ALLOWED_TOP_LEVEL_DECL_RES)} allowed file-scope declarations, "
        f"found {len(top_decls)}: {top_decls!r}"
    )
    unmatched_decls = list(top_decls)
    for pat in _ALLOWED_TOP_LEVEL_DECL_RES:
        hits = [d for d in unmatched_decls if pat.fullmatch(d)]
        assert len(hits) == 1, f"expected unique file-scope decl matching {pat.pattern!r}, found {hits!r} in {top_decls!r}"
        unmatched_decls.remove(hits[0])
    assert not unmatched_decls, f"unexpected file-scope declarations in firmware.ino: {unmatched_decls!r}"

    b_start, b_end, body = _extract_function_span(code, r"\bstatic\s+void\s+watchdog_begin\s*\(\s*\)")
    f_start, f_end, feed_body = _extract_function_span(code, r"\bstatic\s+void\s+watchdog_feed\s*\(\s*\)")
    clk_start, _, clk_body = _extract_function_span(code, r"\bstruct\s+ArduinoClock\b")
    dxl_start, dxl_end, _ = _extract_function_span(code, r"\bclass\s+DxlBus\b[^{]*")
    p_start, p_end, pet_body = _extract_function_span(code, r"\bvoid\s+pet_watchdog\s*\(\s*\)\s*override")
    usb_start, usb_end, _ = _extract_function_span(code, r"\bclass\s+UsbTxSink\b")
    av_start, av_end, avail_body = _extract_function_span(code, r"\bint\s+availableForWrite\s*\(\s*\)\s*const")
    uw_start, uw_end, usb_write_body = _extract_function_span(code, r"\bsize_t\s+write\s*\(\s*const\s+uint8_t\s*\*\s*data\s*,\s*size_t\s+len\s*\)")
    j_start, j_end, jumper_body = _extract_function_span(code, r"\bstatic\s+bool\s+execution_jumper\s*\(\s*\)")
    s_start, _, setup_body = _extract_function_span(code, r"\bvoid\s+setup\s*\(\s*\)")
    l_start, l_end, loop_body = _extract_function_span(code, r"\bvoid\s+loop\s*\(\s*\)")
    assert _brace_depth_at(code, b_start) == 0, "watchdog_begin() must be defined at file scope"
    assert _brace_depth_at(code, f_start) == 0, "watchdog_feed() must be defined at file scope"
    assert _brace_depth_at(code, clk_start) == 0, "ArduinoClock must be defined at file scope"
    assert _brace_depth_at(code, j_start) == 0, "execution_jumper() must be defined at file scope"
    assert _brace_depth_at(code, s_start) == 0, "setup() must be defined at file scope"
    assert _brace_depth_at(code, l_start) == 0, "loop() must be defined at file scope"
    assert _brace_depth_at(code, p_start) == 1 and dxl_start < p_start < p_end < dxl_end, (
        "pet_watchdog() must be a member of DxlBus"
    )
    assert _brace_depth_at(code, av_start) == 1 and usb_start < av_start < av_end < usb_end, (
        "availableForWrite() must be a member of UsbTxSink"
    )
    assert _brace_depth_at(code, uw_start) == 1 and usb_start < uw_start < uw_end < usb_end, (
        "write() must be a member of UsbTxSink"
    )
    # Brace-depth-aware visibility check: nested `{ private: }` inside a method or inner struct cannot fool DxlBus scope.
    dxl_open = masked.index("{", dxl_start) + 1
    dxl_top_before_pet = _keep_brace_depth(masked[dxl_open:p_start], 0)
    access_specs = re.findall(r"\b(public|protected|private)\s*:", dxl_top_before_pet)
    visibility = access_specs[-1] if access_specs else "private"
    assert visibility == "private", (
        f"DxlBus::pet_watchdog() must be private at class scope (access specifiers before declaration: {access_specs!r})"
    )

    # 1. File-scope watchdog_started flag (exact single mention outside watchdog_begin()/watchdog_feed()).
    spans = sorted([(b_start, b_end), (f_start, f_end)])
    outside_wdt = masked[: spans[0][0]] + masked[spans[0][1] : spans[1][0]] + masked[spans[1][1] :]
    ws_decls = list(re.finditer(r"\bstatic\s+bool\s+watchdog_started\s*=\s*false\s*;", masked))
    assert len(ws_decls) == 1, "missing unique file-scope static bool watchdog_started = false;"
    ws_start = ws_decls[0].start()
    assert _brace_depth_at(code, ws_start) == 0, "watchdog_started must be declared at file scope"
    assert len(re.findall(r"\bwatchdog_started\b", outside_wdt)) == 1, (
        "watchdog_started must not be read or mutated outside watchdog_begin()/watchdog_feed()"
    )

    # 2. Strict whole-sketch preprocessor allowlist: match ANY '#' anywhere in mask_line (rejecting bare '#',
    #    '#/*\n*/define', '#undef', '# 123', mid-line '#', and unlisted #includes), with all targets at depth 0.
    depth_targets = [
        ("watchdog_started", ws_start),
        ("watchdog_begin", b_start),
        ("watchdog_feed", f_start),
        ("pet_watchdog", p_start),
        ("execution_jumper", j_start),
        ("setup", s_start),
        ("loop", l_start),
    ]
    seen_includes: list[str] = []
    pp_depth = 0
    offset = 0
    for raw_line, mask_line in zip(code.splitlines(keepends=True), masked.splitlines(keepends=True), strict=True):
        if "#" in mask_line:
            m_dir = re.match(r"^\s*#\s*([A-Za-z_]+)\b", mask_line)
            assert m_dir is not None, f"unexpected or malformed '#' token in firmware.ino: {raw_line!r}"
            after_hash = re.sub(r"^\s*#", "", mask_line, count=1)
            assert "#" not in after_hash, f"multiple '#' tokens on line in firmware.ino: {raw_line!r}"
            directive = m_dir.group(1)
            if directive == "include":
                m_inc = re.match(r'^\s*#\s*include\s+("[^"\n]+")\s*$', raw_line)
                assert m_inc is not None and m_inc.group(1) in _ALLOWED_INCLUDES, (
                    f"unexpected #include directive: {raw_line!r}"
                )
                seen_includes.append(m_inc.group(1))
            elif directive == "define":
                assert re.match(r"^\s*#\s*define\s+DXL_SERIAL\s+Serial1\s*$", mask_line), (
                    f"only `#define DXL_SERIAL Serial1` is allowed in firmware.ino, got: {raw_line!r}"
                )
            elif directive == "if":
                assert re.match(r"^\s*#\s*if\s+defined\s*\(\s*BDPIN_DXL_PWR_EN\s*\)\s*$", mask_line), (
                    f"unexpected #if directive: {raw_line!r}"
                )
                pp_depth += 1
            elif directive == "endif":
                assert re.match(r"^\s*#\s*endif\s*$", mask_line), f"malformed #endif: {raw_line!r}"
                pp_depth -= 1
                assert pp_depth >= 0, "unbalanced #endif in sketch"
            else:
                raise AssertionError(f"forbidden preprocessor directive #{directive} in firmware.ino: {raw_line!r}")
        line_end = offset + len(mask_line)
        for label, pos in depth_targets:
            if offset <= pos < line_end:
                assert pp_depth == 0, f"{label} must sit at preprocessor depth 0 (found depth {pp_depth})"
        offset = line_end
    assert pp_depth == 0, f"unclosed preprocessor conditional block at EOF (depth={pp_depth})"
    assert len(seen_includes) == len(_ALLOWED_INCLUDES) and set(seen_includes) == _ALLOWED_INCLUDES, (
        f"unexpected #include set in firmware.ino: {seen_includes!r}"
    )

    # 3. Regression guard on code outside watchdog_begin() / watchdog_feed(): forbid WDT/GCLK/clock/MMIO/alias/
    #    pointer-to-int/blocking-loop constructs, allow only bounded known for-loops (balanced-paren parsed),
    #    exact allowed */&/[] constructs, USB access solely inside UsbTxSink::availableForWrite(), and exact calls.
    _assert_no_forbidden_wdt_aliases(outside_wdt, "code outside watchdog_begin()/watchdog_feed()")
    _assert_only_allowed_stars_and_amps(outside_wdt)
    _assert_only_allowed_subscripts(masked, spans, (dxl_start, dxl_end), (av_start, av_end), (l_start, l_end))
    outside_usb_avail = masked[:av_start] + masked[av_end:]
    assert not re.search(r"\bUSB\b", outside_usb_avail), (
        "USB peripheral pointer is only allowed inside UsbTxSink::availableForWrite()"
    )
    for_calls = _find_paren_args(outside_wdt, r"\bfor")
    assert len(for_calls) == len(re.findall(r"\bfor\b", outside_wdt)), (
        "malformed or non-standard 'for' statement outside WDT helpers"
    )
    for _, _, inner in for_calls:
        hdr = " ".join(inner.split())
        assert _ALLOWED_FOR_HEADER_RE.fullmatch(hdr), f"unbounded or unexpected for-loop outside WDT helpers: for ({hdr})"
    assert len(re.findall(r"\bwatchdog_begin\b", outside_wdt)) == 1, "watchdog_begin must be called only in setup()"
    assert len(re.findall(r"\bwatchdog_feed\b", outside_wdt)) == 2, (
        "watchdog_feed must be called only in pet_watchdog() and loop()"
    )
    assert len(re.findall(r"pet_watchdog", masked)) == 1, (
        "pet_watchdog must appear only once in firmware.ino (its private DxlBus override; no sketch callers)"
    )
    assert len(re.findall(r"\bsetup\b", masked)) == 1, "setup() must not be called or referenced elsewhere in firmware.ino"
    assert len(re.findall(r"\bloop\b", masked)) == 1, "loop() must not be called or referenced elsewhere in firmware.ino"
    assert len(re.findall(r"\bdecltype\b", outside_wdt)) == 1 and re.search(r"\bdecltype\s*\(\s*DXL_SERIAL\s*\)", outside_wdt), (
        "decltype is allowed only in DxlBus's proto_ transport type (decltype(DXL_SERIAL))"
    )
    # Pin `b` initialization as the sole assignment to `b` in outside_wdt (no pointer reassignment).
    b_assigns = re.findall(r"\bb\s*=[^=]", outside_wdt)
    assert len(b_assigns) == 1 and re.search(
        r"\bconst\s+uint8_t\s*\*\s*b\s*=\s*&raw_state_\[\s*\(\s*size_t\s*\)\s*j\s*\*\s*STATE_BLOCK_LEN\s*\]\s*;",
        outside_wdt,
    ), f"unexpected pointer assignment to b: {b_assigns!r}"

    # Pin small helper bodies: ArduinoClock and UsbTxSink (sole USB-> reader + non-blocking write).
    assert re.fullmatch(
        r"uint32_t\s+micros\s*\(\s*\)\s*const\s*\{\s*return\s*::micros\s*\(\s*\)\s*;\s*\}",
        " ".join(_cpp_code_only(clk_body).split()),
    ), f"unexpected ArduinoClock body:\n{clk_body}"
    avail_stmts = _split_top_level_statements(avail_body)
    assert len(avail_stmts) == 3, f"UsbTxSink::availableForWrite() must have 3 statements, found {avail_stmts}"
    assert re.fullmatch(r"if\s*\(\s*!USBDevice\.configured\s*\(\s*\)\s*\)\s*(?:return\s+0\s*;|\{\s*return\s+0\s*;\s*\})", avail_stmts[0]), avail_stmts[0]
    assert re.fullmatch(
        r"for\s*\(\s*uint8_t\s+ep\s*=\s*1\s*;\s*ep\s*<\s*USB_EPT_NUM\s*;\s*(?:\+\+ep|ep\+\+)\s*\)\s*\{\s*"
        r"if\s*\(\s*USB\s*->\s*DEVICE\.DeviceEndpoint\[ep\]\.EPCFG\.bit\.EPTYPE1\s*==\s*3\s*\)\s*\{\s*"
        r"return\s+USB\s*->\s*DEVICE\.DeviceEndpoint\[ep\]\.EPSTATUS\.bit\.BK1RDY\s*\?\s*0\s*:\s*\(\s*EPX_SIZE\s*-\s*1\s*\)\s*;\s*"
        r"\}\s*\}",
        avail_stmts[1],
    ), avail_stmts[1]
    assert re.fullmatch(r"return\s+0\s*;", avail_stmts[2]), avail_stmts[2]
    uw_stmts = _split_top_level_statements(usb_write_body)
    assert len(uw_stmts) == 5, f"UsbTxSink::write() must have 5 statements, found {uw_stmts}"
    assert re.fullmatch(r"if\s*\(\s*len\s*==\s*0\s*\)\s*(?:return\s+0\s*;|\{\s*return\s+0\s*;\s*\})", uw_stmts[0]), uw_stmts[0]
    assert re.fullmatch(r"if\s*\(\s*len\s*>=\s*EPX_SIZE\s*\)\s*(?:len\s*=\s*EPX_SIZE\s*-\s*1\s*;|\{\s*len\s*=\s*EPX_SIZE\s*-\s*1\s*;\s*\})", uw_stmts[1]), uw_stmts[1]
    assert re.fullmatch(r"if\s*\(\s*availableForWrite\s*\(\s*\)\s*<=\s*0\s*\)\s*(?:return\s+0\s*;|\{\s*return\s+0\s*;\s*\})", uw_stmts[2]), uw_stmts[2]
    assert re.fullmatch(r"const\s+size_t\s+wrote\s*=\s*Serial\.write\s*\(\s*data\s*,\s*len\s*\)\s*;", uw_stmts[3]), uw_stmts[3]
    assert re.fullmatch(r"return\s+wrote\s*<=\s*len\s*\?\s*wrote\s*:\s*0\s*;", uw_stmts[4]), uw_stmts[4]

    # 4. watchdog_begin(): exact 13-statement synchronized GCLK/WDT sequence (allows consistent GCLK2 -> GCLK3..8).
    begin_stmts = _split_top_level_statements(body)
    assert len(begin_stmts) == 13, (
        f"watchdog_begin() must contain exactly 13 synchronized GCLK/WDT statements, found {len(begin_stmts)}: {begin_stmts}"
    )
    gclk_sync_re = r"while\s*\(\s*GCLK\s*->\s*STATUS\.bit\.SYNCBUSY\s*\)\s*(?:\{\s*\}|;)"
    wdt_sync_re = r"while\s*\(\s*WDT\s*->\s*STATUS\.bit\.SYNCBUSY\s*\)\s*(?:\{\s*\}|;)"
    for idx in (0, 2, 4, 6):
        assert re.fullmatch(gclk_sync_re, begin_stmts[idx]), f"stmt {idx}: {begin_stmts[idx]!r}"
    for idx in (7, 9, 11):
        assert re.fullmatch(wdt_sync_re, begin_stmts[idx]), f"stmt {idx}: {begin_stmts[idx]!r}"

    m_gendiv = re.fullmatch(r"GCLK\s*->\s*GENDIV\.reg\s*=\s*(.+);", begin_stmts[1])
    m_genctrl = re.fullmatch(r"GCLK\s*->\s*GENCTRL\.reg\s*=\s*(.+);", begin_stmts[3])
    m_clkctrl = re.fullmatch(r"GCLK\s*->\s*CLKCTRL\.reg\s*=\s*(.+);", begin_stmts[5])
    m_config = re.fullmatch(r"WDT\s*->\s*CONFIG\.reg\s*=\s*WDT_CONFIG_PER_(\d+K?)\s*;", begin_stmts[8])
    m_ctrl = re.fullmatch(r"WDT\s*->\s*CTRL\.reg\s*=\s*WDT_CTRL_ENABLE\s*;", begin_stmts[10])
    m_armed = re.fullmatch(r"watchdog_started\s*=\s*true\s*;", begin_stmts[12])
    assert m_gendiv and m_genctrl and m_clkctrl and m_config and m_ctrl and m_armed, begin_stmts

    gendiv_terms = [tok.strip() for tok in m_gendiv.group(1).split("|")]
    genctrl_terms = [tok.strip() for tok in m_genctrl.group(1).split("|")]
    clkctrl_terms = [tok.strip() for tok in m_clkctrl.group(1).split("|")]
    assert len(gendiv_terms) == len(set(gendiv_terms)) == 2, gendiv_terms
    assert len(genctrl_terms) == len(set(genctrl_terms)) == 4, genctrl_terms
    assert len(clkctrl_terms) == len(set(clkctrl_terms)) == 3, clkctrl_terms

    gen_ids_gendiv = [
        m.group(1)
        for t in gendiv_terms
        if (m := re.fullmatch(r"GCLK_GENDIV_ID\(\s*([0-9]+|0[xX][0-9A-Fa-f]+)[uU]?\s*\)", t))
    ]
    divs_gendiv = [
        m.group(1)
        for t in gendiv_terms
        if (m := re.fullmatch(r"GCLK_GENDIV_DIV\(\s*([0-9]+|0[xX][0-9A-Fa-f]+)[uU]?\s*\)", t))
    ]
    assert len(gen_ids_gendiv) == 1 and len(divs_gendiv) == 1, gendiv_terms

    gen_ids_genctrl = [
        m.group(1)
        for t in genctrl_terms
        if (m := re.fullmatch(r"GCLK_GENCTRL_ID\(\s*([0-9]+|0[xX][0-9A-Fa-f]+)[uU]?\s*\)", t))
    ]
    assert len(gen_ids_genctrl) == 1, genctrl_terms
    assert {t for t in genctrl_terms if not t.startswith("GCLK_GENCTRL_ID(")} == {
        "GCLK_GENCTRL_GENEN",
        "GCLK_GENCTRL_SRC_OSCULP32K",
        "GCLK_GENCTRL_DIVSEL",
    }, genctrl_terms

    clk_gens = [m.group(1) for t in clkctrl_terms if (m := re.fullmatch(r"GCLK_CLKCTRL_GEN_GCLK(\d+)", t))]
    assert len(clk_gens) == 1, clkctrl_terms
    assert {t for t in clkctrl_terms if not t.startswith("GCLK_CLKCTRL_GEN_GCLK")} == {
        "GCLK_CLKCTRL_ID_WDT",
        "GCLK_CLKCTRL_CLKEN",
    }, clkctrl_terms

    gen_id = _parse_cpp_int(gen_ids_gendiv[0])
    div_val = _parse_cpp_int(divs_gendiv[0])
    assert 2 <= gen_id <= 8, f"WDT GCLK generator must be 2..8 (not GCLK0 CPU or GCLK1 DFLL ref), got {gen_id}"
    assert _parse_cpp_int(gen_ids_genctrl[0]) == gen_id, (gen_id, gen_ids_genctrl[0])
    assert int(clk_gens[0], 10) == gen_id, (gen_id, clk_gens[0])
    assert 0 <= div_val <= 31, div_val
    per_tag = m_config.group(1)
    assert per_tag in _WDT_PER_CYCLES, per_tag

    # 5. watchdog_feed(): exact 2 guarded statements (no early return, no extra control flow or writes).
    feed_stmts = _split_top_level_statements(feed_body)
    assert len(feed_stmts) == 2, (
        f"watchdog_feed() must contain exactly 2 guarded feed statements, found {len(feed_stmts)}: {feed_stmts}"
    )
    assert re.fullmatch(
        r"if\s*\(\s*!watchdog_started\s*\|\|\s*!WDT\s*->\s*CTRL\.bit\.ENABLE\s*\)\s*(?:\{\s*return\s*;\s*\}|return\s*;)",
        feed_stmts[0],
    ), feed_stmts[0]
    assert re.fullmatch(
        r"if\s*\(\s*!WDT\s*->\s*STATUS\.bit\.SYNCBUSY\s*\)\s*"
        r"(?:\{\s*WDT\s*->\s*CLEAR\.reg\s*=\s*WDT_CLEAR_CLEAR_KEY\s*;\s*\}|"
        r"WDT\s*->\s*CLEAR\.reg\s*=\s*WDT_CLEAR_CLEAR_KEY\s*;)",
        feed_stmts[1],
    ), feed_stmts[1]

    # 6. Call sites: pet_watchdog() is solely watchdog_feed(); execution_jumper() is the exact bounded 5-sample
    #    debounce loop and holds the sketch's sole delay(1); setup() is straight-line with exact tail
    #    controller->begin(millis()) -> watchdog_begin() -> next_tick_ms; loop() has exact 5 un-gated statements
    #    starting with watchdog_feed() and unconditionally running run_due_tick() before pump().
    pet_stmts = _split_top_level_statements(pet_body)
    assert len(pet_stmts) == 1 and re.fullmatch(r"watchdog_feed\s*\(\s*\)\s*;", pet_stmts[0]), pet_stmts

    jumper_stmts = _split_top_level_statements(jumper_body)
    assert len(jumper_stmts) == 2, f"execution_jumper() must have exactly 2 statements, found {jumper_stmts}"
    assert re.fullmatch(
        r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*MODE_SAMPLES\s*;\s*(?:i\+\+|\+\+i)\s*\)\s*\{\s*"
        r"if\s*\(\s*digitalRead\s*\(\s*MODE_PIN\s*\)\s*!=\s*LOW\s*\)\s*"
        r"(?:return\s+false\s*;|\{\s*return\s+false\s*;\s*\})\s*"
        r"delay\s*\(\s*1\s*\)\s*;\s*\}",
        jumper_stmts[0],
    ), jumper_stmts[0]
    assert re.fullmatch(r"return\s+true\s*;", jumper_stmts[1]), jumper_stmts[1]
    m_samples = re.findall(r"\bconst\s+int\s+MODE_SAMPLES\s*=\s*(\d+)\s*;", masked)
    assert len(m_samples) == 1 and 5 <= int(m_samples[0]) <= 20, f"unexpected MODE_SAMPLES: {m_samples}"
    assert len(re.findall(r"\bdelay\b", masked)) == 1, "sketch must reference delay() exactly once (inside execution_jumper())"
    delay_matches = _find_paren_args(masked, r"\bdelay")
    assert len(delay_matches) == 1, f"sketch must have exactly one delay() call (delay(1) in execution_jumper()), found {len(delay_matches)}"
    d_start, _, d_arg = delay_matches[0]
    assert d_arg.strip() == "1" and j_start <= d_start < j_end, (
        f"the sole delay() call must be delay(1) inside execution_jumper(), got delay({d_arg!r})"
    )
    assert not re.search(r"\bdelayMicroseconds\b", masked), "delayMicroseconds() is forbidden in sketch"

    setup_lines: list[str] = []
    setup_pp_depth = 0
    for line in _cpp_code_only(setup_body).splitlines():
        if "#" in line:
            if re.match(r"^\s*#\s*if\s+defined\s*\(\s*BDPIN_DXL_PWR_EN\s*\)\s*$", line):
                setup_pp_depth += 1
            elif re.match(r"^\s*#\s*endif\s*$", line):
                setup_pp_depth -= 1
                assert setup_pp_depth >= 0, f"unbalanced #endif in setup():\n{setup_body}"
            else:
                raise AssertionError(f"unexpected preprocessor directive in setup(): {line!r}")
        else:
            if any(tok in line for tok in ("controller->begin", "watchdog_begin", "next_tick_ms")):
                assert setup_pp_depth == 0, f"setup() watchdog tail must be unconditional: {line!r}"
            setup_lines.append(line)
    assert setup_pp_depth == 0, f"unclosed #if in setup():\n{setup_body}"
    setup_no_pp = "\n".join(setup_lines)
    assert not re.search(r"\b(?:return|goto|if|else|while|for|switch)\b", setup_no_pp), (
        f"unexpected control flow in setup() could skip watchdog_begin():\n{setup_body}"
    )
    setup_stmts = _split_top_level_statements(setup_no_pp)
    assert len(setup_stmts) == 11, f"setup() must contain exactly 11 straight-line statements, found {len(setup_stmts)}: {setup_stmts}"
    assert re.fullmatch(r"pinMode\s*\(\s*MODE_PIN\s*,\s*INPUT_PULLUP\s*\)\s*;", setup_stmts[0]), setup_stmts[0]
    assert re.fullmatch(r"pinMode\s*\(\s*LED_BUILTIN\s*,\s*OUTPUT\s*\)\s*;", setup_stmts[1]), setup_stmts[1]
    assert re.fullmatch(r"pinMode\s*\(\s*BDPIN_DXL_PWR_EN\s*,\s*OUTPUT\s*\)\s*;", setup_stmts[2]), setup_stmts[2]
    assert re.fullmatch(r"digitalWrite\s*\(\s*BDPIN_DXL_PWR_EN\s*,\s*LOW\s*\)\s*;", setup_stmts[3]), setup_stmts[3]
    assert re.fullmatch(r"Serial\.begin\s*\(\s*USB_BAUD\s*\)\s*;", setup_stmts[4]), setup_stmts[4]
    assert re.fullmatch(r"DXL_SERIAL\.begin\s*\(\s*DXL_BAUD\s*\)\s*;", setup_stmts[5]), setup_stmts[5]
    assert re.fullmatch(r"static\s+glove1::Controller\s+the_controller\s*\(\s*bus\s*,\s*execution_jumper\s*\(\s*\)\s*\)\s*;", setup_stmts[6]), setup_stmts[6]
    assert re.fullmatch(r"controller\s*=\s*&the_controller\s*;", setup_stmts[7]), setup_stmts[7]
    assert re.fullmatch(r"controller\s*->\s*begin\s*\(\s*millis\s*\(\s*\)\s*\)\s*;", setup_stmts[8]), setup_stmts[8]
    assert re.fullmatch(r"watchdog_begin\s*\(\s*\)\s*;", setup_stmts[9]), setup_stmts[9]
    assert re.fullmatch(r"next_tick_ms\s*=\s*millis\s*\(\s*\)\s*\+\s*CONTROL_PERIOD_MS\s*;", setup_stmts[10]), setup_stmts[10]
    assert len(re.findall(r"\bwatchdog_begin\b", setup_no_pp)) == 1, setup_body

    loop_masked = _cpp_code_only(loop_body)
    _assert_no_forbidden_wdt_aliases(loop_body, "loop()")
    assert "*" not in loop_masked, f"pointer declaration/dereference forbidden in loop():\n{loop_body}"
    assert "&" not in loop_masked, f"address-of/logical-AND forbidden in loop():\n{loop_body}"
    assert "*" not in setup_no_pp, f"pointer declaration/dereference forbidden in setup():\n{setup_body}"
    assert not re.search(r"\b(?:return|goto)\b", loop_masked), f"early return/goto forbidden in loop():\n{loop_body}"
    assert not re.search(r"\bloop\s*\(", loop_masked), f"recursive loop() call forbidden in loop():\n{loop_body}"
    loop_stmts = _split_top_level_statements(loop_body)
    assert len(loop_stmts) == 5, f"loop() must contain exactly 5 top-level statements, found {len(loop_stmts)}: {loop_stmts}"
    assert re.fullmatch(r"watchdog_feed\s*\(\s*\)\s*;", loop_stmts[0]), loop_stmts[0]
    assert re.fullmatch(
        r"if\s*\(\s*glove1::run_due_tick\s*\(\s*next_tick_ms\s*,\s*millis\s*,\s*"
        r"\[\s*\]\s*\(\s*uint32_t\s+now\s*\)\s*\{\s*controller\s*->\s*tick\s*\(\s*now\s*\)\s*;\s*\}\s*\)\s*\)\s*\{\s*"
        r"digitalWrite\s*\(\s*LED_BUILTIN\s*,\s*controller\s*->\s*enabled\s*\(\s*\)\s*\?\s*HIGH\s*:\s*LOW\s*\)\s*;\s*\}",
        loop_stmts[1],
    ), loop_stmts[1]
    assert re.fullmatch(r"const\s+uint32_t\s+cmd_now\s*=\s*millis\s*\(\s*\)\s*;", loop_stmts[2]), loop_stmts[2]
    assert re.fullmatch(r"reply_tx\.pump\s*\(\s*usb_tx\s*,\s*cmd_now\s*\)\s*;", loop_stmts[3]), loop_stmts[3]
    assert re.fullmatch(
        r"if\s*\(\s*controller\s*->\s*pump\s*\(\s*Serial\s*,\s*cmd_now\s*,\s*reply\s*,\s*sizeof(?:\s+reply|\s*\(\s*reply\s*\))\s*\)\s*\)\s*\{\s*"
        r"const\s+uint32_t\s+tx_now\s*=\s*millis\s*\(\s*\)\s*;\s*"
        r"reply_tx\.send_line\s*\(\s*reply\s*,\s*tx_now\s*\)\s*;\s*"
        r"reply_tx\.pump\s*\(\s*usb_tx\s*,\s*tx_now\s*\)\s*;\s*"
        r"digitalWrite\s*\(\s*LED_BUILTIN\s*,\s*controller\s*->\s*enabled\s*\(\s*\)\s*\?\s*HIGH\s*:\s*LOW\s*\)\s*;\s*\}",
        loop_stmts[4],
    ), loop_stmts[4]
    assert len(re.findall(r"\bwatchdog_feed\b", loop_masked)) == 1, loop_body

    # 7. Derive exact hardware WDT periods from parsed GCLK/WDT registers and pin against sketch (+ host tests).
    divider = 1 << (div_val + 1)  # GCLK_GENCTRL_DIVSEL is pinned above
    per_cycles = _WDT_PER_CYCLES[per_tag]
    total_osculp_cycles = per_cycles * divider

    # SAM D21 OSCULP32K frequency bounds: 32.768 kHz nominal, 34.570 kHz max at 25 C,
    # 25.559-38.011 kHz over -40..85 C.
    assert (total_osculp_cycles * 1000) % 32_768 == 0
    hw_nominal_ms = (total_osculp_cycles * 1000) // 32_768
    hw_min_25c_us = (total_osculp_cycles * 1_000_000) // 34_570
    hw_min_us = (total_osculp_cycles * 1_000_000) // 38_011
    hw_max_us = (total_osculp_cycles * 1_000_000) // 25_559

    m_watchdogs = re.findall(r"\bconst\s+uint32_t\s+WATCHDOG_MS\s*=\s*(\d+)\s*;", code)
    assert len(m_watchdogs) == 1, f"expected unique WATCHDOG_MS definition, found {m_watchdogs}"
    sketch_watchdog_ms = int(m_watchdogs[0])
    assert hw_nominal_ms == sketch_watchdog_ms == 500, (hw_nominal_ms, sketch_watchdog_ms)
    assert hw_min_25c_us == 473_936, hw_min_25c_us
    assert hw_min_us == 431_033, hw_min_us
    assert hw_max_us == 641_026, hw_max_us
    assert hw_min_us > 306_650  # leaves > 124 ms margin above worst-case inter-feed gap

    if host_test is not None:
        host_watchdog_ms = int(re.search(r"\bSKETCH_WATCHDOG_MS\s*=\s*(\d+)\s*;", host_test).group(1))
        host_min_25c_us = int(re.search(r"\bWDT_MIN_PERIOD_25C_US\s*==\s*(\d+)ULL\b", host_test).group(1))
        host_min_us = int(re.search(r"\bWDT_MIN_PERIOD_US\s*==\s*(\d+)ULL\b", host_test).group(1))
        host_max_us = int(re.search(r"\bWDT_MAX_PERIOD_US\s*==\s*(\d+)ULL\b", host_test).group(1))
        assert hw_nominal_ms == host_watchdog_ms == 500, (hw_nominal_ms, host_watchdog_ms)
        assert hw_min_25c_us == host_min_25c_us == 473_936, (hw_min_25c_us, host_min_25c_us)
        assert hw_min_us == host_min_us == 431_033, (hw_min_us, host_min_us)
        assert hw_max_us == host_max_us == 641_026, (hw_max_us, host_max_us)

    return {
        "gen_id": gen_id,
        "div_val": div_val,
        "hw_nominal_ms": hw_nominal_ms,
        "hw_min_25c_us": hw_min_25c_us,
        "hw_min_us": hw_min_us,
        "hw_max_us": hw_max_us,
    }


def _extract_function_span(code: str, signature_re: str) -> tuple[int, int, str]:
    """Return (start, end, body) of the unique brace-balanced block matching signature_re in comment-stripped C++."""
    masked = _cpp_code_only(code)
    matches = list(re.finditer(signature_re + r"\s*\{", masked))
    assert len(matches) == 1, f"expected 1 match for {signature_re!r}, found {len(matches)}"
    m = matches[0]
    start = m.end()
    depth = 1
    i = start
    n = len(masked)
    while i < n and depth > 0:
        ch = masked[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    assert depth == 0, f"unbalanced braces in {signature_re!r}"
    return m.start(), i, code[start : i - 1]


def test_the_board_watchdog_and_the_mode_jumper_are_set_up_safely():  # Neon review 2026-12-02; Council R41-R43 NEON-R40-1, OPUS-R40-1, OPUS-R41-1, OPUS-R42-1, CARBON-R42-1/2
    """SAMD21: every GCLK/WDT write-synchronized register must wait for SYNCBUSY, watchdog_feed() must not write
    WDT->CLEAR before GCLK_WDT and WDT are enabled, setup() must capture next_tick_ms after watchdog_begin(), and
    the mode jumper is sampled several times at boot (a glitch keeps worn) with the sketch's sole delay(1)."""
    sketch = (FW / "firmware.ino").read_text()
    _assert_sketch_watchdog_contract(sketch)

    eeprom_ms = int(re.search(r"DXL_EEPROM_TIMEOUT_MS = (\d+);", sketch).group(1))
    assert eeprom_ms >= 40 and "DXL_EEPROM_TIMEOUT_MS" in sketch[sketch.index("bool write(") :]
    assert "Controller the_controller(bus, execution_jumper())" in sketch
    # OpenRB-150 onboard DXL power FET stays LOW (external hub power, docs/wiring.md W3); _assert_sketch_watchdog_contract
    # pins execution_jumper()'s exact 5-sample debounce loop and enforces that its delay(1) is the sole delay() in sketch.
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


def test_r40_watchdog_registers_derive_nominal_and_min_period():  # Council R40-R42, OPUS-R39-2(b), NEON-R40-1, OPUS-R40-1, OPUS-R41-1
    """Parse the entire comment-stripped firmware/firmware.ino sketch to pin every SAM D21 GCLK/WDT hardware
    register write, SYNCBUSY ordering, pre-enable watchdog_feed() guard, setup()/loop()/pet_watchdog() call site,
    forbidden outside register/MMIO/macro aliases, and true hardware nominal/min/max WDT periods."""
    sketch = (FW / "firmware.ino").read_text()
    host_test = (ROOT / "tests" / "firmware_host_test.cpp").read_text()
    periods = _assert_sketch_watchdog_contract(sketch, host_test)
    assert periods["hw_nominal_ms"] == 500
    assert periods["hw_min_25c_us"] == 473_936
    assert periods["hw_min_us"] == 431_033
    assert periods["hw_max_us"] == 641_026


def _replace_once(src: str, old: str, new: str) -> str:
    assert src.count(old) == 1, f"expected 1 occurrence of {old!r}, found {src.count(old)}"
    return src.replace(old, new, 1)


def _insert_after_once(src: str, anchor: str, addition: str) -> str:
    return _replace_once(src, anchor, anchor + addition)


_WDT_MUTANTS: list[tuple[str, object]] = [
    # Opus R41 survivors S01-S07 (plus S06 variant without MODE_PIN).
    ("S01_begin_early_return", lambda s: _insert_after_once(s, "static void watchdog_begin() {\n", "  return;  // TODO: re-enable after debugging\n")),
    ("S02_REG_WDT_CTRL_zero_in_loop", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  REG_WDT_CTRL = 0;\n")),
    ("S03_REG_WDT_CONFIG_16k_in_begin", lambda s: _insert_after_once(s, "WDT->CONFIG.reg = WDT_CONFIG_PER_512;  // 512 cycles of 1.024 kHz: WATCHDOG_MS\n", "  REG_WDT_CONFIG = WDT_CONFIG_PER_16K_Val;\n")),
    ("S04_feed_early_return", lambda s: _insert_after_once(s, "static void watchdog_feed() {\n", "  return;\n")),
    ("S05_raw_pointer_ctrl_zero_in_loop", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  ((Wdt *)0x40001000UL)->CTRL.reg = 0;\n")),
    ("S06_begin_skipped_on_jumper", lambda s: _replace_once(s, "  controller->begin(millis());\n", "  if (digitalRead(MODE_PIN) == LOW) return;\n  controller->begin(millis());\n")),
    ("S06b_setup_early_return_serial", lambda s: _replace_once(s, "  controller->begin(millis());\n", "  if (!Serial) return;\n  controller->begin(millis());\n")),
    ("S07_REG_GCLK_CLKCTRL_stop_wdt_clock_in_loop", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  REG_GCLK_CLKCTRL = 3;  // ID_WDT, CLKEN=0\n")),
    # Additional register-alias, raw-MMIO, PM clock-gating, control-flow, and macro-shadowing mutants.
    ("E01_raw_byte_ptr_wdt_0x40001000", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *(volatile uint8_t *)0x40001000UL = 0;\n")),
    ("E02_raw_gclk_ptr_0x40000C00", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  ((Gclk *)0x40000C00UL)->CLKCTRL.reg = 3;\n")),
    ("E03_raw_byte_ptr_gclk_0x40000C02", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *(volatile uint16_t *)0x40000C02UL = 3;\n")),
    ("E04_pm_apbamask_disable_wdt", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  PM->APBAMASK.bit.WDT_ = 0;\n")),
    ("E05_pm_apbamask_zero", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  PM->APBAMASK.reg = 0;\n")),
    ("E06_reg_pm_apbamask_zero", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  REG_PM_APBAMASK = 0;\n")),
    ("E07_wdt_base_alias", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *(volatile uint8_t *)WDT_BASE = 0;\n")),
    ("E08_gclk_base_alias", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *(volatile uint16_t *)(GCLK_BASE + 2) = 3;\n")),
    ("E09_define_shadow_watchdog_begin", lambda s: _replace_once(s, "void setup() {\n", "#define watchdog_begin() ((void)0)\nvoid setup() {\n")),
    ("E10_define_shadow_watchdog_feed", lambda s: _replace_once(s, "void loop() {\n", "#define watchdog_feed() ((void)0)\nvoid loop() {\n")),
    ("E11_define_shadow_WDT", lambda s: _insert_after_once(s, '#include "src/serial_tx.hpp"\n', "#define WDT ((Wdt *)0)\n")),
    ("E12_define_shadow_GCLK", lambda s: _insert_after_once(s, '#include "src/serial_tx.hpp"\n', "#define GCLK ((Gclk *)0)\n")),
    ("E13_begin_goto_bypass", lambda s: _replace_once(_insert_after_once(s, "static void watchdog_begin() {\n", "  goto skip_wdt;\n"), "  watchdog_started = true;\n", "skip_wdt:\n  watchdog_started = true;\n")),
    ("E14_begin_if_bypass", lambda s: _replace_once(s, "  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n", "  if (false) { WDT->CTRL.reg = WDT_CTRL_ENABLE; }\n")),
    ("E15_begin_pp_if0", lambda s: _replace_once(s, "  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n", "#if 0\n  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n#endif\n")),
    ("E16_loop_clear_watchdog_started", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  watchdog_started = false;\n")),
    ("E17_loop_second_watchdog_feed", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  watchdog_feed();\n")),
    ("E18_inconsistent_gclk_id", lambda s: _replace_once(s, "GCLK_CLKCTRL_GEN_GCLK2", "GCLK_CLKCTRL_GEN_GCLK3")),
    ("E19_decimal_apba_addr", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *(volatile uint8_t *)1073745920UL = 0;\n")),
    ("E20_line_splice_comment_out_begin", lambda s: _replace_once(s, "  watchdog_begin();\n", "  // disabled \\\n  watchdog_begin();\n")),
    ("E21_gclk0_clobbers_cpu_clock", lambda s: _replace_once(_replace_once(_replace_once(s, "GCLK_GENDIV_ID(2)", "GCLK_GENDIV_ID(0)"), "GCLK_GENCTRL_ID(2)", "GCLK_GENCTRL_ID(0)"), "GCLK_CLKCTRL_GEN_GCLK2", "GCLK_CLKCTRL_GEN_GCLK0")),
    # Previous R40-R41 watchdog mutants K01-K20.
    ("K01_second_config_write", lambda s: _insert_after_once(s, "WDT->CONFIG.reg = WDT_CONFIG_PER_512;  // 512 cycles of 1.024 kHz: WATCHDOG_MS\n", "  WDT->CONFIG.reg = WDT_CONFIG_PER_16K;\n")),
    ("K02_no_watchdog_begin_in_setup", lambda s: _replace_once(s, "  watchdog_begin();\n", "")),
    ("K03_no_loop_top_feed", lambda s: _replace_once(s, "void loop() {\n  watchdog_feed();\n", "void loop() {\n")),
    ("K04_wdt_ctrl_zero_in_loop", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  WDT->CTRL.reg = 0;\n")),
    ("K05_no_gclk_sync_before_gendiv", lambda s: _replace_once(s, "  while (GCLK->STATUS.bit.SYNCBUSY) {\n  }\n  GCLK->GENDIV.reg", "  GCLK->GENDIV.reg")),
    ("K06_no_wdt_sync_before_config", lambda s: _replace_once(s, "  while (WDT->STATUS.bit.SYNCBUSY) {  // wait for WDT clock domain sync before writing CONFIG (DS40001882 14.3.1.2)\n  }\n", "")),
    ("K07_no_wdt_sync_config_ctrl", lambda s: _replace_once(s, "  while (WDT->STATUS.bit.SYNCBUSY) {  // CONFIG crosses into the 1 kHz domain: enable only once it has landed\n  }\n", "")),
    ("K08_no_wdt_sync_after_ctrl", lambda s: _replace_once(s, "  while (WDT->STATUS.bit.SYNCBUSY) {\n  }\n  watchdog_started = true;", "  watchdog_started = true;")),
    ("K09_unguarded_feed", lambda s: _replace_once(s, "  if (!watchdog_started || !WDT->CTRL.bit.ENABLE) return;  // never write WDT->CLEAR before GCLK_WDT and WDT are running\n", "")),
    ("K10_next_tick_before_begin", lambda s: _replace_once(s, "  watchdog_begin();\n  next_tick_ms = millis() + CONTROL_PERIOD_MS;\n", "  next_tick_ms = millis() + CONTROL_PERIOD_MS;\n  watchdog_begin();\n")),
    ("K11_begin_if0", lambda s: _replace_once(s, "  watchdog_begin();\n", "  if (0) watchdog_begin();\n")),
    ("K12_pet_watchdog_empty", lambda s: _replace_once(s, "void pet_watchdog() override { watchdog_feed(); }", "void pet_watchdog() override {}")),
    ("K13_conditional_loop_feed", lambda s: _replace_once(s, "void loop() {\n  watchdog_feed();\n", "void loop() {\n  if (controller->enabled()) watchdog_feed();\n")),
    ("K14_begin_before_controller_begin", lambda s: _replace_once(s, "  controller->begin(millis());\n  watchdog_begin();\n", "  watchdog_begin();\n  controller->begin(millis());\n")),
    ("K15_started_initialised_true", lambda s: _replace_once(s, "static bool watchdog_started = false;", "static bool watchdog_started = true;")),
    ("K16_unsynced_clear", lambda s: _replace_once(s, "if (!WDT->STATUS.bit.SYNCBUSY) WDT->CLEAR.reg = WDT_CLEAR_CLEAR_KEY;", "WDT->CLEAR.reg = WDT_CLEAR_CLEAR_KEY;")),
    ("K17_period_1k", lambda s: _replace_once(s, "WDT_CONFIG_PER_512", "WDT_CONFIG_PER_1K")),
    ("K18_gendiv_5", lambda s: _replace_once(s, "GCLK_GENDIV_DIV(4)", "GCLK_GENDIV_DIV(5)")),
    ("K19_guard_and", lambda s: _replace_once(s, "!watchdog_started || !WDT->CTRL.bit.ENABLE", "!watchdog_started && !WDT->CTRL.bit.ENABLE")),
    ("K20_no_clkctrl_unclocked", lambda s: _replace_once(s, "  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK2;\n", "")),
    # Round 42 survivors: OPUS-R42-1 (P01-P09) and CARBON-R42-1/2 (C01-C07).
    ("P01_bus_pet_second_feed_in_loop", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  bus.pet_watchdog();\n")),
    ("P02_feed_inside_usb_wait_loop", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  while (!USBDevice.configured()) bus.pet_watchdog();\n")),
    ("P03_pet_in_DxlBus_write", lambda s: _insert_after_once(s, "  bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t size) override {\n", "    pet_watchdog();\n")),
    ("P04_systickhook_feeds_wdt_every_1ms", lambda s: _insert_after_once(s, "static uint32_t next_tick_ms;\n", 'extern "C" int sysTickHook() { bus.pet_watchdog(); return 0; }\n')),
    ("P04b_systick_handler_and_attach_interrupt", lambda s: _insert_after_once(s, "static uint32_t next_tick_ms;\n", 'extern "C" void SysTick_Handler() {}\n')),
    ("P04c_attach_interrupt_in_setup", lambda s: _insert_after_once(s, "  pinMode(LED_BUILTIN, OUTPUT);\n", "  attachInterrupt(MODE_PIN, nullptr, CHANGE);\n")),
    ("P05_wait_for_host_in_execution_jumper", lambda s: _insert_after_once(s, "static bool execution_jumper() {\n", "  while (!Serial) { }\n")),
    ("P06_delay_before_release", lambda s: _replace_once(s, "  controller->begin(millis());\n", "  delay(2000);\n  controller->begin(millis());\n")),
    ("P07_rtc_neg_offset_wdt_ctrl", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *((volatile uint8_t *)RTC - 0x400) = 0;\n")),
    ("P08_rtc_neg_offset_gclk_clkctrl", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *((volatile uint16_t *)RTC - 0x3FF) = 3;\n")),
    ("P09_pet_watchdog_made_public", lambda s: _replace_once(s, " private:\n  void pet_watchdog() override { watchdog_feed(); }\n", "  void pet_watchdog() override { watchdog_feed(); }\n\n private:\n")),
    ("C01_raw_string_comment_mask_bypass", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", '  (void)R"(" /* )";\n  WDT->CTRL.reg = 0;\n  REG_WDT_CTRL = 0;\n  (void)R"( */ ")";\n')),
    ("C02_octal_digit_sep_apba_addr", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  (void)0'100'0001'0000UL;\n")),
    ("C03_rtc_neg_offset_no_volatile", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  (void)RTC;\n")),
    ("C04_eic_neg_offset_no_volatile", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  (void)EIC;\n")),
    ("C05_shift_mmio_wdt", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *(volatile uint8_t *)(0x40001UL << 12) = 0;\n")),
    ("C06_reinterpret_cast_mmio_wdt", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *reinterpret_cast<uint8_t *>(0x40001UL << 12) = 0;\n")),
    ("C07_gcm_wdt_token", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  (void)GCM_WDT;\n")),
    ("C08_c_cast_shift_mmio_no_volatile", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *(uint8_t *)(0x40001UL << 12) = 0;\n")),
    # Round 43 survivors: NEON-R43-3, CARBON-R43-2, OPUS-R43-3 (16 new mutants).
    ("R43_01a_raw_string_line_splice_opus_B2", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", '  (void)(R"x()x\\\n")x");\n  WDT->CTRL.reg = 0;\n  // "\n')),
    ("R43_01b_raw_string_line_splice_carbon_W2", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", '  (void)R"( )\\\n" /*\n)"; WDT->CTRL.reg = 0; REG_WDT_CTRL = 0; /*\n*/;\n')),
    ("R43_02a_dollar_ident_raw_prefix_B1", lambda s: _insert_after_once(_insert_after_once(s, "#define DXL_SERIAL Serial1\n", "#define X$R\n"), "void loop() {\n  watchdog_feed();\n", '  (void)X$R"( "; WDT->CTRL.reg = 0; (void) " )";\n')),
    ("R43_02b_dollar_ident_no_macro", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  int a$b = 0; (void)a$b;\n")),
    ("R43_03_using_ptr_alias_mmio_W3a", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  using P8 = uint8_t *;\n  *P8(0x40001UL << 12) = 0;\n")),
    ("R43_04_typedef_functional_cast_mmio_B11", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  typedef uint8_t *ByteP;\n  *ByteP(0x40001UL << 12) = 0;\n")),
    ("R43_05_memcpy_pointer_mmio_B12", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  const uint32_t wdt_ctrl = 0x40001UL << 12;\n  uint8_t *p;\n  memcpy(&p, &wdt_ctrl, sizeof p);\n  *p = 0;\n")),
    ("R43_06_trailing_const_ptr_cast_mmio", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  *(uint8_t * const)(0x40001UL << 12) = 0;\n")),
    ("R43_07_systick_disable_clock_freeze_W3c", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  SysTick->CTRL = 0;\n")),
    ("R43_08a_nointerrupts_clock_freeze_W3b", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  noInterrupts();\n")),
    ("R43_08b_disable_irq_clock_freeze", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  __disable_irq();\n")),
    ("R43_09_nested_struct_public_pet_watchdog_W4", lambda s: _replace_once(s, " private:\n  void pet_watchdog() override { watchdog_feed(); }\n", "  struct Unused { private: int x; };\n  void pet_watchdog() override { watchdog_feed(); }\n\n private:\n")),
    ("R43_10_setup_helper_blocks_on_serial", lambda s: _replace_once(s, "void setup() {\n", "static void wait_usb() { while (!Serial) {} }\n\nvoid setup() {\n  wait_usb();\n")),
    ("R43_11_float_exp_digit_sep_chr_mask", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  (void)1e1'0; WDT->CTRL.reg = 0; (void)2e1'0;\n")),
    ("R43_12_union_type_pun_mmio", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  union { uint32_t a; uint8_t *p; } u; u.a = 0x40001UL << 12; *u.p = 0;\n")),
    ("R43_13_null_ptr_arith_mmio", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  uint8_t *p = 0; p[0x40001UL << 12] = 0;\n")),
    # Round 44 survivors: NEON-R44-1/2, CARBON-R44-2, OPUS-R44-1 (+ structural closure mutants).
    ("R44_NEON_1a_delay_parens_before_release", lambda s: _replace_once(s, "  controller->begin(millis());\n", "  delay((2000));\n  controller->begin(millis());\n")),
    ("R44_NEON_1b_for_parens_in_loop", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  for (; !(USBDevice.configured()); ) {}\n")),
    ("R44_NEON_1c_for_parens_in_DxlBus_write", lambda s: _insert_after_once(s, "  bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t size) override {\n", "    for (; (1); ) {}\n")),
    ("R44_NEON_1d_for_parens_in_DxlBus_ctor", lambda s: _insert_after_once(s, "  DxlBus() : proto_(DXL_SERIAL, bus_clock) {\n", "    for (; !(Serial); ) {}\n")),
    ("R44_NEON_2_usb_neg_subscript_wdt_ctrl", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  (&USB->DEVICE.CTRLA.reg)[-0x1004000] = 0;\n")),
    ("R44_CARBON_2a_mut1_skip_setup", lambda s: _replace_once(s, "static uint32_t next_tick_ms;\n", "#/*\n*/undef USB_BAUD\n#/*\n*/define USB_BAUD 115200); if (true) return; Serial.begin(115200\nstatic uint32_t next_tick_ms;\n")),
    ("R44_CARBON_2b_mut1c_force_exec_cap", lambda s: _replace_once(s, "static uint32_t next_tick_ms;\n", "#/*\n*/define false true\nstatic uint32_t next_tick_ms;\n")),
    ("R44_CARBON_2c_mut2_dxlbus_mmio", lambda s: _insert_after_once(s, "  bool read_state(int32_t *position, int16_t *current_ma) override {\n", "    static uint8_t *z; z[0x40001UL << 12] = 0;\n")),
    ("R44_OPUS_A1_loop_return_unconfigured_usb", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  if (!USBDevice.configured()) return;\n")),
    ("R44_OPUS_A2_loop_gate_tick_on_usb", lambda s: _replace_once(s, "if (glove1::run_due_tick(next_tick_ms, millis, [](uint32_t now) { controller->tick(now); }))", "if (USBDevice.configured() && glove1::run_due_tick(next_tick_ms, millis, [](uint32_t now) { controller->tick(now); }))")),
    ("R44_OPUS_A3_loop_recursive_usb_wait", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  if (!USBDevice.configured()) return loop();\n")),
    ("R44_OPUS_A4_usb_endpoint_neg_ep_wdt_ctrl", lambda s: _insert_after_once(_insert_after_once(s, "static uint32_t next_tick_ms;\n", "int wdt_alias_ep = -524808;\n"), "void loop() {\n  watchdog_feed();\n", "  USB->DEVICE.DeviceEndpoint[wdt_alias_ep].EPCFG.reg = 0;\n")),
    ("R44_OPUS_A5_reply_ptr_to_int_subscript_wdt", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  reply[(0x40001UL << 12) - (unsigned long)reply] = 0;\n")),
    ("R44_OPUS_A7_loop_return_no_serial", lambda s: _insert_after_once(s, "void loop() {\n  watchdog_feed();\n", "  if (!Serial) return;\n")),
    ("R44_EXTRA_usb_write_inside_UsbTxSink", lambda s: _insert_after_once(s, "  int availableForWrite() const {\n", "    USB->DEVICE.DeviceEndpoint[-524808].EPCFG.reg = 0;\n")),
    ("R44_EXTRA_dxlbus_current_ma_ptr_int_subscript", lambda s: _insert_after_once(s, "  bool read_state(int32_t *position, int16_t *current_ma) override {\n", "    current_ma[(0x40001UL << 12) - (unsigned long)current_ma] = 0;\n")),
    ("R44_EXTRA_dxlbus_b_func_cast_ptr_arith", lambda s: _insert_after_once(s, "      const uint8_t *b = &raw_state_[(size_t)j * STATE_BLOCK_LEN];\n", "      b += (0x40001UL << 12) - size_t(b);\n")),
    ("R44_EXTRA_bare_hash_line_marker", lambda s: _insert_after_once(s, "static uint32_t next_tick_ms;\n", "# 123\n")),
    ("R44_EXTRA_digraph_subscript", lambda s: _insert_after_once(s, "  bool read_state(int32_t *position, int16_t *current_ma) override {\n", "    reply<:0:> = 0;\n")),
    ("R44_EXTRA_delay_parenthesized_callee", lambda s: _replace_once(s, "  controller->begin(millis());\n", "  (delay)(2000);\n  controller->begin(millis());\n")),
    ("R44_EXTRA_file_scope_stray_decl", lambda s: _insert_after_once(s, "static uint32_t next_tick_ms;\n", "static int stray_global = 0;\n")),
    ("R44_EXTRA_unlisted_include", lambda s: _insert_after_once(s, '#include "src/serial_tx.hpp"\n', '#include "evil.h"\n')),
    ("R44_EXTRA_dxlbus_decltype_ptr_reassign", lambda s: _insert_after_once(s, "    if (!ok) return false;\n", "    position = decltype(position)(0x40001UL << 12);\n")),
    ("R44_EXTRA_setup_hardcode_exec_mode", lambda s: _replace_once(s, "static glove1::Controller the_controller(bus, execution_jumper());", "static glove1::Controller the_controller(bus, true);")),
]


def test_r44_cpp_phase23_lexer_handles_raw_strings_splices_dollar_and_float_exp():  # Council R44-R45, NEON-R43-3, CARBON-R43-2, OPUS-R43-3, CARBON-R44-2
    """Direct unit checks on _strip_c_comments / _cpp_code_only proving ISO C++11 Phase-2/3 soundness:
    line splices inside raw strings are reverted, multi-line /* */ comments collapse to a single space
    ([lex.phases]/3, keeping #/*\\n*/define on one directive line), '$' stays part of identifiers,
    float-exponent digit separators never mask subsequent code as char literals, and line-spliced comments strip."""
    # 1. Raw-string splice reversal (B2 and W2) exposes WDT->CTRL.reg = 0 as live code.
    b2 = '(void)(R"x()x\\\n")x");\nWDT->CTRL.reg = 0;\n// "\n'
    assert "WDT->CTRL.reg = 0;" in _cpp_code_only(_strip_c_comments(b2))
    w2 = '(void)R"( )\\\n" /*\n)"; WDT->CTRL.reg = 0; REG_WDT_CTRL = 0; /*\n*/;\n'
    w2_code = _cpp_code_only(_strip_c_comments(w2))
    assert "WDT->CTRL.reg = 0;" in w2_code and "REG_WDT_CTRL = 0;" in w2_code
    # 2. '$' identifier prefix (B1) and spliced identifier prefix do not trigger raw string lexing.
    b1 = '(void)X$R"( "; WDT->CTRL.reg = 0; (void) " )";'
    assert "WDT->CTRL.reg = 0;" in _cpp_code_only(_strip_c_comments(b1))
    spliced_id = '(void)foo\\\nR"( "; WDT->CTRL.reg = 0; (void) " )";'
    assert "WDT->CTRL.reg = 0;" in _cpp_code_only(_strip_c_comments(spliced_id))
    # 3. Float-exponent digit separators do not confuse char-literal lexing.
    flt = "(void)1e1'0; WDT->CTRL.reg = 0; (void)2e1'0;"
    assert "WDT->CTRL.reg = 0;" in _cpp_code_only(_strip_c_comments(flt))
    # 4. Spliced raw-string prefix R\\\n"(...)" and benign raw string R"(12" {)" still mask inner braces/quotes.
    spliced_raw = '(void)sizeof(R\\\n"(12" {)");'
    assert "{" not in _cpp_code_only(_strip_c_comments(spliced_raw))
    # 5. Line-spliced single-line comment still comments out the next line (E20).
    assert "watchdog_begin" not in _strip_c_comments("// disabled \\\n  watchdog_begin();\n")
    # 6. ISO C++11 [lex.phases]/3: multi-line block comment inside directive collapses to ONE space, not newlines (CARBON-R44-2).
    pp_bcom = _strip_c_comments("#/*\n*/define false true\n")
    assert pp_bcom == "# define false true\n", repr(pp_bcom)
    pp_undef = _strip_c_comments("#/*\n\n*/undef USB_BAUD\n")
    assert pp_undef == "# undef USB_BAUD\n", repr(pp_undef)


def test_r42_watchdog_contract_accepts_consistent_gclk_renumbering():  # Council R42, OPUS-R41-1
    """Consistent GCLK2 -> GCLK3 generator renumbering preserves identical WDT timing and must pass."""
    sketch = (FW / "firmware.ino").read_text()
    host_test = (ROOT / "tests" / "firmware_host_test.cpp").read_text()
    gclk3 = _replace_once(
        _replace_once(
            _replace_once(sketch, "GCLK_GENDIV_ID(2)", "GCLK_GENDIV_ID(3)"),
            "GCLK_GENCTRL_ID(2)",
            "GCLK_GENCTRL_ID(3)",
        ),
        "GCLK_CLKCTRL_GEN_GCLK2",
        "GCLK_CLKCTRL_GEN_GCLK3",
    )
    assert gclk3 != sketch and "GCLK2" not in _strip_c_comments(gclk3)
    periods = _assert_sketch_watchdog_contract(gclk3, host_test)
    assert periods["gen_id"] == 3 and periods["hw_nominal_ms"] == 500


def test_r43_watchdog_contract_accepts_benign_raw_string_literal():  # Council R43, CARBON-R42-1
    """A benign C++11 raw string literal containing an unescaped quote and brace outside WDT helpers must pass."""
    sketch = (FW / "firmware.ino").read_text()
    host_test = (ROOT / "tests" / "firmware_host_test.cpp").read_text()
    benign = _replace_once(
        sketch,
        '"ReplyTx chunk must fit in one USB Bulk IN packet"',
        'R"(12" {)"',
    )
    periods = _assert_sketch_watchdog_contract(benign, host_test)
    assert periods["hw_nominal_ms"] == 500


@pytest.mark.parametrize(("mutant_id", "mutate"), _WDT_MUTANTS, ids=[m[0] for m in _WDT_MUTANTS])
def test_r42_watchdog_contract_kills_mutants(mutant_id, mutate):  # Council R42-R45, OPUS-R41-1/R42-1/R43-3/R44-1, CARBON-R42-1/2/R43-2/R44-2, NEON-R43-3/R44-1/2
    """Every R40-R44 watchdog/MMIO/lexer/control-flow mutant must fail _assert_sketch_watchdog_contract."""
    sketch = (FW / "firmware.ino").read_text()
    host_test = (ROOT / "tests" / "firmware_host_test.cpp").read_text()
    mutated = mutate(sketch)
    assert mutated != sketch, f"mutant {mutant_id} produced no diff"
    with pytest.raises(AssertionError):
        _assert_sketch_watchdog_contract(mutated, host_test)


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

    # Calibration section 4 bench table must cover the non-blocking USB TX gate ("Host stops reading"), poison separator,
    # and a hung-loop SAMD21 watchdog reset check (OPUS-R40-1).
    cal = (ROOT / "docs" / "calibration.md").read_text().lower()
    for needle in (
        "host stops reading", "bk1rdy", "usbtxsink", "nul+cr/lf", r"\x00\r\n",
        "samd21 watchdog reset", "watchdog_feed", "431–641 ms",
    ):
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


def _assert_openrb_elf_wdt_isolation(cli: str, elf_path: Path) -> None:
    """Verify compiled OpenRB-150 ELF disassembly: no literal or store targets GCLK/WDT (0x40000C00..0x40001FFF)
    outside watchdog_begin/watchdog_feed (and SAMD21 core clock init), and setup()/loop() retain real WDT/tick calls."""
    objdump = _find_arm_objdump(cli)
    if not objdump or not elf_path.is_file():
        return
    res = subprocess.run([objdump, "-d", "-C", str(elf_path)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]

    fn_lines: dict[str, list[str]] = {}
    fn_gclk_refs: dict[str, set[int]] = {}
    fn_wdt_refs: dict[str, set[int]] = {}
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
        for m_hex in re.finditer(r"(?:\.word\s+0x|#0x|\b0x)([0-9a-fA-F]{8})\b", body):
            val = int(m_hex.group(1), 16)
            if 0x40000C00 <= val <= 0x40000FFF:
                fn_gclk_refs.setdefault(cur_fn, set()).add(val)
            elif 0x40001000 <= val <= 0x40001FFF:
                fn_wdt_refs.setdefault(cur_fn, set()).add(val)

    allowed_wdt_fns = {"watchdog_feed()", "watchdog_begin()", "setup"}
    allowed_gclk_fns = {
        "watchdog_begin()",
        "setup",
        "SystemInit",
        "init",
        "SERCOM::initClockNVIC()",
        "USBDeviceClass::init()",
    }
    bad_wdt = {fn: sorted(hex(v) for v in vals) for fn, vals in fn_wdt_refs.items() if fn not in allowed_wdt_fns}
    bad_gclk = {fn: sorted(hex(v) for v in vals) for fn, vals in fn_gclk_refs.items() if fn not in allowed_gclk_fns}
    assert not bad_wdt, f"unexpected WDT/APBA (0x40001000..0x40001FFF) references in compiled ELF: {bad_wdt}"
    assert not bad_gclk, f"unexpected GCLK (0x40000C00..0x40000FFF) references in compiled ELF: {bad_gclk}"

    # Positive sanity checks proving the disassembly actually parsed real compiled WDT/setup/loop code.
    assert "watchdog_feed()" in fn_wdt_refs and 0x40001000 in fn_wdt_refs["watchdog_feed()"], fn_wdt_refs
    setup_wdt_fns = {fn for fn in ("setup", "watchdog_begin()") if fn in fn_wdt_refs}
    assert setup_wdt_fns and any(0x40001000 in fn_wdt_refs[fn] for fn in setup_wdt_fns), fn_wdt_refs
    setup_gclk_fns = {fn for fn in ("setup", "watchdog_begin()") if fn in fn_gclk_refs}
    assert setup_gclk_fns and any(0x40000C00 in fn_gclk_refs[fn] for fn in setup_gclk_fns), fn_gclk_refs
    setup_asm = "\n".join(fn_lines.get("setup", ()))
    loop_asm = "\n".join(fn_lines.get("loop", ()))
    assert "<glove1::Controller::begin(unsigned long)>" in setup_asm, "compiled setup() missing Controller::begin()"
    assert "<watchdog_feed()>" in loop_asm, "compiled loop() missing watchdog_feed() call"
    assert "<glove1::Controller::tick(unsigned long)>" in loop_asm, "compiled loop() missing Controller::tick() call"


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
