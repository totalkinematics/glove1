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
import json
import math
import os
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


@functools.lru_cache(maxsize=1)
def _toolchain_forbidden_macros() -> frozenset[str]:
    """Collect predefined and standard-header target/width macros from BOTH host CXX and OpenRB-150 ARM GCC
    (`-dM -E`), merged with a static baseline so Pillar C stays strict even when a toolchain is absent (OPUS-R51-1)."""
    macros: set[str] = {
        "__GNUC__", "__GNUC_MINOR__", "__clang__", "__clang_major__",
        "__arm__", "__thumb__", "__aarch64__", "__x86_64__", "__LP64__", "_LP64", "__ILP32__",
        "__APPLE__", "__linux__", "__cplusplus",
        "INT_FAST8_MAX", "INT_FAST16_MAX", "INT_FAST32_MAX", "INT_FAST64_MAX",
        "UINT_FAST8_MAX", "UINT_FAST16_MAX", "UINT_FAST32_MAX", "UINT_FAST64_MAX",
        "INT_LEAST8_MAX", "INT_LEAST16_MAX", "INT_LEAST32_MAX", "INT_LEAST64_MAX",
        "UINT_LEAST8_MAX", "UINT_LEAST16_MAX", "UINT_LEAST32_MAX", "UINT_LEAST64_MAX",
        "SIZE_MAX", "PTRDIFF_MAX", "PTRDIFF_MIN", "UINTPTR_MAX", "INTPTR_MAX", "INTPTR_MIN",
        "WCHAR_MAX", "WCHAR_MIN", "WINT_MAX", "WINT_MIN", "SIG_ATOMIC_MAX", "SIG_ATOMIC_MIN",
        "LONG_MAX", "LONG_MIN", "ULONG_MAX", "CHAR_MIN", "CHAR_MAX",
        "__LONG_MAX__", "__SIZE_MAX__", "__SIZE_TYPE__", "__PTRDIFF_TYPE__",
        "__INTPTR_TYPE__", "__UINTPTR_TYPE__", "__INT_FAST16_MAX__",
    }
    hdr_probe = (
        "#include <stdint.h>\n#include <stddef.h>\n#include <limits.h>\n"
        "#include <inttypes.h>\n#include <string.h>\n#include <math.h>\n"
    )
    cmds: list[list[str]] = []
    if CXX:
        cmds.append([CXX, "-std=c++17", "-dM", "-E", "-x", "c++", "-"])
    cli = shutil.which("arduino-cli")
    if cli:
        comp_path = _arduino_properties(cli).get("compiler.path")
        if comp_path:
            for name in ("arm-none-eabi-g++", "arm-none-eabi-g++.exe"):
                cand = Path(comp_path) / name
                if cand.is_file():
                    cmds.append([str(cand), "-std=gnu++11", "-mcpu=cortex-m0plus", "-mthumb", "-dM", "-E", "-x", "c++", "-"])
                    break
    for cmd in cmds:
        try:
            r = subprocess.run(cmd, input=hdr_probe, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode != 0:
            continue
        for line in r.stdout.splitlines():
            m = re.match(r"^#define\s+(\w+)", line)
            if m:
                macros.add(m.group(1))
    return frozenset(macros)


_AST_ARDUINO_STUB_HDR = r"""
#include <stdint.h>
#include <stddef.h>
static const int INPUT_PULLUP = 2;
static const int OUTPUT = 1;
static const int LOW = 0;
static const int HIGH = 1;
static const int LED_BUILTIN = 32;
#define BDPIN_DXL_PWR_EN 31
static const uint32_t EPX_SIZE = 64;
static const uint8_t USB_EPT_NUM = 8;
static inline void pinMode(int, int) {}
static inline void digitalWrite(int, int) {}
static inline int digitalRead(int) { return HIGH; }
static inline void delay(uint32_t) {}
static inline uint32_t millis() { return 0; }
static inline uint32_t micros() { return 0; }
struct _AstStream {
  void begin(uint32_t) {}
  int available() { return 0; }
  int read() { return -1; }
  size_t write(const uint8_t *, size_t n) { return n; }
  void flush() {}
};
static _AstStream Serial, Serial1;
struct _AstUsbDev { bool configured() { return true; } };
static _AstUsbDev USBDevice;
struct _AstUsbEp {
  struct { struct { uint8_t EPTYPE1; } bit; } EPCFG;
  struct { struct { uint8_t BK1RDY; } bit; } EPSTATUS;
};
struct _AstUsbReg { struct { _AstUsbEp DeviceEndpoint[8]; } DEVICE; };
static _AstUsbReg _ast_usb_reg;
static _AstUsbReg *const USB = &_ast_usb_reg;
struct _AstGclk {
  struct { struct { uint8_t SYNCBUSY; } bit; } STATUS;
  struct { uint32_t reg; } GENDIV, GENCTRL;
  struct { uint16_t reg; } CLKCTRL;
};
static _AstGclk _ast_gclk_reg;
static _AstGclk *const GCLK = &_ast_gclk_reg;
static inline uint32_t GCLK_GENDIV_ID(uint32_t v) { return v; }
static inline uint32_t GCLK_GENDIV_DIV(uint32_t v) { return v << 8; }
static inline uint32_t GCLK_GENCTRL_ID(uint32_t v) { return v; }
static const uint32_t GCLK_GENCTRL_GENEN = 1u << 16;
static const uint32_t GCLK_GENCTRL_SRC_OSCULP32K = 3u << 8;
static const uint32_t GCLK_GENCTRL_DIVSEL = 1u << 20;
static const uint16_t GCLK_CLKCTRL_ID_WDT = 3u;
static const uint16_t GCLK_CLKCTRL_CLKEN = 1u << 14;
static const uint16_t GCLK_CLKCTRL_GEN_GCLK2 = 2u << 8;
struct _AstWdt {
  struct { struct { uint8_t SYNCBUSY; } bit; } STATUS;
  struct { uint8_t reg; } CONFIG, CLEAR;
  struct { uint8_t reg; struct { uint8_t ENABLE; } bit; } CTRL;
};
static _AstWdt _ast_wdt_reg;
static _AstWdt *const WDT = &_ast_wdt_reg;
static const uint8_t WDT_CONFIG_PER_512 = 6u;
static const uint8_t WDT_CTRL_ENABLE = 2u;
static const uint8_t WDT_CLEAR_CLEAR_KEY = 0xA5u;
"""


def _find_clang_cxx() -> str | None:
    """Return a Clang C++ compiler supporting `-Xclang -ast-dump=json`, or None if unavailable."""
    for cand in (shutil.which("clang++"), CXX):
        if not cand:
            continue
        try:
            ver = subprocess.run([cand, "--version"], capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            continue
        if ver.returncode == 0 and "clang" in (ver.stdout + ver.stderr).lower():
            return cand
    return None


def _assert_pillar_c_clang_ast_guards(fw_dir: Path) -> None:
    """Compiler-backed Pillar C Clang AST verifier (NEON-R52-1, CARBON-R52-1, OPUS-R52-1, NEON-R53-1, CARBON-R53-1):
    Parses the resolved C++17 AST of ALL 5 firmware source files (`firmware.ino`, `src/controller.h`,
    `src/controller.cpp`, `src/dxl2.h`, `src/serial_tx.hpp`) using stateful pre-order `last_file` tracking
    matching Clang `JSONNodeDumper::writeBareSourceLocation` (preferring `expansionLoc` over `spellingLoc`
    for macro expansions), asserts a mandatory visited symbol set in every firmware file, and fails closed on ANY:
      - LP64-vs-ILP32 width-divergent type (`long`, `unsigned long`, `size_t`, `ssize_t`, `ptrdiff_t`,
        `intptr_t`, `uintptr_t`, `long double`) except explicit `(uint32_t)sizeof <fixed char/uint8 array>`
        and Arduino/Stream `write(const uint8_t*, size_t)` boundary calls immediately narrowed to `uint32_t`;
      - Pointer-minus-pointer subtraction (`ptrdiff_t`, closing `(&JOINTS[1] - &JOINTS[0])` probes);
      - `PointerToIntegral` or `IntegralToPointer` casts;
      - `alignof` or `sizeof` on anything other than a constant-size `char`/`uint8_t` array;
      - `__builtin_*` function calls;
      - Class/function template specializations beyond the exact allowlisted templates, overloaded
        free functions / class methods / constructors / function templates, `UsingDecl`/`UsingDirectiveDecl`,
        or `CXXConversionDecl` (preventing `unsigned int` vs `uint32_t`/`unsigned long` LP64-vs-ARM32 oracles)."""
    clang = _find_clang_cxx()
    if not clang:
        pytest.skip("clang++ not installed: Pillar C Clang AST unchecked")
    fw_real = str(fw_dir.resolve())
    with tempfile.TemporaryDirectory(prefix="glove1_ast_") as td:
        td_path = Path(td)
        driver = td_path / "ast_check.cpp"
        driver.write_text(
            _AST_ARDUINO_STUB_HDR
            + '#include "src/controller.cpp"\n'
            + '#include "firmware.ino"\n'
            + "template class dxl2::Transport<decltype(DXL_SERIAL), ArduinoClock>;\n"
            + "void _ast_force_instantiate() {\n"
            + "  setup();\n"
            + "  loop();\n"
            + "  uint8_t dummy_b[4] = {};\n"
            + "  (void)dxl2::build_packet(1, 2, dummy_b, 1, dummy_b, 4);\n"
            + "  glove1::ReplyTx rtx; UsbTxSink sk; rtx.send_line(\"OK\", 0); rtx.pump(sk, 0);\n"
            + "}\n",
            encoding="utf-8",
        )
        r = subprocess.run(
            [
                clang,
                "-std=c++17",
                "-fsyntax-only",
                "-Werror=unknown-attributes",
                "-Xclang",
                "-ast-dump=json",
                "-I",
                str(fw_dir),
                str(driver),
            ],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"Pillar C Clang AST check failed to parse firmware/:\n{r.stderr[-3000:]}"
        root = json.loads(r.stdout)

    def _is_lp64_divergent_type(ts: str) -> bool:
        if not ts:
            return False
        s = re.sub(r"\b(?:unsigned\s+|signed\s+)?long\s+long\b", "I64", ts)
        return bool(
            re.search(
                r"\b(?:size_t|ssize_t|ptrdiff_t|intptr_t|uintptr_t|long\s+double|unsigned\s+long|signed\s+long|long)\b",
                s,
            )
        )

    def _is_fixed_byte_array_type(ts: str) -> bool:
        return bool(re.match(r"^(?:const\s+)?(?:char|unsigned char|uint8_t)\s*\[\d+\]$", ts.strip()))

    def _is_write_member_call(node: dict) -> bool:
        if node.get("kind") != "CXXMemberCallExpr":
            return False
        inner = node.get("inner") or []
        if not inner:
            return False
        callee = inner[0]
        return callee.get("kind") == "MemberExpr" and callee.get("name") == "write"

    violations: list[str] = []
    seen_callables: dict[tuple[str, str], str] = {}
    seen_fn_tmpls: dict[tuple[str, str], object] = {}
    visited_symbols: dict[str, set[str]] = {}
    tmpl_defined_methods: dict[tuple[str, str], set[str]] = {}
    instantiated_methods: dict[tuple[str, str], set[str]] = {}
    fn_tmpl_instantiated: dict[tuple[str, str], bool] = {}
    bdpin_pwr_calls: set[str] = set()
    last_file: str | None = None

    def _consume_sloc(sloc: object) -> tuple[str | None, object]:
        nonlocal last_file
        if not isinstance(sloc, dict) or not sloc:
            return None, None
        if "file" in sloc:
            last_file = str(Path(sloc["file"]).resolve())
        if "spellingLoc" in sloc or "expansionLoc" in sloc:
            spl = sloc.get("spellingLoc")
            exp = sloc.get("expansionLoc")
            # Clang JSONNodeDumper writes spellingLoc first and expansionLoc second; prefer expansionLoc
            # for ownership so config.h macros expanded inside firmware.ino stay owned by firmware.ino.
            if isinstance(spl, dict) and "file" in spl:
                last_file = str(Path(spl["file"]).resolve())
            if isinstance(exp, dict):
                if "file" in exp:
                    last_file = str(Path(exp["file"]).resolve())
                return last_file, exp.get("line")
            return last_file, spl.get("line") if isinstance(spl, dict) else None
        return last_file, sloc.get("line")

    def _walk(
        node: object,
        parent: dict | None,
        grandparent: dict | None,
        record_ctx: str | None,
        ns_chain: tuple[str, ...],
        class_tmpl_ctx: str | None = None,
        class_spec_ctx: str | None = None,
    ) -> None:
        if not isinstance(node, dict):
            return
        kind = node.get("kind", "")
        nid = node.get("id", "")
        nname = node.get("name", "")

        loc_f, loc_line = _consume_sloc(node.get("loc"))
        rng = node.get("range")
        beg_f, beg_line = (None, None)
        if isinstance(rng, dict):
            beg_f, beg_line = _consume_sloc(rng.get("begin"))
            _consume_sloc(rng.get("end"))
        eff_file = loc_f or beg_f or last_file
        line_no = loc_line if loc_line is not None else (beg_line if beg_line is not None else "?")

        in_fw = eff_file is not None and eff_file.startswith(fw_real + "/") and not eff_file.endswith("/config.h")
        if in_fw and not node.get("isImplicit"):
            rel_f = Path(eff_file).relative_to(fw_real).as_posix()
            tinfo = node.get("type") or {}
            qt = tinfo.get("qualType", "")
            dqt = tinfo.get("desugaredQualType", qt)

            if kind in ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXRecordDecl", "VarDecl") and nname:
                visited_symbols.setdefault(rel_f, set()).add(nname)

            # 0. Reject C++11/GNU/Clang attribute nodes (`[[gnu::weak]]`, `[[gnu::constructor]]`,
            #    `[[gnu::optimize(...)]]`, `alignas`, etc.) anywhere in firmware/ (closes NEON-R55-4).
            #    Ignore Clang's built-in implicit declarations (e.g. implicit `operator new`).
            if (
                kind.endswith("Attr")
                and kind not in ("OverrideAttr",)
                and not (parent is not None and parent.get("isImplicit"))
            ):
                violations.append(f"{rel_f}:{line_no}: forbidden C++/compiler attribute {kind}")

            # Track every class-template member definition vs concrete instantiated specialization body so
            # uninstantiated template methods (e.g. `dxl2::Transport::idle_wait_pending()`) can never hide
            # dependent-type pointer subtractions or LP64-divergent types (closes NEON-R55-4).
            has_body = any(isinstance(ch, dict) and ch.get("kind") == "CompoundStmt" for ch in (node.get("inner") or []))
            if kind in ("CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl") and nname and has_body:
                norm_m = nname.split("<", 1)[0]
                if class_spec_ctx is not None:
                    instantiated_methods.setdefault((rel_f, class_spec_ctx), set()).add(norm_m)
                elif class_tmpl_ctx is not None:
                    tmpl_defined_methods.setdefault((rel_f, class_tmpl_ctx), set()).add(norm_m)
            if kind == "FunctionTemplateDecl" and nname:
                body_children = [
                    ch for ch in (node.get("inner") or [])
                    if isinstance(ch, dict)
                    and ch.get("kind") in ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl")
                    and any(isinstance(gc, dict) and gc.get("kind") == "CompoundStmt" for gc in (ch.get("inner") or []))
                ]
                if len(body_children) >= 2:
                    fn_tmpl_instantiated[(rel_f, nname)] = True
                else:
                    fn_tmpl_instantiated.setdefault((rel_f, nname), False)

            # 1. Pointer subtraction (ptrdiff_t) — closes `(&JOINTS[1] - &JOINTS[0])` probes.
            if kind == "BinaryOperator" and node.get("opcode") == "-":
                inner = node.get("inner") or []
                if len(inner) == 2:
                    lt = (inner[0].get("type") or {}).get("desugaredQualType") or (inner[0].get("type") or {}).get("qualType", "")
                    rt = (inner[1].get("type") or {}).get("desugaredQualType") or (inner[1].get("type") or {}).get("qualType", "")
                    if "*" in lt and "*" in rt:
                        violations.append(f"{rel_f}:{line_no}: pointer subtraction ({lt} - {rt}) produces ptrdiff_t")

            # 2. Pointer<->integer casts.
            if kind in ("CStyleCastExpr", "CXXStaticCastExpr", "CXXReinterpretCastExpr", "CXXFunctionalCastExpr", "ImplicitCastExpr"):
                ck = node.get("castKind", "")
                if ck in ("PointerToIntegral", "IntegralToPointer"):
                    violations.append(f"{rel_f}:{line_no}: forbidden {ck} cast to {qt!r}")

            # 3. sizeof / alignof: ONLY `sizeof` on constant-size char/uint8_t arrays cast directly to uint32_t.
            if kind == "UnaryExprOrTypeTraitExpr":
                trait_name = nname
                arg_t = (node.get("argType") or {}).get("desugaredQualType") or (node.get("argType") or {}).get("qualType", "")
                if not arg_t and (node.get("inner") or []):
                    ch0 = node["inner"][0]
                    arg_t = (ch0.get("type") or {}).get("desugaredQualType") or (ch0.get("type") or {}).get("qualType", "")
                parent_ok = (
                    parent is not None
                    and parent.get("kind") == "ImplicitCastExpr"
                    and grandparent is not None
                    and grandparent.get("kind") == "CStyleCastExpr"
                    and (grandparent.get("type") or {}).get("qualType") == "uint32_t"
                ) or (
                    parent is not None
                    and parent.get("kind") == "CStyleCastExpr"
                    and (parent.get("type") or {}).get("qualType") == "uint32_t"
                )
                if trait_name != "sizeof" or not _is_fixed_byte_array_type(arg_t) or not parent_ok:
                    violations.append(
                        f"{rel_f}:{line_no}: forbidden {trait_name}({arg_t!r}) (parent={parent.get('kind') if parent else None})"
                    )

            # 4. Builtin calls (`__builtin_clzl`, `__builtin_popcountl`, etc.) and positive AST presence check for
            #    `#if defined(BDPIN_DXL_PWR_EN)` in `firmware.ino` (NEON-R54-3).
            if kind == "CallExpr":
                inner = node.get("inner") or []
                if inner:
                    callee_txt = json.dumps(inner[0])
                    if "__builtin_" in callee_txt:
                        violations.append(f"{rel_f}:{line_no}: forbidden compiler builtin call")
                    if rel_f == "firmware.ino" and len(inner) >= 2:
                        c0 = inner[0]
                        while isinstance(c0, dict) and c0.get("kind") == "ImplicitCastExpr" and (c0.get("inner") or []):
                            c0 = c0["inner"][0]
                        cname = (c0.get("referencedDecl") or {}).get("name", "") if isinstance(c0, dict) else ""
                        if cname in ("pinMode", "digitalWrite"):
                            a0 = inner[1]
                            while isinstance(a0, dict) and a0.get("kind") == "ImplicitCastExpr" and (a0.get("inner") or []):
                                a0 = a0["inner"][0]
                            if isinstance(a0, dict) and a0.get("kind") == "IntegerLiteral" and a0.get("value") == "31":
                                bdpin_pwr_calls.add(cname)

            # 5. Template specializations, using-decl overload smuggling, conversion operators, deduction guides,
            #    user-defined overloaded operators (closing NEON-R54-2 cross-kind member+free `operator+` oracle),
            #    and free-function / class-method / constructor overloading (blocks LP64-vs-ARM32 oracles).
            if kind == "ClassTemplatePartialSpecializationDecl":
                violations.append(f"{rel_f}:{line_no}: forbidden template partial specialization {nname!r}")
            if kind == "ClassTemplateSpecializationDecl" and nname not in ("Transport",):
                violations.append(f"{rel_f}:{line_no}: forbidden template specialization {nname!r}")
            if kind in ("UsingDecl", "UsingDirectiveDecl", "CXXConversionDecl", "CXXDeductionGuideDecl"):
                violations.append(f"{rel_f}:{line_no}: forbidden {kind} {nname!r}")
            is_lambda_call_op = (
                kind == "CXXMethodDecl"
                and nname == "operator()"
                and parent is not None
                and parent.get("kind") == "CXXRecordDecl"
                and bool((parent.get("definitionData") or {}).get("isLambda"))
                and grandparent is not None
                and grandparent.get("kind") == "LambdaExpr"
            )
            if (
                kind in ("FunctionDecl", "CXXMethodDecl", "FunctionTemplateDecl")
                and nname.startswith("operator")
                and not is_lambda_call_op
            ):
                violations.append(f"{rel_f}:{line_no}: forbidden user-defined operator {kind} {nname!r}")
            if kind == "FunctionTemplateDecl" and nname:
                inner_decls = [
                    ch for ch in (node.get("inner") or [])
                    if isinstance(ch, dict) and ch.get("kind") in ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl")
                ]
                is_member_tmpl = any(ch.get("kind") in ("CXXMethodDecl", "CXXConstructorDecl") for ch in inner_decls)
                owner_t = (node.get("parentDeclContextId") or record_ctx or rel_f) if is_member_tmpl else ""
                tkey = (owner_t, nname)
                if tkey in seen_fn_tmpls:
                    violations.append(f"{rel_f}:{line_no}: forbidden overloaded function template {nname!r}")
                seen_fn_tmpls[tkey] = line_no
                if (owner_t, nname) in seen_callables or (not is_member_tmpl and ("", nname) in seen_callables):
                    violations.append(f"{rel_f}:{line_no}: forbidden template/non-template overload {nname!r}")
            if kind in ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl") and nname:
                if node.get("explicitSpecialization"):
                    violations.append(f"{rel_f}:{line_no}: forbidden explicit function template specialization {nname!r}")
                # Deduplicate declaration + definition with identical signature; skip implicit template instantiations
                # of allowlisted function templates (`run_due_tick`, `pump`), and reject ALL distinct overloads
                # across free functions (globally across namespaces to block ADL), cross-kind operators, class methods,
                # and constructors.
                if parent is None or parent.get("kind") != "FunctionTemplateDecl":
                    if kind == "FunctionDecl" or (nname.startswith("operator") and not is_lambda_call_op):
                        owner_c = ""
                    else:
                        owner_c = node.get("parentDeclContextId") or record_ctx or rel_f
                    sig_key = (owner_c, nname)
                    if sig_key in seen_callables and seen_callables[sig_key] != qt:
                        violations.append(
                            f"{rel_f}:{line_no}: forbidden overloaded {kind} {nname!r}: {seen_callables[sig_key]!r} vs {qt!r}"
                        )
                    if (owner_c, nname) in seen_fn_tmpls or (kind == "FunctionDecl" and ("", nname) in seen_fn_tmpls):
                        violations.append(f"{rel_f}:{line_no}: forbidden template/non-template overload {nname!r}")
                    seen_callables[sig_key] = qt

            # 6. LP64-vs-ILP32-divergent types anywhere in firmware/ AST (strictly excluding the 2 exact seams).
            if _is_lp64_divergent_type(qt) or _is_lp64_divergent_type(dqt):
                allow_node = False
                # Seam A: `(uint32_t)sizeof <fixed byte array>`
                if kind == "UnaryExprOrTypeTraitExpr" and nname == "sizeof":
                    allow_node = True
                # Seam B: Arduino/Stream `write(const uint8_t*, size_t)` call returning `size_t` (discarded or cast to uint32_t)
                # and its implicit `uint32_t -> size_t` argument conversion.
                elif _is_write_member_call(node):
                    pkind = parent.get("kind") if parent else ""
                    if pkind in ("CompoundStmt", "IfStmt", "ForStmt", "WhileStmt"):
                        allow_node = True
                    elif pkind == "ImplicitCastExpr" and grandparent is not None and grandparent.get("kind") == "CStyleCastExpr" and (grandparent.get("type") or {}).get("qualType") == "uint32_t":
                        allow_node = True
                    elif pkind == "CStyleCastExpr" and (parent.get("type") or {}).get("qualType") == "uint32_t":
                        allow_node = True
                elif kind == "ImplicitCastExpr" and parent is not None and _is_write_member_call(parent) and node.get("castKind") == "IntegralCast":
                    inner = node.get("inner") or []
                    src_qt = (inner[0].get("type") or {}).get("qualType", "") if inner else ""
                    if src_qt in ("uint32_t", "const uint32_t"):
                        allow_node = True
                elif kind == "MemberExpr" and nname == "write" and parent is not None and _is_write_member_call(parent):
                    allow_node = True
                elif kind == "ImplicitCastExpr" and parent is not None and parent.get("kind") == "CStyleCastExpr" and (parent.get("type") or {}).get("qualType") == "uint32_t":
                    inner = node.get("inner") or []
                    if inner and (_is_write_member_call(inner[0]) or inner[0].get("kind") == "UnaryExprOrTypeTraitExpr"):
                        allow_node = True
                if not allow_node:
                    violations.append(
                        f"{rel_f}:{line_no}: LP64/ILP32-divergent AST type {qt!r} (desugared {dqt!r}) on {kind} {nname!r}"
                    )

        next_rec = nid if kind in ("CXXRecordDecl", "ClassTemplateSpecializationDecl") else record_ctx
        next_ns = ns_chain + (nname or "<anon>",) if kind == "NamespaceDecl" else ns_chain
        next_tmpl = nname if kind == "ClassTemplateDecl" else class_tmpl_ctx
        next_spec = nname if kind == "ClassTemplateSpecializationDecl" else class_spec_ctx
        for ch in node.get("inner") or []:
            _walk(ch, node, parent, next_rec, next_ns, next_tmpl, next_spec)

    _walk(root, None, None, None, ())
    expected_symbols: dict[str, set[str]] = {
        "firmware.ino": {
            "watchdog_begin", "watchdog_feed", "ArduinoClock", "DxlBus",
            "UsbTxSink", "execution_jumper", "setup", "loop",
        },
        "src/controller.h": {"Bus", "Controller", "pump"},
        "src/controller.cpp": {"Controller", "begin", "configure", "feed", "handle", "limit", "release", "tick"},
        "src/dxl2.h": {"build_packet", "crc16_update", "Transport", "rx_status", "sync_read", "sync_write", "idle_wait_pending"},
        "src/serial_tx.hpp": {"advance_tick_deadline", "run_due_tick", "ReplyTx", "send_line", "pump"},
    }
    for rel_f, req_syms in expected_symbols.items():
        got_syms = visited_symbols.get(rel_f, set())
        assert got_syms, f"Pillar C Clang AST visited 0 declarations in firmware/{rel_f}"
        missing = sorted(req_syms - got_syms)
        assert not missing, f"Pillar C Clang AST missed required declarations in firmware/{rel_f}: {missing}"
    for (rel_f, tmpl_name), defined_set in sorted(tmpl_defined_methods.items()):
        inst_set = instantiated_methods.get((rel_f, tmpl_name), set())
        uninst = sorted(defined_set - inst_set)
        assert not uninst, (
            f"Pillar C Clang AST found uninstantiated template member bodies in firmware/{rel_f} ({tmpl_name}): {uninst}"
        )
    for (rel_f, fn_name), was_inst in sorted(fn_tmpl_instantiated.items()):
        assert was_inst, (
            f"Pillar C Clang AST found uninstantiated function template body in firmware/{rel_f}: {fn_name}"
        )
    assert bdpin_pwr_calls >= {"pinMode", "digitalWrite"}, (
        f"Pillar C Clang AST failed to parse #if defined(BDPIN_DXL_PWR_EN) block in firmware/firmware.ino: "
        f"saw {sorted(bdpin_pwr_calls)}"
    )
    assert not violations, "Pillar C Clang AST guard violations:\n" + "\n".join(violations[:30])


def _assert_pillar_c_source_guards(fw_dir: Path = FW) -> None:
    """Close the Pillar A <-> Pillar B preprocessor & target-width seam (R46-R53):
    - Every C/C++/Arduino file under firmware/ (other than generated config.h) must be explicitly allowlisted.
    - Exact per-file allowlists for `#include`, conditional-compilation directives, and `#define`/`#undef`.
    - Dynamic toolchain/standard-header macro allowlist + total ban on reserved `__*` identifiers (catching
      `__builtin_clzl`, `__builtin_popcountl`, `INT_FAST16_MAX`, `__GNUC__`, `__SIZE_TYPE__`, etc.).
    - Zero-tolerance ban on LP64/ILP32-sensitive `size_t`, `long`, `L`/`UL` literals, `strlen`, and unsuffixed
      decimal literals >= 2^31; exact whole-line allowlist for `sizeof`, `template`, `decltype`, `auto`, and
      `reinterpret_cast`.
    - Compiler-backed Clang JSON AST verification (`_assert_pillar_c_clang_ast_guards`) proving zero
      LP64-vs-ILP32-divergent types, pointer subtractions, pointer<->int casts, or builtins across all 5 files."""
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
    allowed_includes: dict[str, list[str]] = {
        "firmware.ino": [
            '#include "config.h"',
            '#include "src/controller.h"',
            '#include "src/dxl2.h"',
            '#include "src/serial_tx.hpp"',
        ],
        "src/controller.cpp": [
            '#include "controller.h"',
        ],
        "src/controller.h": [
            "#include <stdint.h>",
            '#include "../config.h"',
        ],
        "src/dxl2.h": [
            "#include <stdint.h>",
        ],
        "src/serial_tx.hpp": [
            "#include <stdint.h>",
            '#include "../config.h"',
        ],
    }
    allowed_pragmas: dict[str, list[str]] = {
        "firmware.ino": [],
        "src/controller.cpp": ["#pragma STDC FP_CONTRACT OFF"],
        "src/controller.h": ["#pragma once"],
        "src/dxl2.h": ["#pragma once"],
        "src/serial_tx.hpp": ["#pragma once"],
    }
    allowed_toolchain_macros: dict[str, frozenset[str]] = {
        "firmware.ino": frozenset(),
        "src/controller.cpp": frozenset({"__clang__"}),
        "src/controller.h": frozenset(),
        "src/dxl2.h": frozenset(),
        "src/serial_tx.hpp": frozenset(),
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
        r"|\b(?:alignof|_Alignof|alignas|_Alignas|UINTPTR_MAX|INTPTR_MAX|SIZE_MAX|PTRDIFF_MAX|LONG_MAX|ULONG_MAX"
        r"|__arm__|__thumb__|__ARM_\w*|__x86_64__|__aarch64__|__APPLE__|__linux__"
        r"|__attribute__|__asm__|__asm|asm|volatile|uintptr_t|intptr_t|ssize_t|ptrdiff_t|numeric_limits"
        r"|_Pragma|typedef|using|union|static_cast|const_cast|dynamic_cast|typeid|offsetof"
        r"|memcpy|memmove|memset|strnlen|strspn|strcspn"
        r"|u?int_(?:fast|least)(?:8|16|32|64)_t|u?intmax_t|wchar_t|wint_t|sig_atomic_t|max_align_t"
        r"|nullptr_t|off_t|time_t|clock_t"
        r"|__\w+_(?:MAX|MIN|WIDTH|SIZEOF)\w*)\b"
        r"|\bstd\s*::"
        r"|\.(?:pre)?init_array\b"
        r"|\[\["
        r"|<:"
        r"|\?\?\("
        r"|%:"
        r"|\?\?=)"
    )
    neg_width_probe_re = re.compile(
        r"(?:\(\s*(?:size_t|ssize_t|ptrdiff_t|unsigned\s+long|signed\s+long|long|uintptr_t|intptr_t)\s*\)\s*(?:\(\s*[-~]\s*\d+\s*\)|[-~]\s*\d+)"
        r"|~\s*\(?\s*(?:\(\s*(?:size_t|ssize_t|ptrdiff_t|unsigned\s+long|signed\s+long|long|uintptr_t|intptr_t)\s*\)|(?:size_t|ssize_t|ptrdiff_t)\s*\()"
        r"|\b(?:size_t|ssize_t|ptrdiff_t)\s*\(\s*[-~]\s*\d+\s*\)"
        r"|\bstatic_cast\s*<\s*(?:size_t|ssize_t|ptrdiff_t|unsigned\s+long|signed\s+long|long|uintptr_t|intptr_t)\s*>\s*\(\s*[-~]\s*\d+\s*\)"
        r"|(?:(?:\(\s*size_t\s*\)\s*0|\bsize_t\s*\(\s*0\s*\)|\bstatic_cast\s*<\s*size_t\s*>\s*\(\s*0\s*\))\s*-\s*1\b))"
    )
    func_ptr_deref_re = re.compile(r"\b[A-Za-z_]\w*\s*\([^()]*\)\s*->")
    reserved_dunder_re = re.compile(r"\b__\w*\b")
    sizeof_re = re.compile(r"\bsizeof\b")
    allowed_sizeof_lines: dict[str, list[str]] = {
        "firmware.ino": [
            "if (controller->pump(Serial, cmd_now, reply, (uint32_t)sizeof reply)) {",
        ],
        "src/controller.cpp": [
            "} while (v && n < (int)(uint32_t)sizeof tmp);",
            "} else if (line_len_ + 1u < (uint32_t)sizeof line_) {",
            'while (line_len < (uint32_t)sizeof line_ && line[line_len] != "") line_len++;',
            "if (line_len >= (uint32_t)sizeof line_) {",
        ],
        "src/controller.h": [],
        "src/dxl2.h": [
            "const uint32_t n = build_packet(id, INST_WRITE, params, (uint32_t)(2u + size), tx, (uint32_t)sizeof tx);",
            "const uint32_t n = build_packet(id, INST_READ, params, (uint32_t)sizeof params, tx, (uint32_t)sizeof tx);",
            "const uint32_t n = build_packet(BROADCAST_ID, INST_SYNC_READ, params, (uint32_t)(4u + count), tx, (uint32_t)sizeof tx);",
            "const uint32_t n = build_packet(BROADCAST_ID, INST_SYNC_WRITE, params, p, tx, (uint32_t)sizeof tx);",
        ],
        "src/serial_tx.hpp": [],
    }
    c_ptr_cast_re = re.compile(r"\(\s*[^()]*\*\s*(?:(?:const|volatile)\s*)*\)")
    long_type_re = re.compile(r"\b(?:unsigned\s+long|signed\s+long|long)\b")
    allowed_long_lines: dict[str, list[str]] = {rel: [] for rel in allowed_conds}
    size_t_re = re.compile(r"\bsize_t\b")
    allowed_size_t_lines: dict[str, list[str]] = {rel: [] for rel in allowed_conds}
    strlen_re = re.compile(r"\bstrlen\b")
    allowed_strlen_lines: dict[str, list[str]] = {rel: [] for rel in allowed_conds}
    template_re = re.compile(r"\btemplate\b")
    allowed_template_lines: dict[str, list[str]] = {
        "firmware.ino": [],
        "src/controller.cpp": [],
        "src/controller.h": ["template <class Source>"],
        "src/dxl2.h": ["template <class Port, class Clock>"],
        "src/serial_tx.hpp": [
            "template <typename NowFn, typename TickFn>",
            "template <class Sink>",
        ],
    }
    decltype_re = re.compile(r"\bdecltype\b")
    allowed_decltype_lines: dict[str, list[str]] = {
        "firmware.ino": ["dxl2::Transport<decltype(DXL_SERIAL), ArduinoClock> proto_;"],
        "src/controller.cpp": [],
        "src/controller.h": [],
        "src/dxl2.h": [],
        "src/serial_tx.hpp": [],
    }
    auto_re = re.compile(r"\bauto\b")
    allowed_auto_lines: dict[str, list[str]] = {
        "firmware.ino": [],
        "src/controller.cpp": [
            "auto read_back = [&]() {",
            "auto right = [&]() {",
        ],
        "src/controller.h": [],
        "src/dxl2.h": [],
        "src/serial_tx.hpp": [],
    }
    long_lit_re = re.compile(r"\b(?:0[xX][0-9a-fA-F]+|\d+)[uU]?[lL](?![lL])\b")
    allowed_long_lits: dict[str, list[str]] = {rel: [] for rel in allowed_conds}
    unsuffixed_dec_re = re.compile(r"(?<![.\w])([1-9]\d{9,})(?![.\w])")
    reinterpret_kw_re = re.compile(r"\breinterpret_cast\b")
    reinterpret_re = re.compile(r"\breinterpret_cast\s*<[^>]+>\s*\([^)]*\)")
    allowed_reinterpret: dict[str, list[str]] = {
        "firmware.ino": [],
        "src/controller.cpp": [],
        "src/controller.h": [],
        "src/dxl2.h": [],
        "src/serial_tx.hpp": ["reinterpret_cast<const uint8_t *>(buf_ + head_)"],
    }
    forbidden_macros = _toolchain_forbidden_macros()
    for rel, exp_conds in allowed_conds.items():
        # Collapse backslash line continuations (C++ Phase 2) before comment stripping (Phase 3) so split
        # directives/comments cannot hide from Pillar C guards.
        raw_src = re.sub(r"\\\r?\n", "", (fw_dir / rel).read_text())
        text = _strip_cpp_comments(raw_src)
        code = _strip_cpp_strings(text)
        conds: list[str] = []
        defines: list[str] = []
        includes: list[str] = []
        pragmas: list[str] = []
        non_preproc_lines: list[str] = []
        clang_blocks: list[tuple[bool, list[str]]] = []
        seen_nonempty_before = False
        clang_depth = 0
        clang_prior = False
        cur_clang_body: list[str] | None = None
        for raw_line, code_line in zip(text.splitlines(), code.splitlines()):
            m = re.match(r"^\s*#\s*(\w+)(.*)$", raw_line)
            if not m:
                non_preproc_lines.append(code_line)
                if cur_clang_body is not None:
                    if raw_line.strip():
                        cur_clang_body.append(" ".join(raw_line.split()))
                elif raw_line.strip():
                    seen_nonempty_before = True
                continue
            kw = m.group(1)
            rest = " ".join(m.group(2).split())
            norm = f"#{kw}" + (f" {rest}" if rest else "")
            if kw in ("if", "ifdef", "ifndef", "elif", "else", "endif"):
                conds.append(norm)
            elif kw in ("define", "undef"):
                defines.append(norm)
            elif kw == "include":
                includes.append(norm)
            elif kw == "pragma":
                pragmas.append(norm)
            if cur_clang_body is not None:
                if kw in ("if", "ifdef", "ifndef"):
                    clang_depth += 1
                    cur_clang_body.append(norm)
                elif kw == "endif":
                    clang_depth -= 1
                    if clang_depth == 0:
                        if norm != "#endif":
                            cur_clang_body.append(norm)
                        clang_blocks.append((clang_prior, cur_clang_body))
                        cur_clang_body = None
                    else:
                        cur_clang_body.append(norm)
                else:
                    cur_clang_body.append(norm)
            elif norm == "#if defined(__clang__)":
                clang_depth = 1
                clang_prior = seen_nonempty_before
                cur_clang_body = []
            elif raw_line.strip():
                seen_nonempty_before = True
        assert conds == exp_conds, f"unexpected conditional-compilation directives in firmware/{rel}: {conds}"
        assert defines == allowed_defines[rel], f"unexpected #define/#undef directives in firmware/{rel}: {defines}"
        assert includes == allowed_includes[rel], f"unexpected #include directives in firmware/{rel}: {includes}"
        assert pragmas == allowed_pragmas[rel], f"unexpected #pragma directives in firmware/{rel}: {pragmas}"
        if rel == "src/controller.cpp":
            # NEON-R54-4: strictly pin `#if defined(__clang__) ... #endif` in controller.cpp to file top containing
            # ONLY `#pragma STDC FP_CONTRACT OFF` (zero statements, declarations, macros, or else branches).
            assert clang_depth == 0 and len(clang_blocks) == 1, (
                f"malformed #if defined(__clang__) block in firmware/{rel}: blocks={clang_blocks!r}"
            )
            had_prior, inside_lines = clang_blocks[0]
            assert not had_prior, (
                f"#if defined(__clang__) in firmware/{rel} must appear at file top before any code or directives"
            )
            assert inside_lines == ["#pragma STDC FP_CONTRACT OFF"], (
                f"#if defined(__clang__) block in firmware/{rel} must contain ONLY `#pragma STDC FP_CONTRACT OFF`, "
                f"got {inside_lines!r}"
            )
        else:
            assert not clang_blocks, f"unexpected #if defined(__clang__) block in firmware/{rel}"
        idents = set(re.findall(r"\b[A-Za-z_]\w*\b", code))
        bad_macros = sorted((idents & forbidden_macros) - allowed_toolchain_macros[rel])
        assert not bad_macros, f"forbidden toolchain/target macro(s) in firmware/{rel}: {bad_macros}"
        body_code = "\n".join(non_preproc_lines)
        dunder_hits = sorted(set(reserved_dunder_re.findall(body_code)))
        assert not dunder_hits, f"forbidden reserved `__*` identifier/builtin in firmware/{rel}: {dunder_hits}"
        if allowed_toolchain_macros[rel]:
            body_idents = set(re.findall(r"\b[A-Za-z_]\w*\b", body_code))
            leaked_macros = sorted(body_idents & allowed_toolchain_macros[rel])
            assert not leaked_macros, f"toolchain macro used outside #if guard in firmware/{rel}: {leaked_macros}"
        width_hits = target_width_re.findall(code)
        assert not width_hits, f"forbidden target-width/volatile/ptrint/cast/alias construct in firmware/{rel}: {width_hits}"
        neg_hits = neg_width_probe_re.findall(code)
        assert not neg_hits, f"forbidden negative/complement width probe in firmware/{rel}: {neg_hits}"
        func_deref_hits = func_ptr_deref_re.findall(code)
        assert not func_deref_hits, f"forbidden functional pointer cast/deref in firmware/{rel}: {func_deref_hits}"
        ptr_cast_hits = c_ptr_cast_re.findall(code)
        assert not ptr_cast_hits, f"forbidden C-style pointer cast in firmware/{rel}: {ptr_cast_hits}"
        big_decs = [tok for tok in unsuffixed_dec_re.findall(body_code) if int(tok) >= 2147483648]
        assert not big_decs, f"forbidden unsuffixed decimal literal >= 2^31 (LP64 long vs ILP32 long long) in firmware/{rel}: {big_decs}"
        for kind, pat, allow_map in (
            ("LP64/ILP32-sensitive `long` type", long_type_re, allowed_long_lines),
            ("LP64/ILP32-sensitive `size_t` expression", size_t_re, allowed_size_t_lines),
            ("`sizeof` expression", sizeof_re, allowed_sizeof_lines),
            ("`strlen` call", strlen_re, allowed_strlen_lines),
            ("`template` declaration", template_re, allowed_template_lines),
            ("`decltype` expression", decltype_re, allowed_decltype_lines),
            ("`auto` declaration", auto_re, allowed_auto_lines),
        ):
            found_lines = [" ".join(line.split()) for line in code.splitlines() if pat.search(line)]
            assert found_lines == allow_map[rel], (
                f"unexpected {kind} in firmware/{rel}: {found_lines} (allowed {allow_map[rel]})"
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
    _assert_pillar_c_clang_ast_guards(fw_dir)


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
     lambda s: _insert_after_once(s, "    for (int j = 0; j < NUM_JOINTS; j++) {\n      const uint8_t *b = &raw_state_[(uint32_t)j * STATE_BLOCK_LEN];\n",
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
         "      const uint8_t *b = &raw_state_[(uint32_t)j * STATE_BLOCK_LEN];\n"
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
    # R52 closures (NEON-R51-5 / CARBON-R51-4): ReplyTx nullptr/capacity/wrote==0/stall + dxl2.h boundary mutants.
    ("STX_04_serial_tx_null_ptr", "src/serial_tx.hpp",
     lambda s: _replace_once(
         s,
         "    if (s) {\n      while (n < MAX_REPLY_LEN && s[n] != '\\0') ++n;\n    }",
         "    while (n < MAX_REPLY_LEN && s[n] != '\\0') ++n;",
     )),
    ("STX_03_serial_tx_exact_capacity_le", "src/serial_tx.hpp",
     lambda s: _replace_once(s, "while (CAPACITY - count_ < need) {", "while (CAPACITY - count_ <= need) {")),
    ("STX_34_serial_tx_sep_wrote_zero", "src/serial_tx.hpp",
     lambda s: _replace_once(
         s,
         "if (wrote > 0 && wrote <= chunk) {\n          sep_pending_ = (uint8_t)(sep_pending_ - wrote);",
         "if (wrote <= chunk) {\n          sep_pending_ = (uint8_t)(sep_pending_ - wrote);",
     )),
    ("STX_35_serial_tx_data_wrote_zero", "src/serial_tx.hpp",
     lambda s: _replace_once(
         s,
         "if (wrote > 0 && wrote <= chunk) {\n          mid_line_ = (buf_[head_ + wrote - 1] != '\\n');",
         "if (wrote <= chunk) {\n          mid_line_ = (buf_[head_ + wrote - 1] != '\\n');",
     )),
    ("S42_serial_tx_stall_timeout_59ms", "src/serial_tx.hpp",
     lambda s: _replace_once(s, "static const uint32_t STALL_TIMEOUT_MS = 60;", "static const uint32_t STALL_TIMEOUT_MS = 59;")),
    ("DXL_01_prepare_bus_drain_max_le", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "while ((uint32_t)(clock_.micros() - t0) < BUS_DRAIN_MAX_US)",
         "while ((uint32_t)(clock_.micros() - t0) <= BUS_DRAIN_MAX_US)",
     )),
    ("DXL_02_prepare_bus_idle_gt", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "else if ((uint32_t)(clock_.micros() - last_rx) >= BUS_IDLE_US)",
         "else if ((uint32_t)(clock_.micros() - last_rx) > BUS_IDLE_US)",
     )),
    ("DXL_03_rx_status_max_scan_ge", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "if (++bytes_read > MAX_RX_SCAN_BYTES)",
         "if (++bytes_read >= MAX_RX_SCAN_BYTES)",
     )),
    ("DXL_04_rx_status_pkt_len_ge_256", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "if (pkt_len < 3 || pkt_len > 256)",
         "if (pkt_len < 3 || pkt_len >= 256)",
     )),
    # R53 closures (NEON-R52-4, CARBON-R52-3, OPUS-R52-2): all remaining dxl2.h & controller.cpp boundary mutants.
    ("DXL_05_build_packet_cap_lt_9", "src/dxl2.h",
     lambda s: _replace_once(s, "if (cap < 10u) return 0;", "if (cap < 9u) return 0;")),
    ("DXL_06_build_packet_cap_le_10", "src/dxl2.h",
     lambda s: _replace_once(s, "if (cap < 10u) return 0;", "if (cap <= 10u) return 0;")),
    ("DXL_07_tx_stuff_ignore_prev2", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "if (prev2 == 0xFF && prev1 == 0xFF && b == 0xFD) {",
         "if (((void)prev2, prev1 == 0xFF && b == 0xFD)) {",
     )),
    ("DXL_08_tx_stuff_cap_n_plus_2", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "    if (prev2 == 0xFF && prev1 == 0xFF && b == 0xFD) {\n      if (n + 3u > cap) return 0;",
         "    if (prev2 == 0xFF && prev1 == 0xFF && b == 0xFD) {\n      if (n + 2u > cap) return 0;",
     )),
    ("DXL_09_tx_stuff_cap_ge", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "    if (prev2 == 0xFF && prev1 == 0xFF && b == 0xFD) {\n      if (n + 3u > cap) return 0;",
         "    if (prev2 == 0xFF && prev1 == 0xFF && b == 0xFD) {\n      if (n + 3u >= cap) return 0;",
     )),
    ("DXL_10_rx_status_drop_neg_read", "src/dxl2.h",
     lambda s: _replace_once(s, "      if (c < 0) continue;\n", "")),
    ("DXL_11_rx_status_drop_null_out_buf", "src/dxl2.h",
     lambda s: _replace_once(s, "if (!out_buf || out_len >= expected_len) {", "if (out_len >= expected_len) {")),
    ("DXL_12_rx_unstuff_ignore_prev2", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "expect_stuff = (prev2 == 0xFF && prev1 == 0xFF && b == 0xFD);",
         "expect_stuff = ((void)prev2, prev1 == 0xFF && b == 0xFD);",
     )),
    ("DXL_13_sync_read_count_ge_32", "src/dxl2.h",
     lambda s: _replace_once(s, "if (count == 0 || count > 32) return false;", "if (count == 0 || count >= 32) return false;")),
    ("DXL_14_sync_write_payload_gt_127", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "if (count == 0 || data_len == 0 || (uint32_t)count * (1u + data_len) > 128u) return false;",
         "if (count == 0 || data_len == 0 || (uint32_t)count * (1u + data_len) > 127u) return false;",
     )),
    ("CTL_01_put_fixed2_bounds_inclusive", "src/controller.cpp",
     lambda s: _replace_once(s, "if (!(v > -2.0e7 && v < 2.0e7)) {", "if (!(v >= -2.0e7 && v <= 2.0e7)) {")),
    ("CTL_02_number_1e6_gt", "src/controller.cpp",
     lambda s: _replace_once(s, "if (!digits || (*p && !blank(*p)) || v >= 1.0e6) return false;", "if (!digits || (*p && !blank(*p)) || v > 1.0e6) return false;")),
    ("CTL_03_configure_limit_only_lower", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "if (limit != (uint32_t)cap_ma_) ok = ok && bus_.write(id, ADDR_CURRENT_LIMIT, (uint32_t)cap_ma_, 2);",
         "if (limit > (uint32_t)cap_ma_) ok = ok && bus_.write(id, ADDR_CURRENT_LIMIT, (uint32_t)cap_ma_, 2);",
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
    """Query `arduino-cli compile --show-properties` once per CLI binary (no hardcoded user paths,
    and isolated `ARDUINO_BUILD_CACHE_PATH` so host caches never accumulate empty sketch dirs)."""
    with tempfile.TemporaryDirectory(prefix="glove1_acli_props_") as td:
        env = dict(os.environ)
        env["ARDUINO_BUILD_CACHE_PATH"] = td
        props = subprocess.run(
            [cli, "compile", "-b", FQBN, "--show-properties", str(FW)],
            capture_output=True, text=True, timeout=60, env=env,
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
    "glove1::put_fixed2(char*&, char*, double)": frozenset({
        0x417312D0,  # 2.0e7
        0x40590000,  # 100.0
    }),
    "glove1::Controller::tick(unsigned long)": frozenset({
        0x408F4000,  # 1000.0
        0x40768000,  # 360.0 (SLEW_DEG_PER_S)
        0x403E0000,  # 30.0 (POSITION_KP_MA_PER_DEG)
    }),
    "glove1::Controller::handle(char const*, unsigned long, char*, unsigned long)": frozenset({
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

_ELF_BRANCH_RE = re.compile(r"\bb(?:lx?)?(?:\.n|\.w)?\s+[0-9a-fA-F]+\s+<(.+?)(?:\+0x[0-9a-fA-F]+)?>")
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


_ZERO_PTR_PARAM_FNS = frozenset({
    "setup",
    "loop",
    "watchdog_begin()",
    "watchdog_feed()",
    "execution_jumper()",
})

# Exact pointer-to-pointer helpers in controller.cpp.o legitimately dereferencing `char *&` / `const char *&` at [r_param, #0].
_PTR_TO_PTR_PARAM_FN_PREFIXES = (
    "glove1::(anonymous namespace)::put(",
    "glove1::(anonymous namespace)::put_n(",
    "glove1::(anonymous namespace)::put_uint(",
    "glove1::(anonymous namespace)::put_int(",
    "glove1::put_fixed2(",
    "glove1::(anonymous namespace)::number(",
    "glove1::(anonymous namespace)::integer(",
    "glove1::(anonymous namespace)::alnum_token(",
)

_MEMBER_FN_CLASS_PREFIXES = (
    "glove1::Controller::",
    "glove1::ReplyTx::",
    "DxlBus::",
    "UsbTxSink::",
    "dxl2::Transport<",
)


def _split_cpp_param_list(params_str: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in params_str:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                out.append(tok)
            cur = []
            continue
        cur.append(ch)
    tok = "".join(cur).strip()
    if tok:
        out.append(tok)
    return out


_AV = tuple[frozenset[int], frozenset[str], int, bool, tuple[int, int] | None]


def _parse_aapcs_param_avs(
    base_name: str,
    has_ptr_params: bool,
    entry_arg_ubs: dict[int, int] | None = None,
) -> tuple[dict[str, _AV], dict[int, _AV]]:
    """Compute ARM AAPCS entry register (`r0..r3`) and incoming stack-slot (`offset -> av`) provenance from a
    demangled C++ signature. Integer parameters are NEVER tagged `PARAM` (closing CARBON-R52-1 & NEON-R52-3);
    narrow unsigned integer parameters carry exact AAPCS zero-extension bounds (`bool->1`, `u8->0xFF`, `u16->0xFFFF`),
    optionally refined by proven interprocedural caller upper bounds (`entry_arg_ubs`)."""
    reg_avs: dict[str, _AV] = {
        r: _av_unknown() for r in ("r0", "r1", "r2", "r3")
    }
    stack_avs: dict[int, _AV] = {}
    if not has_ptr_params:
        return reg_avs, stack_avs
    # Find the final top-level parameter list `(...)` (stripping trailing ` const`).
    stripped = re.sub(r"\s+const\s*$", "", base_name.strip())
    if not stripped.endswith(")"):
        return reg_avs, stack_avs
    depth = 0
    open_idx = -1
    for i in range(len(stripped) - 1, -1, -1):
        if stripped[i] == ")":
            depth += 1
        elif stripped[i] == "(":
            depth -= 1
            if depth == 0:
                open_idx = i
                break
    if open_idx < 0:
        return reg_avs, stack_avs
    fn_head = stripped[:open_idx].strip()
    params_raw = stripped[open_idx + 1 : -1].strip()
    # Skip leading return type on template instantiations like `void glove1::ReplyTx::pump<UsbTxSink>`.
    fn_head_no_ret = re.sub(r"^(?:void|bool|int|char|unsigned\s+\w+|signed\s+\w+|double|float)\s+", "", fn_head)
    is_member = fn_head_no_ret.startswith(_MEMBER_FN_CLASS_PREFIXES) or "::operator()" in fn_head_no_ret

    slots: list[_AV] = []
    if is_member:
        slots.append(_av_param())  # implicit `this` pointer in r0
    if params_raw and params_raw != "void":
        for ptype in _split_cpp_param_list(params_raw):
            pt = ptype.strip()
            if "*" in pt or "&" in pt:
                slots.append(_av_param())
            elif pt == "double" or "long long" in pt:
                if len(slots) % 2 == 1:
                    slots.append(_av_unknown())  # AAPCS 8-byte alignment padding
                slots.append(_av_unknown())
                slots.append(_av_unknown())
            elif pt == "bool":
                slots.append(_av_unknown(1))
            elif pt == "unsigned char":
                slots.append(_av_unknown(0xFF))
            elif pt == "unsigned short":
                slots.append(_av_unknown(0xFFFF))
            else:
                slots.append(_av_unknown())

    for idx, av in enumerate(slots):
        if entry_arg_ubs is not None and idx in entry_arg_ubs and av[4] is None and "UNKNOWN" in av[1]:
            av = _av_unknown(min(av[2], entry_arg_ubs[idx]))
        if idx < 4:
            reg_avs[f"r{idx}"] = av
        else:
            stack_avs[4 * (idx - 4)] = av
    return reg_avs, stack_avs

_ARM_COND_CODES = frozenset({
    "eq", "ne", "cs", "hs", "cc", "lo", "mi", "pl",
    "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le",
})

_MAX_ABS_VALS = 16
# SAMD21G18A has 32 KB SRAM (0x20000000..0x20007FFF), 512 MB below MMIO (0x40000000).
# Cap cumulative pointer offsets at 0x11000 (allowing uint16_t 0xFFFF + <=4 KB struct offset, still >511.9 MB from MMIO).
_MAX_PTR_OFF = 0x11000
_MAX_PROVEN_LOOP_TRIPS = 256
_CFG_WIDEN_CAP = 20
_CFG_HARD_CAP = 32
_PTR_PROVS = frozenset(("STACK", "PARAM", "SRAM_SYM"))


def _av_const(val: int, *, dbl_hi: bool = False) -> _AV:
    v = val & 0xFFFFFFFF
    return (frozenset((v,)), frozenset(("CONST",)), v, dbl_hi, None)


def _av_sram_sym(addr: int, *, off_rng: tuple[int, int] = (0, 0)) -> _AV:
    a = addr & 0xFFFFFFFF
    return (frozenset((a,)), frozenset(("SRAM_SYM",)), a, False, off_rng)


def _av_stack(addr: int, *, off_rng: tuple[int, int] = (0, 0)) -> _AV:
    a = addr & 0xFFFFFFFF
    return (frozenset((a,)), frozenset(("STACK",)), 0xFFFFFFFF, False, off_rng)


def _av_param(*, off_rng: tuple[int, int] = (0, 0)) -> _AV:
    return (frozenset(), frozenset(("PARAM",)), 0xFFFFFFFF, False, off_rng)


def _av_unknown(ub: int = 0xFFFFFFFF) -> _AV:
    return (frozenset(), frozenset(("UNKNOWN",)), ub & 0xFFFFFFFF, False, None)


def _cap_vals(vals: set[int] | frozenset[int]) -> tuple[frozenset[int], bool]:
    if len(vals) <= _MAX_ABS_VALS:
        return frozenset(vals), False
    mmio = sorted(v for v in vals if _is_mmio_addr(v))
    rest = sorted(v for v in vals if not _is_mmio_addr(v))
    kept = (mmio + rest)[:_MAX_ABS_VALS]
    return frozenset(kept), True


def _ptr_off_add(ptr_av: _AV, idx_av: _AV, *, is_sub: bool) -> tuple[int, int] | None:
    """Compute bounded cumulative signed offset interval `(lo, hi)` for `ptr +/- idx`, or `None` if out of
    SAMD21G18A 32 KB SRAM bounds (`[-0x8000, +0x8000]`) or unbounded (closes NEON-R53-2)."""
    if ptr_av[4] is None:
        return None
    plo, phi = ptr_av[4]
    if idx_av[1] <= {"CONST"} and idx_av[0]:
        svs: list[int] = []
        for v in idx_av[0]:
            sv = (v - 0x100000000) if v >= 0xFFFF8000 else v
            if sv < -_MAX_PTR_OFF or sv > _MAX_PTR_OFF:
                return None
            svs.append(sv)
        dlo, dhi = min(svs), max(svs)
        if is_sub:
            dlo, dhi = -dhi, -dlo
    elif idx_av[2] <= _MAX_PTR_OFF:
        dlo, dhi = (-idx_av[2], 0) if is_sub else (0, idx_av[2])
    else:
        return None
    nlo, nhi = plo + dlo, phi + dhi
    if nlo < -_MAX_PTR_OFF or nhi > _MAX_PTR_OFF:
        return None
    return (nlo, nhi)


def _join_av(a: _AV, b: _AV) -> _AV:
    if a == b:
        return a
    # Preserve lattice absorption for widened bounded intervals `(∅, UNKNOWN, ub <= _MAX_PTR_OFF)`:
    # joining a non-MMIO value already inside `[0, ub]` must not re-populate concrete `vals`.
    if (
        a[4] is None
        and b[4] is None
        and not a[0]
        and "UNKNOWN" in a[1]
        and a[2] <= _MAX_PTR_OFF
        and b[2] <= a[2]
        and not any(_is_mmio_addr(v) for v in b[0])
    ):
        return (frozenset(), a[1] | b[1], a[2], a[3] and b[3], None)
    if (
        a[4] is None
        and b[4] is None
        and not b[0]
        and "UNKNOWN" in b[1]
        and b[2] <= _MAX_PTR_OFF
        and a[2] <= b[2]
        and not any(_is_mmio_addr(v) for v in a[0])
    ):
        return (frozenset(), a[1] | b[1], b[2], a[3] and b[3], None)
    # Preserve lattice absorption for widened bounded pointers `(∅, prov <= _PTR_PROVS, _, False, (lo, hi))`:
    # joining a non-MMIO pointer whose offset interval is already contained in `(lo, hi)` keeps `vals` empty.
    if (
        a[4] is not None
        and b[4] is not None
        and a[1]
        and b[1]
        and (a[1] | b[1]) <= _PTR_PROVS
        and not a[0]
        and a[4][0] <= b[4][0]
        and b[4][1] <= a[4][1]
        and not any(_is_mmio_addr(v) for v in b[0])
    ):
        return (frozenset(), a[1] | b[1], max(a[2], b[2]), a[3] and b[3], a[4])
    if (
        a[4] is not None
        and b[4] is not None
        and a[1]
        and b[1]
        and (a[1] | b[1]) <= _PTR_PROVS
        and not b[0]
        and b[4][0] <= a[4][0]
        and a[4][1] <= b[4][1]
        and not any(_is_mmio_addr(v) for v in a[0])
    ):
        return (frozenset(), a[1] | b[1], max(a[2], b[2]), a[3] and b[3], b[4])
    vals, capped = _cap_vals(a[0] | b[0])
    prov = a[1] | b[1] | (frozenset(("UNKNOWN",)) if capped else frozenset())
    off: tuple[int, int] | None = None
    if prov and prov <= _PTR_PROVS and a[4] is not None and b[4] is not None:
        nlo, nhi = min(a[4][0], b[4][0]), max(a[4][1], b[4][1])
        if nlo < -_MAX_PTR_OFF or nhi > _MAX_PTR_OFF:
            prov = prov | frozenset(("UNKNOWN",))
            off = None
        else:
            off = (nlo, nhi)
    return (vals, prov, max(a[2], b[2]), a[3] and b[3], off)


def _parse_thumb_reglist(ops: str) -> list[str]:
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


def _check_sketch_shifted_mmio(
    fn_name: str,
    lines: list[str],
    *,
    allow_sketch_mmio: bool = True,
    allowed_double_hi: frozenset[int] = frozenset(),
    data_mem: dict[int, int] | None = None,
    linked_sram_ranges: tuple[tuple[int, int], ...] | None = None,
    mmio_store_log: dict[int, tuple[int, int, set[int], bool]] | None = None,
    entry_arg_ubs: dict[int, int] | None = None,
    call_arg_log: dict[str, dict[int, int]] | None = None,
) -> list[str]:
    """CFG basic-block worklist fixpoint analyzer detecting literal or Thumb-1 shifted-immediate / unary /
    arithmetic / stack / SRAM-loaded MMIO synthesis, enforcing exact per-function MMIO store allowlists,
    tracking bounded cumulative signed offset intervals `[-0x8000, +0x8000]` on `STACK`/`PARAM`/`SRAM_SYM`
    with back-edge widening to `UNKNOWN` across unbounded or out-of-range pointer/index loops, and failing
    closed on unproven/unknown-base memory stores (closing NEON-R51-2, CARBON-R51-2, NEON-R52-3, CARBON-R52-1,
    and NEON-R53-2)."""
    base_name = _strip_clone_suffix(fn_name)
    allowed_ranges = _SKETCH_ALLOWED_MMIO.get(base_name, ()) if allow_sketch_mmio else ()
    allowed_stores = _SKETCH_ALLOWED_MMIO_STORES.get(base_name, {}) if allow_sketch_mmio else {}
    check_prov = linked_sram_ranges is not None
    has_ptr_params = not (base_name in _ZERO_PTR_PARAM_FNS or base_name.startswith("_GLOBAL__sub_I_"))

    def _allowed(val: int) -> bool:
        return any(lo <= val <= hi for lo, hi in allowed_ranges)

    def _is_sram_sym(val: int) -> bool:
        if linked_sram_ranges is None:
            return False
        return any(lo <= val < hi for lo, hi in linked_sram_ranges)

    insns, words = _extract_fn_insns(lines)
    violations_set: set[str] = set()
    violations: list[str] = []

    def _add_violation(msg: str) -> None:
        if msg not in violations_set:
            violations_set.add(msg)
            violations.append(msg)

    for addr, val in words.items():
        if _is_mmio_addr(val) and not _allowed(val) and val not in allowed_double_hi:
            _add_violation(f"{fn_name}@0x{addr:x}: unauthorized MMIO literal 0x{val:08x}")

    if not insns:
        return violations

    # Build CFG basic blocks over instruction indices.
    n_insns = len(insns)
    addr_to_idx = {addr: i for i, (addr, _, _, _) in enumerate(insns)}
    leaders: set[int] = {0}
    insn_succs: dict[int, list[int]] = {}
    switch_dispatch_indices: list[int] = []

    for i, (addr, mnem, ops, _) in enumerate(insns):
        base_m = mnem.split(".", 1)[0]
        has_ft = (i + 1 < n_insns) and (insns[i + 1][0] - addr <= 4)
        if base_m == "bx":
            insn_succs[i] = []
            if i + 1 < n_insns:
                leaders.add(i + 1)
        elif base_m == "pop" and "pc" in _parse_thumb_reglist(ops):
            insn_succs[i] = []
            if i + 1 < n_insns:
                leaders.add(i + 1)
        elif base_m == "b":
            m_b = re.match(r"^([0-9a-fA-F]+)\b", ops)
            tgt = addr_to_idx.get(int(m_b.group(1), 16)) if m_b else None
            insn_succs[i] = [tgt] if tgt is not None else []
            if tgt is not None:
                leaders.add(tgt)
            if i + 1 < n_insns:
                leaders.add(i + 1)
        elif base_m.startswith("b") and len(base_m) == 3 and base_m[1:] in _ARM_COND_CODES:
            m_b = re.match(r"^([0-9a-fA-F]+)\b", ops)
            tgt = addr_to_idx.get(int(m_b.group(1), 16)) if m_b else None
            s_list: list[int] = []
            if has_ft:
                s_list.append(i + 1)
                leaders.add(i + 1)
            if tgt is not None:
                s_list.append(tgt)
                leaders.add(tgt)
            insn_succs[i] = s_list
        elif base_m in ("cbz", "cbnz"):
            parts_cb = [p.strip() for p in ops.split(",")]
            tgt = addr_to_idx.get(int(parts_cb[1].split()[0], 16)) if len(parts_cb) >= 2 else None
            s_list = []
            if has_ft:
                s_list.append(i + 1)
                leaders.add(i + 1)
            if tgt is not None:
                s_list.append(tgt)
                leaders.add(tgt)
            insn_succs[i] = s_list
        elif base_m == "bl" and "__gnu_thumb1_case_" in ops:
            switch_dispatch_indices.append(i)
            insn_succs[i] = [i + 1] if has_ft else []
            if i + 1 < n_insns:
                leaders.add(i + 1)
        elif base_m == "bl" and re.match(r"^[0-9a-fA-F]+\s+<[^>]+\+0x[0-9a-fA-F]+>$", ops):
            # ARMv6-M lacks 32-bit b.w, so GCC emits `bl <fn+offset>` for intra-function long branches.
            tgt = addr_to_idx.get(int(ops.split()[0], 16))
            insn_succs[i] = [tgt] if tgt is not None else []
            if tgt is not None:
                leaders.add(tgt)
            if i + 1 < n_insns:
                leaders.add(i + 1)
        else:
            insn_succs[i] = [i + 1] if has_ft else []
            if not has_ft and i + 1 < n_insns:
                leaders.add(i + 1)

    sorted_leaders = sorted(leaders)
    blocks: dict[int, tuple[int, int]] = {}
    for bi, start in enumerate(sorted_leaders):
        end = sorted_leaders[bi + 1] if bi + 1 < len(sorted_leaders) else n_insns
        blocks[start] = (start, end)
    # Connect Thumb-1 `__gnu_thumb1_case_*` switch dispatches to all unreachable-from-entry root case arms
    # directly in the CFG BEFORE dominator/worklist analysis so loops containing a `switch` (e.g.
    # `dxl2::Transport::rx_status`) propagate widened loop state back into every case arm (closes NEON-R55-1).
    if switch_dispatch_indices:
        raw_in_deg: dict[int, int] = {b: 0 for b in sorted_leaders}
        for _b_s, (_st, en) in blocks.items():
            for s in insn_succs[en - 1]:
                if s in raw_in_deg:
                    raw_in_deg[s] += 1
        sw_roots = [b for b in sorted_leaders if b != 0 and raw_in_deg[b] == 0]
        for sw_idx in switch_dispatch_indices:
            cur_succs = list(insn_succs.get(sw_idx, ()))
            for r_b in sw_roots:
                if r_b not in cur_succs:
                    cur_succs.append(r_b)
            insn_succs[sw_idx] = cur_succs

    # Compute exact CFG reachability, in-degree, and dominators so ONLY genuine loop back-edges
    # (`succ` dominates `b_start`, or irreducible cycle entry with `in_deg >= 2`) trigger loop widening —
    # never GCC `-Os` out-of-line acyclic cold blocks or single-predecessor if-arms placed at lower addresses.
    block_reachable: dict[int, set[int]] = {}
    block_preds: dict[int, set[int]] = {b: set() for b in sorted_leaders}
    for b_root in sorted_leaders:
        _s, e_r = blocks[b_root]
        for nxt_r in insn_succs[e_r - 1]:
            if nxt_r in block_preds:
                block_preds[nxt_r].add(b_root)
        seen_b: set[int] = set()
        stack_b: list[int] = [b_root]
        while stack_b:
            cur_b = stack_b.pop()
            if cur_b in seen_b or cur_b not in blocks:
                continue
            seen_b.add(cur_b)
            _s, e_b = blocks[cur_b]
            for nxt_b in insn_succs[e_b - 1]:
                if nxt_b in blocks and nxt_b not in seen_b:
                    stack_b.append(nxt_b)
        block_reachable[b_root] = seen_b
    all_b = frozenset(sorted_leaders)
    dom: dict[int, frozenset[int]] = {b: (frozenset((0,)) if b == 0 else all_b) for b in sorted_leaders}
    dom_changed = True
    while dom_changed:
        dom_changed = False
        for b in sorted_leaders:
            if b == 0:
                continue
            preds = [p for p in block_preds[b] if p in block_reachable[0]]
            new_d = (frozenset.intersection(*(dom[p] for p in preds)) | frozenset((b,))) if preds else frozenset((b,))
            if new_d != dom[b]:
                dom[b] = new_d
                dom_changed = True
    # Classify natural back-edges (`succ in dom[u]`) and genuine irreducible back-edges (`succ <= u` where `u` is
    # still reachable from `succ` after removing all natural back-edges) so if/else merge edges placed after a
    # natural loop body (e.g. cold arm `b.n latch`) are NEVER misclassified as unbounded back-edges.
    non_nat_reachable: dict[int, set[int]] = {}
    for b_root in sorted_leaders:
        seen_nn: set[int] = set()
        st_nn: list[int] = [b_root]
        while st_nn:
            cur_nn = st_nn.pop()
            if cur_nn in seen_nn or cur_nn not in blocks:
                continue
            seen_nn.add(cur_nn)
            _ns, ne = blocks[cur_nn]
            for nxt_nn in insn_succs[ne - 1]:
                if nxt_nn in blocks and nxt_nn not in seen_nn and nxt_nn not in dom[cur_nn]:
                    st_nn.append(nxt_nn)
        non_nat_reachable[b_root] = seen_nn
    header_backedge_preds: dict[int, set[int]] = {
        h: {
            p for p in block_preds[h]
            if h in dom[p] or (h <= p and p in non_nat_reachable[h])
        }
        for h in sorted_leaders
    }

    def _natural_loop_blocks(b_start: int, succ: int) -> set[int]:
        lblocks = {succ, b_start}
        if b_start == succ:
            return lblocks
        lstack = [b_start]
        while lstack:
            cur = lstack.pop()
            for p in block_preds[cur]:
                if p not in lblocks:
                    lblocks.add(p)
                    lstack.append(p)
        return lblocks

    def _ind_var_monotone_in_loop(
        lblocks: set[int],
        succ: int,
        var_r: str,
        *,
        ascending: bool,
        max_bound: int,
        spill_slot: int | None = None,
    ) -> bool:
        """Verify the induction counter/pointer (register-resident or spilled to `spill_slot`) is never reset or
        non-monotonically overwritten on any path inside `lblocks`."""
        if spill_slot is not None:
            sp_vals = block_in.get(succ, ({}, {}, {}, {}))[0].get("sp", _av_unknown())[0]
            if len(sp_vals) != 1:
                return False
            want_off = (spill_slot - next(iter(sp_vals))) & 0xFFFFFFFF
            slot_writes = 0
            for lb in lblocks:
                ls, le = blocks[lb]
                loaded_regs: set[str] = set()
                adv_regs: set[str] = set()
                for idx_i in range(ls, le):
                    _ia, imnem, iops, _ = insns[idx_i]
                    ibm = imnem.split(".", 1)[0]
                    if ibm in ("bl", "blx"):
                        if ibm == "bl" and re.match(r"^[0-9a-fA-F]+\s+<[^>]+\+0x[0-9a-fA-F]+>$", iops):
                            continue
                        for cr in ("r0", "r1", "r2", "r3"):
                            loaded_regs.discard(cr)
                            adv_regs.discard(cr)
                        continue
                    iparts = [p.strip() for p in iops.split(",")] if iops else []
                    if ibm == "ldr" and len(iparts) >= 2:
                        dst_r = _norm_r(iparts[0])
                        rhs = ",".join(iparts[1:]).strip()
                        m_sp = re.match(r"^\[sp(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", rhs)
                        off_v = (int(m_sp.group(1), 0) if (m_sp and m_sp.group(1)) else 0) & 0xFFFFFFFF if m_sp else -1
                        adv_regs.discard(dst_r)
                        if m_sp and off_v == want_off:
                            loaded_regs.add(dst_r)
                        else:
                            loaded_regs.discard(dst_r)
                        continue
                    if ibm in ("str", "strb", "strh") and len(iparts) >= 2:
                        src_r = _norm_r(iparts[0])
                        rhs = ",".join(iparts[1:]).strip()
                        m_sp = re.match(r"^\[sp(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", rhs)
                        if m_sp:
                            off_v = (int(m_sp.group(1), 0) if m_sp.group(1) else 0) & 0xFFFFFFFF
                            w = 4 if ibm == "str" else (2 if ibm == "strh" else 1)
                            if off_v + w > want_off and off_v < want_off + 4:
                                if ibm != "str" or off_v != want_off or src_r not in adv_regs:
                                    return False
                                slot_writes += 1
                        continue
                    if ibm in ("stm", "stmia") and iparts:
                        m_blk = re.match(r"^([a-z0-9]+)(!?)\s*,\s*(\{.+\})$", iops)
                        if m_blk and m_blk.group(2) == "!":
                            br = _norm_r(m_blk.group(1))
                            if ascending and br in loaded_regs:
                                adv_regs.add(br)
                            else:
                                loaded_regs.discard(br)
                                adv_regs.discard(br)
                        continue
                    if ibm in ("cmp", "cmn", "tst", "push", "bx", "cbz", "cbnz") or ibm.startswith("b"):
                        continue
                    if ibm in ("pop", "ldm", "ldmia"):
                        m_r = re.search(r"(\{.+\})", iops)
                        if m_r:
                            for r in _parse_thumb_reglist(m_r.group(1)):
                                rn = _norm_r(r)
                                loaded_regs.discard(rn)
                                adv_regs.discard(rn)
                        continue
                    if not iparts:
                        continue
                    dst_r = _norm_r(iparts[0])
                    src_r = _norm_r(iparts[1]) if len(iparts) >= 2 else dst_r
                    if ibm in ("adds", "add") and ascending:
                        imm_v = _parse_imm(iparts[-1])
                        base_src = dst_r if len(iparts) == 2 else src_r
                        if (imm_v is None or imm_v > 0) and (base_src in loaded_regs or base_src in adv_regs):
                            loaded_regs.add(dst_r)
                            adv_regs.add(dst_r)
                        else:
                            loaded_regs.discard(dst_r)
                            adv_regs.discard(dst_r)
                    elif ibm in ("subs", "sub") and not ascending:
                        imm_v = _parse_imm(iparts[-1])
                        base_src = dst_r if len(iparts) == 2 else src_r
                        if (imm_v is None or imm_v > 0) and (base_src in loaded_regs or base_src in adv_regs):
                            loaded_regs.add(dst_r)
                            adv_regs.add(dst_r)
                        else:
                            loaded_regs.discard(dst_r)
                            adv_regs.discard(dst_r)
                    elif ibm == "uxtb" and len(iparts) == 2 and max_bound <= 0xFF and src_r in adv_regs:
                        adv_regs.add(dst_r)
                    elif ibm == "uxth" and len(iparts) == 2 and max_bound <= 0xFFFF and src_r in adv_regs:
                        adv_regs.add(dst_r)
                    else:
                        loaded_regs.discard(dst_r)
                        adv_regs.discard(dst_r)
            return slot_writes >= 1

        for lb in lblocks:
            ls, le = blocks[lb]
            for idx_i in range(ls, le):
                _ia, imnem, iops, _ = insns[idx_i]
                ibm = imnem.split(".", 1)[0]
                if ibm in ("bl", "blx"):
                    if ibm == "bl" and re.match(r"^[0-9a-fA-F]+\s+<[^>]+\+0x[0-9a-fA-F]+>$", iops):
                        continue
                    if var_r in ("r0", "r1", "r2", "r3"):
                        return False
                    continue
                if ibm in ("pop", "ldm", "ldmia"):
                    m_r = re.search(r"(\{.+\})", iops)
                    if m_r and var_r in [_norm_r(r) for r in _parse_thumb_reglist(m_r.group(1))]:
                        return False
                    continue
                if ibm in ("stm", "stmia"):
                    m_blk = re.match(r"^([a-z0-9]+)(!?)\s*,\s*(\{.+\})$", iops)
                    if m_blk and m_blk.group(2) == "!" and _norm_r(m_blk.group(1)) == var_r and not ascending:
                        return False
                    continue
                if (
                    ibm in ("str", "strb", "strh", "push", "cmp", "cmn", "tst", "bx", "cbz", "cbnz")
                    or ibm.startswith("b")
                ):
                    continue
                iparts = [p.strip() for p in iops.split(",")] if iops else []
                if not iparts:
                    continue
                dst_r = _norm_r(iparts[0])
                if dst_r != var_r:
                    continue
                if ibm in ("adds", "add") and ascending:
                    imm_v = _parse_imm(iparts[-1])
                    if imm_v is not None and imm_v <= 0:
                        return False
                    continue
                if ibm in ("subs", "sub") and not ascending:
                    imm_v = _parse_imm(iparts[-1])
                    if imm_v is not None and imm_v <= 0:
                        return False
                    continue
                if ibm == "uxtb" and len(iparts) == 2 and _norm_r(iparts[1]) == var_r and max_bound <= 0xFF:
                    continue
                if ibm == "uxth" and len(iparts) == 2 and _norm_r(iparts[1]) == var_r and max_bound <= 0xFFFF:
                    continue
                return False
        return True
    # Compute reverse-postorder (RPO) ranks so acyclic DAG merges (e.g. multi-arm switches) run after predecessors.
    rpo_post: list[int] = []
    rpo_seen: set[int] = set()
    for root_b in sorted_leaders:
        if root_b in rpo_seen:
            continue
        dfs_st: list[tuple[int, int]] = [(root_b, 0)]
        rpo_seen.add(root_b)
        while dfs_st:
            cur_b, s_idx = dfs_st[-1]
            _cs, ce = blocks[cur_b]
            succs_b = [s for s in insn_succs[ce - 1] if s in blocks]
            if s_idx < len(succs_b):
                dfs_st[-1] = (cur_b, s_idx + 1)
                nxt_b = succs_b[s_idx]
                if nxt_b not in rpo_seen:
                    rpo_seen.add(nxt_b)
                    dfs_st.append((nxt_b, 0))
            else:
                dfs_st.pop()
                rpo_post.append(cur_b)
    rpo_rank: dict[int, int] = {b: idx for idx, b in enumerate(reversed(rpo_post))}

    synth_sp_base = 0x20007F00
    entry_reg_avs, entry_stack_avs = _parse_aapcs_param_avs(base_name, has_ptr_params, entry_arg_ubs=entry_arg_ubs)

    def _is_stack_addr(ea: int) -> bool:
        return (synth_sp_base - 0x4000) <= ea <= (synth_sp_base + 0x4000)

    def _entry_state() -> tuple[dict[str, _AV], dict[int, _AV], dict[int, frozenset[int]], dict[str, tuple[int, int]]]:
        regs: dict[str, _AV] = {
            "sp": _av_stack(synth_sp_base),
        }
        for r in ("r0", "r1", "r2", "r3"):
            regs[r] = entry_reg_avs[r]
        for r in ("r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "ip", "lr"):
            regs[r] = _av_unknown()
        return regs, {}, {}, {}

    def _norm_r(r: str) -> str:
        return "r12" if r == "ip" else r

    loop_init: dict[int, tuple[dict[str, _AV], dict[int, _AV], dict[str, tuple[int, int]]]] = {}
    loop_proven_trips: dict[tuple[int, int], int] = {}
    backedge_steps: dict[tuple[int, object], tuple[int, int]] = {}
    backedge_step_escalated: set[tuple[int, object]] = set()

    def _prove_header_inductive_ub(
        b_start: int,
        succ: int,
        slot_key: str,
        dv: _AV,
        sv: _AV,
        init_regs: dict[str, _AV],
    ) -> int | None:
        """Prove a sound inductive upper bound for a header-tested unsigned loop (`cmp bound, r; bls/blo exit`
        or `cmp r, bound; bhs/bhi exit`, optionally through `uxth`/`uxtb` without wraparound)."""
        hdr = block_hdr_exit.get(succ)
        if hdr is None:
            return None
        h_cmp, h_lbase, _h_ssrc, h_zext, h_regs, exit_succ, body_succ = hdr
        if h_cmp is None or b_start not in block_reachable.get(body_succ, set()):
            return None
        # Verify no path from `exit_succ` reaches `b_start` without first re-entering `succ` (re-checking the header guard).
        if exit_succ in blocks:
            seen_ex: set[int] = set()
            st_ex: list[int] = [exit_succ]
            while st_ex:
                cur_ex = st_ex.pop()
                if cur_ex == succ or cur_ex in seen_ex or cur_ex not in blocks:
                    continue
                if cur_ex == b_start:
                    return None
                seen_ex.add(cur_ex)
                _es, ee = blocks[cur_ex]
                for nxt_ex in insn_succs[ee - 1]:
                    if nxt_ex in blocks and nxt_ex not in seen_ex and nxt_ex != succ:
                        st_ex.append(nxt_ex)
        init_av = init_regs.get(slot_key)
        if init_av is None or init_av[4] is not None or init_av[2] > _MAX_PTR_OFF:
            return None
        h_lhs, h_rhs, h_rhs_av = h_cmp
        body_ub: int | None = None
        zmask: int | None = None
        if h_lbase in ("bls", "blo", "bcc") and isinstance(h_rhs, str):
            lhs_av = h_regs.get(h_lhs, _av_unknown())
            if lhs_av[4] is None and lhs_av[2] <= _MAX_PTR_OFF and init_regs.get(h_lhs) == lhs_av:
                if h_rhs == slot_key:
                    body_ub = max(0, lhs_av[2] - 1) if h_lbase == "bls" else lhs_av[2]
                elif h_rhs in h_zext and h_zext[h_rhs][0] == slot_key:
                    zmask = h_zext[h_rhs][1]
                    if lhs_av[2] <= zmask and init_av[2] <= zmask:
                        body_ub = max(0, lhs_av[2] - 1) if h_lbase == "bls" else lhs_av[2]
        elif h_lbase in ("bhs", "bcs", "bhi"):
            rhs_inv = isinstance(h_rhs, int) or (
                isinstance(h_rhs, str) and init_regs.get(h_rhs) == h_rhs_av
            )
            if rhs_inv and h_rhs_av[4] is None and h_rhs_av[2] <= _MAX_PTR_OFF:
                if h_lhs == slot_key:
                    body_ub = max(0, h_rhs_av[2] - 1) if h_lbase in ("bhs", "bcs") else h_rhs_av[2]
                elif h_lhs in h_zext and h_zext[h_lhs][0] == slot_key:
                    zmask = h_zext[h_lhs][1]
                    if h_rhs_av[2] <= zmask and init_av[2] <= zmask:
                        body_ub = max(0, h_rhs_av[2] - 1) if h_lbase in ("bhs", "bcs") else h_rhs_av[2]
        if body_ub is None:
            return None
        limit = zmask if zmask is not None else _MAX_PTR_OFF
        if sv[2] > limit or sv[2] > _MAX_PTR_OFF:
            return None
        step = max(sv[2] - dv[2], sv[2] - body_ub)
        if step <= 0:
            return None
        bkey = (succ, ("hdr_ub", slot_key))
        prev_step = backedge_steps.get(bkey)
        if prev_step is None:
            backedge_steps[bkey] = (0, step)
        elif step > prev_step[1]:
            return None
        else:
            step = prev_step[1]
        header_ub = body_ub + step
        if header_ub > limit or header_ub > _MAX_PTR_OFF:
            return None
        return header_ub

    def _widen_backedge_av(
        b_start: int,
        succ: int,
        slot_key: object,
        dv: _AV,
        sv: _AV,
        proven_trips: int | None,
        init_map: dict,
        refined_bounds: dict[str, int],
    ) -> _AV:
        jv = _join_av(dv, sv)
        # 1. Pointer offset interval growth on a back-edge (closes NEON-R53-2 `q += 0x1000u` WDT->CTRL loop!).
        if dv[4] is not None and sv[4] is not None and (sv[4][0] < dv[4][0] or sv[4][1] > dv[4][1]):
            if proven_trips is None:
                return _av_unknown()
            init_av = init_map.get(slot_key)
            if init_av is None or init_av[4] is None or init_av[1] != sv[1]:
                return _av_unknown()
            ilo, ihi = init_av[4]
            bkey = (succ, slot_key)
            prev_step = backedge_steps.get(bkey)
            if prev_step is None:
                step_lo = min(0, sv[4][0] - ilo)
                step_hi = max(0, sv[4][1] - ihi)
                backedge_steps[bkey] = (step_lo, step_hi)
            else:
                # Reject non-constant/accelerating step sizes (e.g. `step *= 2` or nested uncontrolled updates).
                cur_dlo = min(0, sv[4][0] - dv[4][0])
                cur_dhi = max(0, sv[4][1] - dv[4][1])
                if cur_dlo < prev_step[0] or cur_dhi > prev_step[1]:
                    return _av_unknown()
                step_lo, step_hi = prev_step
            wlo = ilo + proven_trips * step_lo
            whi = ihi + proven_trips * step_hi
            if wlo < -_MAX_PTR_OFF or whi > _MAX_PTR_OFF:
                return _av_unknown()
            if sv[1] == frozenset(("SRAM_SYM",)) and init_av[0]:
                if not all(0x20000000 <= (v + wlo) and (v + whi) <= 0x20007FFF for v in init_av[0]):
                    return _av_unknown()
            return (frozenset(), jv[1], 0xFFFFFFFF, False, (wlo, whi))
        # 2. Integer upper-bound growth on a back-edge (closes NEON-R54-1 small-step `idx += 16u` / `idx += 1u`
        #    unbounded loops AND large-step counted loops): widen ANY monotonic `sv[2] > dv[2]` soundly on the
        #    first back-edge rather than delaying under `sv[2] <= 0xFF`.
        if dv[4] is None and sv[4] is None and sv[2] > dv[2]:
            if isinstance(slot_key, str) and slot_key in refined_bounds and refined_bounds[slot_key] <= _MAX_PTR_OFF:
                rb = max(sv[2], refined_bounds[slot_key])
                if rb <= _MAX_PTR_OFF:
                    return (frozenset(), jv[1] | frozenset(("UNKNOWN",)), rb, False, None)
            if isinstance(slot_key, str):
                hdr_ub = _prove_header_inductive_ub(b_start, succ, slot_key, dv, sv, init_map)
                if hdr_ub is not None:
                    return (frozenset(), jv[1] | frozenset(("UNKNOWN",)), hdr_ub, False, None)
            if proven_trips is None:
                return (frozenset(), jv[1] | frozenset(("UNKNOWN",)), 0xFFFFFFFF, False, None)
            init_av = init_map.get(slot_key)
            if init_av is None or init_av[4] is not None or init_av[2] > _MAX_PTR_OFF:
                return (frozenset(), jv[1] | frozenset(("UNKNOWN",)), 0xFFFFFFFF, False, None)
            iub = init_av[2]
            bkey = (succ, slot_key)
            prev_step = backedge_steps.get(bkey)
            if prev_step is None:
                step_hi = max(0, sv[2] - iub)
                backedge_steps[bkey] = (0, step_hi)
            else:
                cur_dhi = max(0, sv[2] - dv[2])
                if cur_dhi > prev_step[1]:
                    # Allow at most one step-size discovery across multi-path counted loop bodies (e.g.
                    # dxl2::build_packet normal +1 vs FF FF FD stuffed +2); any further increase is accelerating.
                    if bkey in backedge_step_escalated:
                        return (frozenset(), jv[1] | frozenset(("UNKNOWN",)), 0xFFFFFFFF, False, None)
                    backedge_step_escalated.add(bkey)
                    backedge_steps[bkey] = (0, cur_dhi)
                    step_hi = cur_dhi
                else:
                    step_hi = prev_step[1]
            wub = iub + proven_trips * step_hi
            if wub > _MAX_PTR_OFF:
                return (frozenset(), jv[1] | frozenset(("UNKNOWN",)), 0xFFFFFFFF, False, None)
            return (frozenset(), jv[1] | frozenset(("UNKNOWN",)), wub, False, None)
        # 3. On a back-edge, an already-UNKNOWN non-pointer value acquiring new non-MMIO concrete samples
        #    widens its concrete sample set to MMIO-only so fixpoint iteration terminates without pointless churn.
        if dv[4] is None and sv[4] is None and "UNKNOWN" in jv[1] and (sv[0] - dv[0]):
            mmio_only = frozenset(v for v in jv[0] if _is_mmio_addr(v))
            return (mmio_only, jv[1], jv[2], jv[3], None)
        return jv

    def _join_states(
        dst_s: tuple[dict, dict, dict, dict] | None,
        src_s: tuple[dict, dict, dict, dict],
        *,
        is_backedge: bool = False,
        b_start: int = -1,
        succ: int = -1,
        proven_trips: int | None = None,
        refined_bounds: dict[str, int] | None = None,
        force_widen: bool = False,
    ) -> tuple[tuple[dict, dict, dict, dict], bool]:
        if dst_s is None:
            return (dict(src_s[0]), dict(src_s[1]), dict(src_s[2]), dict(src_s[3])), True
        d_regs, d_sw, d_sb, d_sym = dst_s
        s_regs, s_sw, s_sb, s_sym = src_s
        changed = False
        init_regs, init_sw, _init_sym = loop_init.get(succ, ({}, {}, {}))
        ref_map = refined_bounds or {}
        n_regs = dict(d_regs)
        for k, sv in s_regs.items():
            dv = d_regs.get(k)
            if dv is None:
                n_regs[k] = _av_unknown() if (force_widen and k != "sp") else sv
                changed = True
            else:
                jv = (
                    _widen_backedge_av(b_start, succ, k, dv, sv, proven_trips, init_regs, ref_map)
                    if is_backedge and k != "sp"
                    else _join_av(dv, sv)
                )
                if force_widen and k != "sp" and jv != dv:
                    jv = _av_unknown()
                if jv != dv:
                    n_regs[k] = jv
                    changed = True
        n_sw = dict(d_sw)
        for k, sv in s_sw.items():
            dv = d_sw.get(k)
            if dv is None:
                n_sw[k] = _av_unknown() if force_widen else sv
                changed = True
            else:
                jv = (
                    _widen_backedge_av(b_start, succ, k, dv, sv, proven_trips, init_sw, {})
                    if is_backedge
                    else _join_av(dv, sv)
                )
                if force_widen and jv != dv:
                    jv = _av_unknown()
                if jv != dv:
                    n_sw[k] = jv
                    changed = True
        n_sb = dict(d_sb)
        for k, sv in s_sb.items():
            if k not in d_sb:
                n_sb[k] = None if force_widen else sv
                changed = True
            else:
                dv = d_sb[k]
                if dv is None:
                    continue
                if sv is None:
                    n_sb[k] = None
                    changed = True
                else:
                    uv = dv | sv
                    if force_widen or len(uv) > _MAX_ABS_VALS:
                        n_sb[k] = None
                        changed = True
                    elif uv != dv:
                        n_sb[k] = uv
                        changed = True
        n_sym = {k: v for k, v in d_sym.items() if s_sym.get(k) == v}
        if n_sym != d_sym:
            changed = True
        return (n_regs, n_sw, n_sb, n_sym), changed

    def _record_mmio_store(
        ea: int,
        insn_addr: int,
        insn_mnem: str,
        insn_ops: str,
        rs_av: _AV | None,
    ) -> None:
        base_store = insn_mnem.split(".", 1)[0]
        width = 4 if base_store == "str" else (2 if base_store == "strh" else 1)
        max_width = allowed_stores.get(ea)
        if max_width is None or width > max_width:
            _add_violation(
                f"{fn_name}@0x{insn_addr:x}: forbidden MMIO store to 0x{ea:08x} (width={width}) via `{insn_mnem} {insn_ops}`"
            )
            return
        if mmio_store_log is not None:
            mask = (1 << (8 * width)) - 1
            rs_vals = {v & mask for v in rs_av[0]} if rs_av is not None else set()
            rs_unk = (rs_av is None) or ("UNKNOWN" in rs_av[1]) or (not rs_vals)
            prev = mmio_store_log.get(insn_addr)
            if prev is None:
                mmio_store_log[insn_addr] = (ea, width, set(rs_vals), rs_unk)
            else:
                prev_ea, prev_w, prev_vals, prev_unk = prev
                if prev_ea != ea:
                    _add_violation(
                        f"{fn_name}@0x{insn_addr:x}: polymorphic MMIO store targets 0x{prev_ea:08x} and 0x{ea:08x}"
                    )
                prev_vals.update(rs_vals)
                mmio_store_log[insn_addr] = (prev_ea, max(prev_w, width), prev_vals, prev_unk or rs_unk)

    def _check_mem(
        regs: dict[str, _AV],
        ea_ops: str,
        insn_addr: int,
        insn_mnem: str,
        insn_ops: str,
        *,
        is_store: bool = False,
        rs_av: _AV | None = None,
    ) -> None:
        m_imm = re.match(r"^\[(r\d+|sp|ip)(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", ea_ops)
        if m_imm:
            base_r = _norm_r(m_imm.group(1))
            off = int(m_imm.group(2), 0) if m_imm.group(2) else 0
            b_av = regs.get(base_r, _av_unknown())
            if base_r == "sp":
                return
            for bv in b_av[0]:
                ea = (bv + off) & 0xFFFFFFFF
                if _is_mmio_addr(ea):
                    if not _allowed(ea):
                        _add_violation(
                            f"{fn_name}@0x{insn_addr:x}: unauthorized MMIO memory access 0x{ea:08x} via `{insn_mnem} {insn_ops}`"
                        )
                    elif is_store:
                        _record_mmio_store(ea, insn_addr, insn_mnem, insn_ops, rs_av)
            if is_store and check_prov:
                if "UNKNOWN" in b_av[1]:
                    _add_violation(
                        f"{fn_name}@0x{insn_addr:x}: unproven/unknown store base register {base_r} via `{insn_mnem} {insn_ops}`"
                    )
                elif "CONST" in b_av[1]:
                    for bv in b_av[0]:
                        ea = (bv + off) & 0xFFFFFFFF
                        if not (_is_mmio_addr(ea) or _is_sram_sym(ea) or _is_stack_addr(ea)):
                            _add_violation(
                                f"{fn_name}@0x{insn_addr:x}: store to non-SRAM/non-allowed address 0x{ea:08x} via `{insn_mnem} {insn_ops}`"
                            )
                elif b_av[1] <= _PTR_PROVS:
                    if b_av[4] is None or (b_av[4][0] + off) < -_MAX_PTR_OFF or (b_av[4][1] + off) > _MAX_PTR_OFF:
                        _add_violation(
                            f"{fn_name}@0x{insn_addr:x}: out-of-range pointer store base register {base_r} (off_rng={b_av[4]}, imm={off}) via `{insn_mnem} {insn_ops}`"
                        )
            return

        m_reg = re.match(r"^\[(r\d+|sp|ip),\s*(r\d+|ip)\]$", ea_ops)
        if m_reg:
            base_r, idx_r = _norm_r(m_reg.group(1)), _norm_r(m_reg.group(2))
            b_av = regs.get(base_r, _av_unknown())
            i_av = regs.get(idx_r, _av_unknown())
            if b_av[0] and i_av[0]:
                for bv in b_av[0]:
                    for iv in i_av[0]:
                        ea = (bv + iv) & 0xFFFFFFFF
                        if _is_mmio_addr(ea):
                            if not _allowed(ea):
                                _add_violation(
                                    f"{fn_name}@0x{insn_addr:x}: unauthorized MMIO memory access 0x{ea:08x} via `{insn_mnem} {insn_ops}`"
                                )
                            elif is_store:
                                _record_mmio_store(ea, insn_addr, insn_mnem, insn_ops, rs_av)
            for tag, av_side in (("base", b_av), ("index", i_av)):
                for v in av_side[0]:
                    if _is_mmio_addr(v):
                        if not _allowed(v):
                            _add_violation(
                                f"{fn_name}@0x{insn_addr:x}: unauthorized MMIO {tag} register 0x{v:08x} via `{insn_mnem} {insn_ops}`"
                            )
                        elif is_store and not (b_av[0] and i_av[0]):
                            _add_violation(
                                f"{fn_name}@0x{insn_addr:x}: forbidden dynamic-offset MMIO store from {tag} 0x{v:08x} via `{insn_mnem} {insn_ops}`"
                            )
            if is_store and check_prov:
                # Indexed store [base_r, idx_r]: one operand must be a proven base (STACK/PARAM/SRAM_SYM)
                # with a bounded cumulative offset interval AND the cumulative offset + index upper bound
                # must stay within SAMD21G18A's 32 KB SRAM (<= 0x8000) so it can never reach MMIO 0x40000000
                # (closes NEON-R52-3, CARBON-R52-1, and NEON-R53-2).
                def _valid_pair(base_side: _AV, off_side: _AV) -> bool:
                    bp = base_side[1]
                    if "UNKNOWN" in bp or base_side[4] is None:
                        return False
                    if bp <= {"STACK"} or bp <= {"PARAM"} or bp <= {"SRAM_SYM"}:
                        return _ptr_off_add(base_side, off_side, is_sub=False) is not None
                    return False

                if not (_valid_pair(b_av, i_av) or _valid_pair(i_av, b_av)):
                    _add_violation(
                        f"{fn_name}@0x{insn_addr:x}: unproven/unbounded indexed store via `{insn_mnem} {insn_ops}`"
                    )

    def _eval_stack_addrs(
        regs: dict[str, _AV],
        ea_ops: str,
    ) -> set[int]:
        m_imm = re.match(r"^\[(r\d+|sp|ip)(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", ea_ops)
        if m_imm:
            b_av = regs.get(_norm_r(m_imm.group(1)), _av_unknown())
            off = int(m_imm.group(2), 0) if m_imm.group(2) else 0
            return {(bv + off) & 0xFFFFFFFF for bv in b_av[0]}
        m_reg = re.match(r"^\[(r\d+|sp|ip),\s*(r\d+|ip)\]$", ea_ops)
        if m_reg:
            b_av = regs.get(_norm_r(m_reg.group(1)), _av_unknown())
            i_av = regs.get(_norm_r(m_reg.group(2)), _av_unknown())
            out_a: set[int] = set()
            for bv in b_av[0]:
                for iv in i_av[0]:
                    out_a.add((bv + iv) & 0xFFFFFFFF)
            return out_a
        return set()

    def _exec_block(
        start: int,
        end: int,
        in_state: tuple[dict, dict, dict, dict],
    ) -> tuple[
        list[tuple[int, tuple[dict, dict, dict, dict], dict[str, int]]],
        tuple[str, str | int, _AV] | None,
        str,
        int,
        dict[str, int],
        dict[str, tuple[str, int]],
        dict[str, _AV],
    ]:
        regs = dict(in_state[0])
        stack_words = dict(in_state[1])
        stack_bytes = dict(in_state[2])
        sym_delta: dict[str, tuple[int, int]] = dict(in_state[3])
        last_flag_reg: str | None = None
        last_cmp: tuple[str, str | int, _AV] | None = None
        add_src: dict[str, tuple[str, int]] = {}
        zext_src: dict[str, tuple[str, int]] = {}
        sub_diff_src: dict[str, tuple[str, int]] = {}
        reg_min_lb: dict[str, int] = {}
        reg_stack_src: dict[str, int] = {}
        reg_stack_dst: dict[str, int] = {}

        def _invalidate_stack_range(lo_ea: int | None, hi_ea: int | None) -> None:
            """Conservatively invalidate overlapping (or all) tracked stack slots on dynamic stack stores
            (`str`/`strh`/`strb` with non-singleton address or `stm`/`stmia`; closes NEON-R55-3)."""
            if lo_ea is None or hi_ea is None or lo_ea > hi_ea:
                for k_w in list(stack_words):
                    stack_words[k_w] = _av_unknown()
                for k_b in list(stack_bytes):
                    stack_bytes[k_b] = None
                sym_delta.clear()
                return
            for k_w in list(stack_words):
                if k_w + 3 >= lo_ea and k_w <= hi_ea:
                    stack_words[k_w] = _av_unknown()
            for k_sd in [k for k, (orig_ea, _) in sym_delta.items() if orig_ea + 3 >= lo_ea and orig_ea <= hi_ea]:
                sym_delta.pop(k_sd, None)
            if (hi_ea - lo_ea) <= 0x1000:
                w_lo = lo_ea & ~3
                w_hi = hi_ea & ~3
                for w_a in range(w_lo, w_hi + 1, 4):
                    stack_words[w_a & 0xFFFFFFFF] = _av_unknown()
                for b_a in range(lo_ea, hi_ea + 1):
                    stack_bytes[b_a & 0xFFFFFFFF] = None
            else:
                for k_b in list(stack_bytes):
                    if lo_ea <= k_b <= hi_ea:
                        stack_bytes[k_b] = None

        for i in range(start, end):
            addr, mnem, ops, _ = insns[i]
            base_m = mnem.split(".", 1)[0]
            if base_name == "UsbTxSink::availableForWrite() const" and base_m in ("str", "strb", "strh", "stm", "stmia"):
                _add_violation(f"{fn_name}@0x{addr:x}: UsbTxSink::availableForWrite() must be read-only (found {mnem} {ops})")

            if base_m == "push":
                rlist = [_norm_r(r) for r in _parse_thumb_reglist(ops)]
                sp_av = regs["sp"]
                delta = 4 * len(rlist)
                new_sp_vals = frozenset((v - delta) & 0xFFFFFFFF for v in sp_av[0])
                sp_off = (sp_av[4][0] - delta, sp_av[4][1] - delta) if sp_av[4] is not None else (0, 0)
                regs["sp"] = (new_sp_vals, frozenset(("STACK",)), 0xFFFFFFFF, False, sp_off)
                if len(new_sp_vals) == 1:
                    sp0 = next(iter(new_sp_vals))
                    for idx, r in enumerate(rlist):
                        slot = (sp0 + 4 * idx) & 0xFFFFFFFF
                        rv = regs.get(r, _av_unknown())
                        stack_words[slot] = rv
                        if rv[0]:
                            for k in range(4):
                                stack_bytes[(slot + k) & 0xFFFFFFFF] = frozenset((v >> (8 * k)) & 0xFF for v in rv[0])
                        else:
                            for k in range(4):
                                stack_bytes.pop((slot + k) & 0xFFFFFFFF, None)
                continue

            if base_m == "pop":
                rlist = [_norm_r(r) for r in _parse_thumb_reglist(ops)]
                sp_av = regs["sp"]
                delta = 4 * len(rlist)
                if len(sp_av[0]) == 1:
                    sp0 = next(iter(sp_av[0]))
                    for idx, r in enumerate(rlist):
                        if r == "pc":
                            continue
                        slot = (sp0 + 4 * idx) & 0xFFFFFFFF
                        if slot in stack_words and not (
                            stack_words[slot] == _av_unknown()
                            and all(stack_bytes.get((slot + k) & 0xFFFFFFFF) is not None for k in range(4))
                        ):
                            regs[r] = stack_words[slot]
                        elif all(stack_bytes.get((slot + k) & 0xFFFFFFFF) is not None for k in range(4)):
                            b0 = stack_bytes[slot]
                            b1 = stack_bytes[(slot + 1) & 0xFFFFFFFF]
                            b2 = stack_bytes[(slot + 2) & 0xFFFFFFFF]
                            b3 = stack_bytes[(slot + 3) & 0xFFFFFFFF]
                            comb = {
                                v0 | (v1 << 8) | (v2 << 16) | (v3 << 24)
                                for v0 in b0 for v1 in b1 for v2 in b2 for v3 in b3
                            }
                            cvals, cap = _cap_vals(comb)
                            regs[r] = (cvals, frozenset(("CONST", "UNKNOWN") if cap else ("CONST",)), max(cvals) if cvals else 0xFFFFFFFF, False, None)
                        else:
                            regs[r] = _av_unknown()
                        add_src.pop(r, None)
                        reg_stack_src.pop(r, None)
                        reg_min_lb.pop(r, None)
                    sp_off = (sp_av[4][0] + delta, sp_av[4][1] + delta) if sp_av[4] is not None else (0, 0)
                    regs["sp"] = (frozenset(((sp0 + delta) & 0xFFFFFFFF,)), frozenset(("STACK",)), 0xFFFFFFFF, False, sp_off)
                else:
                    for r in rlist:
                        if r != "pc":
                            regs[r] = _av_unknown()
                            add_src.pop(r, None)
                            reg_stack_src.pop(r, None)
                            reg_min_lb.pop(r, None)
                continue

            if base_m in ("stm", "stmia"):
                m_blk = re.match(r"^([a-z0-9]+)(!?)\s*,\s*(\{.+\})$", ops)
                if m_blk:
                    base_r, bang, rlist_s = _norm_r(m_blk.group(1)), m_blk.group(2), m_blk.group(3)
                    rlist = _parse_thumb_reglist(rlist_s)
                    b_av = regs.get(base_r, _av_unknown())
                    for bv in b_av[0]:
                        for idx_w in range(len(rlist)):
                            ea = (bv + 4 * idx_w) & 0xFFFFFFFF
                            if _is_mmio_addr(ea):
                                if not _allowed(ea):
                                    _add_violation(f"{fn_name}@0x{addr:x}: unauthorized MMIO store 0x{ea:08x} via `{mnem} {ops}`")
                                else:
                                    _record_mmio_store(ea, addr, "str", ops, None)
                    if check_prov and ("UNKNOWN" in b_av[1] or (b_av[1] <= _PTR_PROVS and b_av[4] is None)):
                        _add_violation(f"{fn_name}@0x{addr:x}: unproven/unknown stmia base register {base_r} via `{mnem} {ops}`")
                    total_w = 4 * len(rlist)
                    if len(b_av[0]) == 1 and _is_stack_addr(next(iter(b_av[0]))):
                        b0 = next(iter(b_av[0]))
                        for idx_w, r in enumerate(rlist):
                            ea = (b0 + 4 * idx_w) & 0xFFFFFFFF
                            rv = regs.get(_norm_r(r), _av_unknown())
                            for k_sd in [k for k, (orig_ea, _) in sym_delta.items() if orig_ea == ea]:
                                sym_delta.pop(k_sd, None)
                            stack_words[ea] = rv
                            if rv[0]:
                                for k in range(4):
                                    stack_bytes[(ea + k) & 0xFFFFFFFF] = frozenset((v >> (8 * k)) & 0xFF for v in rv[0])
                            else:
                                for k in range(4):
                                    stack_bytes[(ea + k) & 0xFFFFFFFF] = None
                    elif (
                        "STACK" in b_av[1]
                        or "UNKNOWN" in b_av[1]
                        or any(_is_stack_addr((bv + 4 * idx_w) & 0xFFFFFFFF) for bv in b_av[0] for idx_w in range(len(rlist)))
                    ):
                        if b_av[1] == frozenset(("STACK",)) and b_av[4] is not None and total_w > 0:
                            _invalidate_stack_range(synth_sp_base + b_av[4][0], synth_sp_base + b_av[4][1] + total_w - 1)
                        else:
                            _invalidate_stack_range(None, None)
                    if bang == "!":
                        delta = 4 * len(rlist)
                        nvals = frozenset((v + delta) & 0xFFFFFFFF for v in b_av[0])
                        noff = _ptr_off_add(b_av, _av_const(delta), is_sub=False) if b_av[1] <= _PTR_PROVS else None
                        if b_av[1] <= _PTR_PROVS and noff is None:
                            regs[base_r] = _av_unknown()
                        else:
                            regs[base_r] = (nvals, b_av[1], 0xFFFFFFFF, False, noff)
                        add_src.pop(base_r, None)
                        reg_stack_src.pop(base_r, None)
                continue

            if base_m in ("ldm", "ldmia"):
                m_blk = re.match(r"^([a-z0-9]+)(!?)\s*,\s*(\{.+\})$", ops)
                if m_blk:
                    base_r, bang, rlist_s = _norm_r(m_blk.group(1)), m_blk.group(2), m_blk.group(3)
                    rlist = [_norm_r(r) for r in _parse_thumb_reglist(rlist_s)]
                    b_av = regs.get(base_r, _av_unknown())
                    for bv in b_av[0]:
                        for idx_w in range(len(rlist)):
                            ea = (bv + 4 * idx_w) & 0xFFFFFFFF
                            if _is_mmio_addr(ea) and not _allowed(ea):
                                _add_violation(f"{fn_name}@0x{addr:x}: unauthorized MMIO load 0x{ea:08x} via `{mnem} {ops}`")
                    for idx_w, r in enumerate(rlist):
                        loaded_av: _AV | None = None
                        if len(b_av[0]) == 1:
                            ea = (next(iter(b_av[0])) + 4 * idx_w) & 0xFFFFFFFF
                            if has_ptr_params and _is_stack_addr(ea) and ea >= synth_sp_base:
                                loaded_av = entry_stack_avs.get(ea - synth_sp_base)
                            elif ea in stack_words:
                                loaded_av = stack_words[ea]
                        regs[r] = loaded_av if loaded_av is not None else _av_unknown()
                        add_src.pop(r, None)
                        reg_stack_src.pop(r, None)
                        reg_min_lb.pop(r, None)
                    if bang == "!":
                        delta = 4 * len(rlist)
                        nvals = frozenset((v + delta) & 0xFFFFFFFF for v in b_av[0])
                        noff = _ptr_off_add(b_av, _av_const(delta), is_sub=False) if b_av[1] <= _PTR_PROVS else None
                        if b_av[1] <= _PTR_PROVS and noff is None:
                            regs[base_r] = _av_unknown()
                        else:
                            regs[base_r] = (nvals, b_av[1], 0xFFFFFFFF, False, noff)
                        add_src.pop(base_r, None)
                        reg_stack_src.pop(base_r, None)
                continue

            if base_m == "blx" and ops:
                tgt_r = _norm_r(ops.split(",")[0].strip())
                for v in regs.get(tgt_r, _av_unknown())[0]:
                    if _is_mmio_addr(v) and not _allowed(v):
                        _add_violation(
                            f"{fn_name}@0x{addr:x}: indirect blx target holds unauthorized MMIO 0x{v:08x} via `{mnem} {ops}`"
                        )
            if base_m == "bl" and "__gnu_thumb1_case_" in ops:
                # Thumb-1 switch-table dispatch helper preserves r0..r7 and sp (only updates pc via lr/table).
                continue
            if base_m == "bl" and re.match(r"^[0-9a-fA-F]+\s+<[^>]+\+0x[0-9a-fA-F]+>$", ops):
                # Intra-function long branch (ARMv6-M GCC): jump without clobbering r0..r3.
                continue
            if base_m == "bl":
                m_bl_call = re.match(r"^[0-9a-fA-F]+\s+<(.+)>$", ops)
                if m_bl_call:
                    callee = _strip_clone_suffix(m_bl_call.group(1))
                    if check_prov:
                        if callee.startswith(_MEMBER_FN_CLASS_PREFIXES):
                            r0_av = regs.get("r0", _av_unknown())
                            if r0_av[1] <= {"CONST"} and 0 in r0_av[0]:
                                _add_violation(f"{fn_name}@0x{addr:x}: null `this` pointer passed to `{callee}`")
                        if allow_sketch_mmio and callee.startswith("glove1::Controller::handle("):
                            r3_av = regs.get("r3", _av_unknown())
                            if r3_av[1] <= {"CONST"} and 0 in r3_av[0]:
                                _add_violation(f"{fn_name}@0x{addr:x}: null `reply` pointer passed to `{callee}`")
                    if call_arg_log is not None:
                        slot_map = call_arg_log.setdefault(callee, {})
                        for idx_a in range(4):
                            ub_a = regs.get(f"r{idx_a}", _av_unknown())[2]
                            slot_map[idx_a] = max(slot_map.get(idx_a, 0), ub_a)
                        sp_vals = regs.get("sp", _av_unknown())[0]
                        if len(sp_vals) == 1:
                            sp0 = next(iter(sp_vals))
                            for idx_s in range(4):
                                s_av = stack_words.get((sp0 + 4 * idx_s) & 0xFFFFFFFF, _av_unknown())
                                slot_map[4 + idx_s] = max(slot_map.get(4 + idx_s, 0), s_av[2])
                        else:
                            for idx_s in range(4):
                                slot_map[4 + idx_s] = 0xFFFFFFFF
            if base_m in ("bl", "blx"):
                for r in ("r0", "r1", "r2", "r3"):
                    regs[r] = _av_unknown()
                    add_src.pop(r, None)
                    reg_stack_src.pop(r, None)
                    sym_delta.pop(r, None)
                    reg_min_lb.pop(r, None)
                    for k_z in [k for k, (src_r, _) in zext_src.items() if k == r or src_r == r]:
                        zext_src.pop(k_z, None)
                last_flag_reg = None
                last_cmp = None
                continue

            parts = [p.strip() for p in ops.split(",")] if ops else []
            dst: str | None = None

            if base_m in ("movs", "mov") and len(parts) == 2:
                rd = _norm_r(parts[0])
                imm = _parse_imm(parts[1])
                if imm is not None:
                    regs[rd] = _av_const(imm)
                    add_src.pop(rd, None)
                    reg_stack_src.pop(rd, None)
                    sym_delta.pop(rd, None)
                else:
                    src_r = _norm_r(parts[1])
                    regs[rd] = regs.get(src_r, _av_unknown())
                    if src_r in add_src:
                        add_src[rd] = add_src[src_r]
                    else:
                        add_src.pop(rd, None)
                    if src_r in reg_stack_src:
                        reg_stack_src[rd] = reg_stack_src[src_r]
                    else:
                        reg_stack_src.pop(rd, None)
                    if src_r in sym_delta:
                        sym_delta[rd] = sym_delta[src_r]
                    else:
                        sym_delta.pop(rd, None)
                dst = rd
                if base_m == "movs":
                    last_flag_reg = rd
                    last_cmp = None
            elif base_m == "cmp" and len(parts) == 2:
                ra = _norm_r(parts[0])
                imm = _parse_imm(parts[1])
                if imm is not None:
                    last_flag_reg = ra if imm == 0 else None
                    last_cmp = (ra, imm, _av_const(imm))
                else:
                    rb = _norm_r(parts[1])
                    last_flag_reg = None
                    last_cmp = (ra, rb, regs.get(rb, _av_unknown()))
            elif base_m == "tst" and len(parts) == 2:
                ra, rb = _norm_r(parts[0]), _norm_r(parts[1])
                last_flag_reg = ra if ra == rb else None
                last_cmp = None
            elif base_m == "cmn":
                last_flag_reg = None
                last_cmp = None
            elif base_m in ("mvns", "mvn", "negs", "neg") and len(parts) == 2:
                rd, rs = _norm_r(parts[0]), _norm_r(parts[1])
                s_av = regs.get(rs, _av_unknown())
                if s_av[0]:
                    fn_u = (lambda v: (~v) & 0xFFFFFFFF) if base_m.startswith("mvn") else (lambda v: (-v) & 0xFFFFFFFF)
                    vals = frozenset(fn_u(v) for v in s_av[0])
                    pure = s_av[1] <= {"CONST"}
                    regs[rd] = (vals, frozenset(("CONST",)) if pure else frozenset(("CONST", "UNKNOWN")), max(vals) if pure else 0xFFFFFFFF, False, None)
                else:
                    regs[rd] = _av_unknown()
                add_src.pop(rd, None)
                reg_stack_src.pop(rd, None)
                dst = rd
                if base_m.endswith("s"):
                    last_flag_reg = rd
                    last_cmp = None
            elif base_m in ("rsbs", "rsb") and len(parts) in (2, 3):
                rd, rs = _norm_r(parts[0]), _norm_r(parts[1])
                imm = _parse_imm(parts[2]) if len(parts) == 3 else 0
                s_av = regs.get(rs, _av_unknown())
                if imm is not None and s_av[0]:
                    vals = frozenset((imm - v) & 0xFFFFFFFF for v in s_av[0])
                    pure = s_av[1] <= {"CONST"}
                    regs[rd] = (vals, frozenset(("CONST",)) if pure else frozenset(("CONST", "UNKNOWN")), max(vals) if pure else 0xFFFFFFFF, False, None)
                else:
                    regs[rd] = _av_unknown()
                add_src.pop(rd, None)
                reg_stack_src.pop(rd, None)
                dst = rd
                if base_m.endswith("s"):
                    last_flag_reg = rd
                    last_cmp = None
            elif base_m in ("ldr", "ldrb", "ldrh", "ldrsb", "ldrsh") and len(parts) >= 2:
                rd = _norm_r(parts[0])
                rhs = ",".join(parts[1:]).strip()
                _check_mem(regs, rhs, addr, mnem, ops, is_store=False)
                m_pc = re.match(r"^\[pc,\s*#(-?(?:0x)?[0-9a-fA-F]+)\]$", rhs) if base_m == "ldr" else None
                width = 4 if base_m == "ldr" else (2 if base_m in ("ldrh", "ldrsh") else 1)
                def_ub = 0xFF if base_m == "ldrb" else (0xFFFF if base_m == "ldrh" else 0xFFFFFFFF)
                add_src.pop(rd, None)
                reg_stack_src.pop(rd, None)
                sym_delta.pop(rd, None)
                if m_pc:
                    target = ((addr + 4) & ~3) + int(m_pc.group(1), 0)
                    if target in words:
                        wv = words[target]
                        if wv in allowed_double_hi:
                            regs[rd] = _av_const(wv, dbl_hi=True)
                        elif _is_sram_sym(wv):
                            regs[rd] = _av_sram_sym(wv)
                        else:
                            regs[rd] = _av_const(wv)
                        dst = rd
                    else:
                        regs[rd] = _av_unknown()
                else:
                    eas = _eval_stack_addrs(regs, rhs)
                    # Incoming stack argument (>= synth_sp_base) for functions with pointer params.
                    if eas and all(_is_stack_addr(ea) for ea in eas):
                        if has_ptr_params and all(ea >= synth_sp_base for ea in eas):
                            if len(eas) == 1:
                                slot_off = next(iter(eas)) - synth_sp_base
                                regs[rd] = entry_stack_avs.get(slot_off, _av_unknown(def_ub))
                            else:
                                regs[rd] = _av_unknown(def_ub)
                        elif len(eas) == 1:
                            ea = next(iter(eas))
                            if base_m == "ldr" and ea in stack_words and not (
                                stack_words[ea] == _av_unknown()
                                and all(stack_bytes.get((ea + k) & 0xFFFFFFFF) is not None for k in range(width))
                            ):
                                regs[rd] = stack_words[ea]
                                reg_stack_src[rd] = ea
                                sym_delta[rd] = (ea, 0)
                                dst = rd
                            elif all(stack_bytes.get((ea + k) & 0xFFFFFFFF) is not None for k in range(width)):
                                b_sets = [stack_bytes[(ea + k) & 0xFFFFFFFF] for k in range(width)]
                                comb: set[int] = {0}
                                for k, bs in enumerate(b_sets):
                                    comb = {acc | (b << (8 * k)) for acc in comb for b in bs}
                                    if len(comb) > _MAX_ABS_VALS:
                                        comb = set(sorted(comb)[:_MAX_ABS_VALS])
                                if base_m == "ldrsb":
                                    comb = {(v | 0xFFFFFF00) if (v & 0x80) else v for v in comb}
                                elif base_m == "ldrsh":
                                    comb = {(v | 0xFFFF0000) if (v & 0x8000) else v for v in comb}
                                cvals, cap = _cap_vals(comb)
                                regs[rd] = (cvals, frozenset(("CONST", "UNKNOWN") if cap else ("CONST",)), max(cvals) if (cvals and not cap) else def_ub, False, None)
                                dst = rd
                            else:
                                regs[rd] = _av_unknown(def_ub)
                        else:
                            regs[rd] = _av_unknown(def_ub)
                    elif (
                        len(eas) == 1
                        and data_mem is not None
                        and not _is_mmio_addr(next(iter(eas)))
                        and all(((next(iter(eas)) + k) & 0xFFFFFFFF) in data_mem for k in range(width))
                    ):
                        ea = next(iter(eas))
                        val_mem = sum(data_mem[(ea + k) & 0xFFFFFFFF] << (8 * k) for k in range(width))
                        if base_m == "ldrsb" and (val_mem & 0x80):
                            val_mem |= 0xFFFFFF00
                        elif base_m == "ldrsh" and (val_mem & 0x8000):
                            val_mem |= 0xFFFF0000
                        regs[rd] = _av_const(val_mem)
                        dst = rd
                    else:
                        # Restrict `ldr [PARAM, #0] -> PARAM` strictly to exact pointer-to-pointer helpers
                        # (`put`, `put_n`, `put_uint`, `put_int`, `put_fixed2`, `number`, `integer`, `alnum_token`)
                        # at offset #0, NEVER `Controller::*` methods where r0 is `this` holding integer fields
                        # (closes NEON-R52-3 `PBC5` arbitrary pointer laundering).
                        m_b = re.match(r"^\[(r\d+|ip)(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", rhs)
                        imm_off = int(m_b.group(2), 0) if (m_b and m_b.group(2)) else 0
                        if (
                            not allow_sketch_mmio
                            and base_m == "ldr"
                            and m_b
                            and imm_off == 0
                            and base_name.startswith(_PTR_TO_PTR_PARAM_FN_PREFIXES)
                            and regs.get(_norm_r(m_b.group(1)), _av_unknown())[1] == frozenset(("PARAM",))
                        ):
                            regs[rd] = _av_param()
                        else:
                            regs[rd] = _av_unknown(def_ub)
            elif base_m in ("str", "strb", "strh") and len(parts) >= 2:
                rs = _norm_r(parts[0])
                rhs = ",".join(parts[1:]).strip()
                rs_av = regs.get(rs, _av_unknown())
                _check_mem(regs, rhs, addr, mnem, ops, is_store=True, rs_av=rs_av)
                eas = _eval_stack_addrs(regs, rhs)
                width = 4 if base_m == "str" else (2 if base_m == "strh" else 1)
                if len(eas) == 1 and _is_stack_addr(next(iter(eas))):
                    ea = next(iter(eas))
                    w_lo, w_hi = ea & ~3, (ea + width - 1) & ~3
                    for k_sd in [k for k, (orig_ea, _) in sym_delta.items() if orig_ea in (ea, w_lo, w_hi)]:
                        sym_delta.pop(k_sd, None)
                    if base_m == "str":
                        stack_words[ea] = rs_av
                        reg_stack_dst[rs] = ea
                    else:
                        stack_words[w_lo] = _av_unknown()
                        stack_words[w_hi] = _av_unknown()
                    if rs_av[0]:
                        for k in range(width):
                            stack_bytes[(ea + k) & 0xFFFFFFFF] = frozenset((v >> (8 * k)) & 0xFF for v in rs_av[0])
                    else:
                        for k in range(width):
                            stack_bytes[(ea + k) & 0xFFFFFFFF] = None
                else:
                    # Non-singleton or dynamic-offset store: conservatively invalidate overlapping (or all)
                    # stack slots whenever the address can alias the stack (closes NEON-R55-3).
                    m_st_imm = re.match(r"^\[(r\d+|sp|ip)(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", rhs)
                    m_st_reg = re.match(r"^\[(r\d+|sp|ip),\s*(r\d+|ip)\]$", rhs)
                    if m_st_imm:
                        sb_av = regs.get(_norm_r(m_st_imm.group(1)), _av_unknown())
                        s_imm = int(m_st_imm.group(2), 0) if m_st_imm.group(2) else 0
                        if "STACK" in sb_av[1] or "UNKNOWN" in sb_av[1] or any(_is_stack_addr(e) for e in eas):
                            if sb_av[1] == frozenset(("STACK",)) and sb_av[4] is not None:
                                _invalidate_stack_range(
                                    synth_sp_base + sb_av[4][0] + s_imm,
                                    synth_sp_base + sb_av[4][1] + s_imm + width - 1,
                                )
                            else:
                                _invalidate_stack_range(None, None)
                    elif m_st_reg:
                        sb_av = regs.get(_norm_r(m_st_reg.group(1)), _av_unknown())
                        si_av = regs.get(_norm_r(m_st_reg.group(2)), _av_unknown())
                        pure_non_stack = (
                            sb_av[1] in (frozenset(("PARAM",)), frozenset(("SRAM_SYM",)))
                            and "STACK" not in si_av[1]
                        ) or (
                            si_av[1] in (frozenset(("PARAM",)), frozenset(("SRAM_SYM",)))
                            and "STACK" not in sb_av[1]
                        )
                        if (not pure_non_stack) and (
                            "STACK" in sb_av[1]
                            or "STACK" in si_av[1]
                            or "UNKNOWN" in sb_av[1]
                            or "UNKNOWN" in si_av[1]
                            or any(_is_stack_addr(e) for e in eas)
                        ):
                            rng_s: tuple[int, int] | None = None
                            if sb_av[1] == frozenset(("STACK",)):
                                rng_s = _ptr_off_add(sb_av, si_av, is_sub=False)
                            elif si_av[1] == frozenset(("STACK",)):
                                rng_s = _ptr_off_add(si_av, sb_av, is_sub=False)
                            if rng_s is not None:
                                _invalidate_stack_range(
                                    synth_sp_base + rng_s[0],
                                    synth_sp_base + rng_s[1] + width - 1,
                                )
                            else:
                                _invalidate_stack_range(None, None)
                    elif any(_is_stack_addr(e) for e in eas):
                        _invalidate_stack_range(None, None)
            elif base_m in ("lsls", "lsl", "lsrs", "lsr", "asrs", "asr", "rors", "ror") and len(parts) in (2, 3):
                if len(parts) == 2:
                    rd, sh_s = _norm_r(parts[0]), parts[1]
                    rs = rd
                else:
                    rd, rs, sh_s = _norm_r(parts[0]), _norm_r(parts[1]), parts[2]
                imm = _parse_imm(sh_s)
                s_av = regs.get(rs, _av_unknown())
                sh_vals = frozenset((imm,)) if imm is not None else frozenset(v & 0xFF for v in regs.get(_norm_r(sh_s), _av_unknown())[0])
                sh_pure = (imm is not None) or (regs.get(_norm_r(sh_s), _av_unknown())[1] <= {"CONST"})
                res_vals_set: set[int] = set()
                if s_av[0] and sh_vals:
                    for val_in in s_av[0]:
                        for sh in sh_vals:
                            if base_m.startswith("lsl"):
                                rv = (val_in << sh) & 0xFFFFFFFF if sh < 32 else 0
                            elif base_m.startswith("lsr"):
                                rv = (val_in >> sh) & 0xFFFFFFFF if sh < 32 else 0
                            elif base_m.startswith("asr"):
                                sval = (val_in - 0x100000000) if (val_in & 0x80000000) else val_in
                                rv = (sval >> min(sh, 31)) & 0xFFFFFFFF
                            else:
                                rot = sh & 31
                                rv = ((val_in >> rot) | ((val_in << (32 - rot)) & 0xFFFFFFFF)) if rot else val_in
                            res_vals_set.add(rv)
                cvals, cap = _cap_vals(res_vals_set)
                pure = (s_av[1] <= {"CONST"}) and sh_pure and bool(cvals) and not cap
                if base_m.startswith("lsr") and imm is not None and 0 < imm < 32:
                    ub = min(s_av[2] >> imm, 0xFFFFFFFF >> imm)
                elif base_m.startswith("lsl") and imm is not None and 0 <= imm < 32 and s_av[2] <= (0xFFFFFFFF >> imm):
                    ub = (s_av[2] << imm) & 0xFFFFFFFF
                elif pure:
                    ub = max(cvals)
                else:
                    ub = 0xFFFFFFFF
                prov = frozenset(("CONST",)) if pure else (frozenset(("CONST", "UNKNOWN")) if cvals else frozenset(("UNKNOWN",)))
                regs[rd] = (cvals, prov, ub, False, None)
                add_src.pop(rd, None)
                reg_stack_src.pop(rd, None)
                dst = rd
                if base_m.endswith("s"):
                    last_flag_reg = rd
                    last_cmp = None
            elif base_m in ("adds", "add", "subs", "sub") and len(parts) in (2, 3):
                is_sub = base_m.startswith("sub")
                if len(parts) == 2:
                    rd, op2 = _norm_r(parts[0]), parts[1]
                    ra = rd
                else:
                    rd, ra, op2 = _norm_r(parts[0]), _norm_r(parts[1]), parts[2]
                a_av = regs.get(ra, _av_unknown())
                imm = _parse_imm(op2)
                b_av = _av_const(imm) if imm is not None else regs.get(_norm_r(op2), _av_unknown())
                comb_v: set[int] = set()
                if a_av[0] and b_av[0]:
                    for va in a_av[0]:
                        for vb in b_av[0]:
                            comb_v.add(((va - vb) if is_sub else (va + vb)) & 0xFFFFFFFF)
                cvals, cap = _cap_vals(comb_v)
                ap, bp = a_av[1], b_av[1]
                # Track exact cumulative signed offset intervals on STACK/PARAM/SRAM_SYM within SAMD21's
                # 32 KB SRAM bound ([-0x8000, +0x8000]); widen out-of-range/unbounded arithmetic to UNKNOWN
                # (closes NEON-R52-3, CARBON-R52-1, and NEON-R53-2).
                off_out: tuple[int, int] | None = None
                if ap <= {"CONST"} and bp <= {"CONST"} and cvals and not cap:
                    prov = frozenset(("CONST",))
                    ub = max(cvals)
                elif (
                    is_sub
                    and imm is None
                    and ra in sym_delta
                    and _norm_r(op2) in sym_delta
                    and sym_delta[ra][0] == sym_delta[_norm_r(op2)][0]
                    and sym_delta[ra][1] >= sym_delta[_norm_r(op2)][1]
                ):
                    diff_v = (sym_delta[ra][1] - sym_delta[_norm_r(op2)][1]) & 0xFFFFFFFF
                    cvals = frozenset((diff_v,))
                    prov = frozenset(("CONST",))
                    ub = diff_v
                    sub_diff_src[rd] = (ra, sym_delta[ra][0])
                elif (
                    is_sub
                    and ap
                    and ap == bp
                    and ap <= _PTR_PROVS
                    and a_av[4] is not None
                    and b_av[4] is not None
                    and a_av[4][0] == a_av[4][1]
                    and b_av[4][0] == b_av[4][1]
                    and a_av[4][0] >= b_av[4][0]
                ):
                    diff_v = (a_av[4][0] - b_av[4][0]) & 0xFFFFFFFF
                    cvals = frozenset((diff_v,))
                    prov = frozenset(("CONST",))
                    ub = diff_v
                elif ap and ap <= _PTR_PROVS:
                    cand_off = _ptr_off_add(a_av, b_av, is_sub=is_sub)
                    sram_ok = (ap != frozenset(("SRAM_SYM",))) or (not cvals) or all(0x20000000 <= v <= 0x20007FFF for v in cvals)
                    if cand_off is not None and sram_ok:
                        prov = ap
                        off_out = cand_off
                        ub = max(cvals) if (ap == frozenset(("SRAM_SYM",)) and bp <= {"CONST"} and cvals and not cap) else 0xFFFFFFFF
                    else:
                        prov = frozenset(("CONST", "UNKNOWN")) if cvals else frozenset(("UNKNOWN",))
                        ub = 0xFFFFFFFF
                elif (not is_sub) and bp and bp <= _PTR_PROVS:
                    cand_off = _ptr_off_add(b_av, a_av, is_sub=False)
                    sram_ok = (bp != frozenset(("SRAM_SYM",))) or (not cvals) or all(0x20000000 <= v <= 0x20007FFF for v in cvals)
                    if cand_off is not None and sram_ok:
                        prov = bp
                        off_out = cand_off
                        ub = max(cvals) if (bp == frozenset(("SRAM_SYM",)) and ap <= {"CONST"} and cvals and not cap) else 0xFFFFFFFF
                    else:
                        prov = frozenset(("CONST", "UNKNOWN")) if cvals else frozenset(("UNKNOWN",))
                        ub = 0xFFFFFFFF
                else:
                    prov = frozenset(("CONST", "UNKNOWN")) if cvals else frozenset(("UNKNOWN",))
                    if (not is_sub) and a_av[2] <= _MAX_PTR_OFF and b_av[2] <= _MAX_PTR_OFF:
                        ub = min(a_av[2] + b_av[2], 0xFFFFFFFF)
                    elif is_sub and imm is not None and 0 <= imm <= reg_min_lb.get(ra, 0) and a_av[2] <= 0xFFFFFFFF:
                        ub = max(0, a_av[2] - imm)
                    else:
                        ub = 0xFFFFFFFF
                regs[rd] = (cvals, prov, ub, False, off_out)
                if (not is_sub) and imm is not None and imm > 0 and a_av[4] is None and a_av[2] + imm <= 0xFFFFFFFF:
                    reg_min_lb[rd] = reg_min_lb.get(ra, 0) + imm
                elif is_sub and imm is not None and 0 <= imm <= reg_min_lb.get(ra, 0):
                    reg_min_lb[rd] = reg_min_lb.get(ra, 0) - imm
                else:
                    reg_min_lb.pop(rd, None)
                if (not is_sub) and imm is not None and imm >= 0 and rd != ra:
                    add_src[rd] = (ra, imm)
                elif is_sub and imm is not None and 0 <= imm <= _MAX_PTR_OFF and rd != ra:
                    add_src[rd] = (ra, -imm)
                else:
                    add_src.pop(rd, None)
                if imm is not None and ra in sym_delta:
                    sd_ea, sd_off = sym_delta[ra]
                    sym_delta[rd] = (sd_ea, sd_off - imm if is_sub else sd_off + imm)
                else:
                    sym_delta.pop(rd, None)
                if not (is_sub and imm is None and rd in sub_diff_src and sub_diff_src[rd][0] == ra):
                    sub_diff_src.pop(rd, None)
                if rd != ra:
                    reg_stack_src.pop(rd, None)
                dst = rd
                if base_m.endswith("s"):
                    last_flag_reg = rd
                    last_cmp = (rd, 0, _av_const(0)) if is_sub else None
            elif base_m in ("orrs", "orr", "ands", "and", "eors", "eor", "bics", "bic", "muls", "mul") and len(parts) in (2, 3):
                if len(parts) == 2:
                    rd, rs = _norm_r(parts[0]), _norm_r(parts[1])
                    ra = rd
                else:
                    rd, ra, rs = _norm_r(parts[0]), _norm_r(parts[1]), _norm_r(parts[2])
                a_av, b_av = regs.get(ra, _av_unknown()), regs.get(rs, _av_unknown())
                comb_b: set[int] = set()
                if a_av[0] and b_av[0]:
                    for va in a_av[0]:
                        for vb in b_av[0]:
                            if base_m.startswith("orr"):
                                comb_b.add((va | vb) & 0xFFFFFFFF)
                            elif base_m.startswith("and"):
                                comb_b.add((va & vb) & 0xFFFFFFFF)
                            elif base_m.startswith("eor"):
                                comb_b.add((va ^ vb) & 0xFFFFFFFF)
                            elif base_m.startswith("bic"):
                                comb_b.add((va & (~vb & 0xFFFFFFFF)) & 0xFFFFFFFF)
                            else:
                                comb_b.add((va * vb) & 0xFFFFFFFF)
                cvals, cap = _cap_vals(comb_b)
                pure = (a_av[1] <= {"CONST"}) and (b_av[1] <= {"CONST"}) and bool(cvals) and not cap
                if pure:
                    ub = max(cvals)
                elif base_m.startswith("and"):
                    ub = min(a_av[2], b_av[2])
                elif base_m.startswith("mul") and a_av[2] <= _MAX_PTR_OFF and b_av[2] <= _MAX_PTR_OFF and a_av[2] * b_av[2] <= 0xFFFFFFFF:
                    ub = a_av[2] * b_av[2]
                else:
                    ub = 0xFFFFFFFF
                prov = frozenset(("CONST",)) if pure else (frozenset(("CONST", "UNKNOWN")) if cvals else frozenset(("UNKNOWN",)))
                regs[rd] = (cvals, prov, ub, False, None)
                add_src.pop(rd, None)
                reg_stack_src.pop(rd, None)
                dst = rd
                if base_m.endswith("s"):
                    last_flag_reg = rd
                    last_cmp = None
            elif base_m in ("uxtb", "uxth", "sxtb", "sxth", "rev", "rev16", "revsh") and len(parts) == 2:
                rd, rs = _norm_r(parts[0]), _norm_r(parts[1])
                s_av = regs.get(rs, _av_unknown())
                out_u: set[int] = set()
                for v in s_av[0]:
                    if base_m == "uxtb":
                        out_u.add(v & 0xFF)
                    elif base_m == "uxth":
                        out_u.add(v & 0xFFFF)
                    elif base_m == "sxtb":
                        b = v & 0xFF
                        out_u.add((b | 0xFFFFFF00) if (b & 0x80) else b)
                    elif base_m == "sxth":
                        h = v & 0xFFFF
                        out_u.add((h | 0xFFFF0000) if (h & 0x8000) else h)
                    elif base_m == "rev":
                        out_u.add(((v & 0xFF) << 24) | (((v >> 8) & 0xFF) << 16) | (((v >> 16) & 0xFF) << 8) | ((v >> 24) & 0xFF))
                    elif base_m == "rev16":
                        lo = ((v & 0xFF) << 8) | ((v >> 8) & 0xFF)
                        hi = (((v >> 16) & 0xFF) << 8) | ((v >> 24) & 0xFF)
                        out_u.add(lo | (hi << 16))
                    else:
                        h = ((v & 0xFF) << 8) | ((v >> 8) & 0xFF)
                        out_u.add((h | 0xFFFF0000) if (h & 0x8000) else h)
                cvals = frozenset(out_u)
                pure = (s_av[1] <= {"CONST"}) and bool(cvals)
                ub = max(cvals) if pure else (0xFF if base_m == "uxtb" else (0xFFFF if base_m == "uxth" else 0xFFFFFFFF))
                prov = frozenset(("CONST",)) if pure else (frozenset(("CONST", "UNKNOWN")) if cvals else frozenset(("UNKNOWN",)))
                regs[rd] = (cvals, prov, ub, False, None)
                add_src.pop(rd, None)
                reg_stack_src.pop(rd, None)
                for k_z in [k for k, (src_r, _) in zext_src.items() if k == rd or src_r == rd]:
                    zext_src.pop(k_z, None)
                if base_m == "uxth" and rd != rs:
                    zext_src[rd] = (rs, 0xFFFF)
                elif base_m == "uxtb" and rd != rs:
                    zext_src[rd] = (rs, 0xFF)
                dst = rd
            elif parts and re.match(r"^(?:r\d+|ip)$", parts[0]) and base_m not in ("cmp", "cmn", "tst", "str", "strb", "strh", "cbz", "cbnz"):
                rd = _norm_r(parts[0])
                regs[rd] = _av_unknown()
                add_src.pop(rd, None)
                reg_stack_src.pop(rd, None)
                reg_min_lb.pop(rd, None)
                for k_z in [k for k, (src_r, _) in zext_src.items() if k == rd or src_r == rd]:
                    zext_src.pop(k_z, None)
                if base_m.endswith("s"):
                    last_flag_reg = rd
                    last_cmp = None

            if dst is not None:
                if base_m not in ("uxth", "uxtb"):
                    for k_z in [k for k, (src_r, _) in zext_src.items() if k == dst or src_r == dst]:
                        zext_src.pop(k_z, None)
                if base_m not in ("adds", "add", "subs", "sub"):
                    reg_min_lb.pop(dst, None)
                dav = regs[dst]
                if not dav[3]:
                    for val in dav[0]:
                        if _is_mmio_addr(val) and not _allowed(val):
                            _add_violation(f"{fn_name}@0x{addr:x}: synthesized unauthorized MMIO 0x{val:08x} via `{mnem} {ops}`")

        # Produce outgoing states for CFG successors, applying exact Z==1 zero-refinement AND unsigned
        # upper-bound refinement (`cmp r, bound; bhi/bhs/blo/bls`) on branch edges.
        last_idx = end - 1
        _laddr, lmnem, lops, _ = insns[last_idx]
        lbase = lmnem.split(".", 1)[0]
        out_edges: list[tuple[int, tuple[dict, dict, dict, dict], dict[str, int]]] = []
        base_out = (regs, stack_words, stack_bytes, sym_delta)

        def _refine_ub(
            er: dict[str, _AV],
            esw: dict[int, _AV],
            reg_name: str,
            bound: int,
            refined: dict[str, int],
        ) -> None:
            av = er.get(reg_name)
            if av is not None and av[4] is None:
                if bound < av[2]:
                    er[reg_name] = (av[0], av[1], bound, av[3], None)
                    slot = reg_stack_src.get(reg_name)
                    if slot is not None and esw.get(slot) == av:
                        esw[slot] = (av[0], av[1], bound, av[3], None)
                if bound <= _MAX_PTR_OFF:
                    prev_b = refined.get(reg_name)
                    refined[reg_name] = bound if prev_b is None else min(prev_b, bound)

        for succ in insn_succs[last_idx]:
            if succ not in blocks:
                continue
            edge_regs = dict(regs)
            edge_sw = dict(stack_words)
            refined: dict[str, int] = {}
            is_fallthrough = succ == last_idx + 1
            # Prune provably dead `bhi` fallthrough on unsigned `0 - 1` underflow (`subs r3, r5, #1; cmp r3, #63; bhi err`
            # when `r5 == 0` -> `0xFFFFFFFF > 63` always branches to `err` and never enters the `1..64` body).
            if last_cmp is not None and lbase == "bhi" and is_fallthrough:
                c_lhs, _c_rhs, c_rhs_av = last_cmp
                lhs_av = regs.get(c_lhs, _av_unknown())
                if lhs_av[1] <= {"CONST"} and len(lhs_av[0]) == 1 and c_rhs_av[1] <= {"CONST"} and len(c_rhs_av[0]) == 1:
                    lv, rv = next(iter(lhs_av[0])), next(iter(c_rhs_av[0]))
                    if lv == 0xFFFFFFFF and lv > rv:
                        continue
            if lbase == "bne" and is_fallthrough:
                if last_flag_reg is not None:
                    edge_regs[last_flag_reg] = _av_const(0)
                    if last_flag_reg in reg_stack_dst:
                        edge_sw[reg_stack_dst[last_flag_reg]] = _av_const(0)
                elif last_cmp is not None and last_cmp[2][1] <= {"CONST"} and len(last_cmp[2][0]) == 1:
                    edge_regs[last_cmp[0]] = last_cmp[2]
                    if last_cmp[0] in reg_stack_dst:
                        edge_sw[reg_stack_dst[last_cmp[0]]] = last_cmp[2]
            elif lbase == "beq" and not is_fallthrough:
                if last_flag_reg is not None:
                    edge_regs[last_flag_reg] = _av_const(0)
                    if last_flag_reg in reg_stack_dst:
                        edge_sw[reg_stack_dst[last_flag_reg]] = _av_const(0)
                elif last_cmp is not None and last_cmp[2][1] <= {"CONST"} and len(last_cmp[2][0]) == 1:
                    edge_regs[last_cmp[0]] = last_cmp[2]
                    if last_cmp[0] in reg_stack_dst:
                        edge_sw[reg_stack_dst[last_cmp[0]]] = last_cmp[2]
            elif lbase == "cbz" and not is_fallthrough:
                cb_r = _norm_r(lops.split(",")[0].strip())
                edge_regs[cb_r] = _av_const(0)
                if cb_r in reg_stack_dst:
                    edge_sw[reg_stack_dst[cb_r]] = _av_const(0)
            elif lbase == "cbnz" and is_fallthrough:
                cb_r = _norm_r(lops.split(",")[0].strip())
                edge_regs[cb_r] = _av_const(0)
                if cb_r in reg_stack_dst:
                    edge_sw[reg_stack_dst[cb_r]] = _av_const(0)
            if last_cmp is not None:
                c_lhs, c_rhs, c_rhs_av = last_cmp
                rhs_ub = c_rhs_av[2]
                bound: int | None = None
                if lbase == "bhi" and is_fallthrough and rhs_ub <= _MAX_PTR_OFF:
                    bound = rhs_ub
                elif lbase in ("bhs", "bcs") and is_fallthrough and rhs_ub <= _MAX_PTR_OFF:
                    bound = max(0, rhs_ub - 1)
                elif lbase in ("blo", "bcc") and not is_fallthrough and rhs_ub <= _MAX_PTR_OFF:
                    bound = max(0, rhs_ub - 1)
                elif lbase == "bls" and not is_fallthrough and rhs_ub <= _MAX_PTR_OFF:
                    bound = rhs_ub
                if bound is not None:
                    _refine_ub(edge_regs, edge_sw, c_lhs, bound, refined)
                    if c_lhs in add_src:
                        orig_r, add_k = add_src[c_lhs]
                        _refine_ub(edge_regs, edge_sw, orig_r, max(0, bound - add_k), refined)
                    if c_lhs in zext_src:
                        orig_r, zmask = zext_src[c_lhs]
                        orig_av = edge_regs.get(orig_r)
                        if orig_av is not None and orig_av[4] is None and orig_av[2] <= zmask:
                            _refine_ub(edge_regs, edge_sw, orig_r, bound, refined)
                if isinstance(c_rhs, str):
                    lhs_av = regs.get(c_lhs, _av_unknown())
                    lhs_ub = lhs_av[2] if lhs_av[4] is None else 0xFFFFFFFF
                    rhs_bound: int | None = None
                    if lbase == "bls" and is_fallthrough and lhs_ub <= _MAX_PTR_OFF:
                        rhs_bound = max(0, lhs_ub - 1)
                    elif lbase in ("blo", "bcc") and is_fallthrough and lhs_ub <= _MAX_PTR_OFF:
                        rhs_bound = lhs_ub
                    elif lbase == "bhi" and not is_fallthrough and lhs_ub <= _MAX_PTR_OFF:
                        rhs_bound = max(0, lhs_ub - 1)
                    elif lbase in ("bhs", "bcs") and not is_fallthrough and lhs_ub <= _MAX_PTR_OFF:
                        rhs_bound = lhs_ub
                    if rhs_bound is not None:
                        _refine_ub(edge_regs, edge_sw, c_rhs, rhs_bound, refined)
                        if c_rhs in zext_src:
                            orig_r, zmask = zext_src[c_rhs]
                            orig_av = edge_regs.get(orig_r)
                            if orig_av is not None and orig_av[4] is None and orig_av[2] <= zmask:
                                _refine_ub(edge_regs, edge_sw, orig_r, rhs_bound, refined)
            out_edges.append((succ, (edge_regs, edge_sw, dict(stack_bytes), dict(sym_delta)), refined))
        if not out_edges and lbase == "bl" and "__gnu_thumb1_case_" in lops:
            return [(last_idx, base_out, {})], last_cmp, lbase, last_idx, reg_stack_src, zext_src, sub_diff_src, regs
        return out_edges, last_cmp, lbase, last_idx, reg_stack_src, zext_src, sub_diff_src, regs

    block_hdr_exit: dict[
        int,
        tuple[
            tuple[str, str | int, _AV] | None,
            str,
            dict[str, int],
            dict[str, tuple[str, int]],
            dict[str, _AV],
            int,
            int,
        ],
    ] = {}

    def _prove_backedge_trips(
        b_start: int,
        succ: int,
        last_cmp: tuple[str, str | int, _AV] | None,
        lbase: str,
        out_regs: dict[str, _AV],
        out_sw: dict[int, _AV],
        out_sym: dict[str, tuple[int, int]],
        reg_stack_src: dict[str, int],
        sub_diff_src: dict[str, tuple[str, int]],
    ) -> int | None:
        key = (b_start, succ)
        if key in loop_proven_trips:
            return loop_proven_trips[key]
        if succ not in loop_init:
            return None
        # Refuse finite trip counts when the target loop header has multiple incoming back-edges
        # (prevents one back-edge from resetting a counter bounded by another; closes NEON-R55-2 U4).
        if len(header_backedge_preds.get(succ, ())) > 1:
            return None
        lblocks = _natural_loop_blocks(b_start, succ)
        init_regs, init_sw, init_sym = loop_init[succ]
        # Support tail-tested loops (`cmp; bne/blo/blt succ`), Cortex-M0+ inverted-branch trampolines
        # (`pred: cmp r, #K; beq exit; b_start: b.n succ`), AND header-tested while/for loops
        # (`succ: cmp ...; beq/bhi/bhs/bge exit` or 2-block `while (ok && j < N)` where `ft_succ` dominates `b_start`).
        candidates: list[tuple[tuple[str, str | int, _AV] | None, str, dict[str, int], bool]] = [
            (last_cmp, lbase, reg_stack_src, False),
        ]
        b_st, b_en = blocks[b_start]
        if lbase == "b" and last_cmp is None and b_en == b_st + 1 and len(block_preds[b_start]) == 1:
            pred_b = next(iter(block_preds[b_start]))
            if pred_b in block_hdr_exit:
                p_cmp, p_lbase, p_ssrc, _pz, _pr, _pe, p_ft = block_hdr_exit[pred_b]
                if p_ft == b_start:
                    inv_br = {"beq": "bne", "bge": "blt", "bhs": "blo", "bcs": "blo", "bhi": "bls", "bgt": "ble"}
                    if p_lbase in inv_br:
                        candidates.append((p_cmp, inv_br[p_lbase], p_ssrc, False))
        if lbase == "b" and succ in block_hdr_exit:
            h_cmp, h_lbase, h_ssrc, _hz, _hr, _he, h_ft = block_hdr_exit[succ]
            candidates.append((h_cmp, h_lbase, h_ssrc, True))
            if h_ft in dom[b_start] and h_ft in block_hdr_exit:
                h2_cmp, h2_lbase, h2_ssrc, _hz2, _hr2, _he2, _hf2 = block_hdr_exit[h_ft]
                candidates.append((h2_cmp, h2_lbase, h2_ssrc, True))
        for eff_cmp, eff_lbase, eff_stack_src, is_header_exit in candidates:
            if eff_cmp is None:
                continue
            lhs_r, rhs_k, _rhs_av = eff_cmp
            # Case A: Counted integer loop (`cmp r_cnt, #K; bne/blt/blo/bcc/bls` or reversed `cmp r_bound, r_cnt; bhi/bgt`
            # where the upper bound is a constant or loop-invariant register with `ub <= _MAX_PROVEN_LOOP_TRIPS`).
            cnt_brs = ("beq", "bge", "bhs", "bcs", "bhi", "bgt") if is_header_exit else ("bne", "blt", "blo", "bcc", "bls")
            if eff_lbase in cnt_brs and isinstance(rhs_k, int) and 0 <= rhs_k <= _MAX_PROVEN_LOOP_TRIPS:
                c1_av = out_regs.get(lhs_r, _av_unknown())
                if lhs_r in eff_stack_src and eff_stack_src[lhs_r] in init_sw:
                    c0_av = init_sw[eff_stack_src[lhs_r]]
                else:
                    c0_av = init_regs.get(lhs_r, _av_unknown())
                if c0_av[1] <= {"CONST"} and len(c0_av[0]) == 1 and c1_av[1] <= {"CONST"} and c1_av[0]:
                    c0 = next(iter(c0_av[0]))
                    step = min(c1_av[0]) - c0
                    eq_ok = (eff_lbase not in ("bne", "beq")) or (
                        len(c1_av[0]) == 1 and c0 < rhs_k and (rhs_k - c0) % step == 0
                    )
                    if (
                        0 <= c0 <= rhs_k
                        and step > 0
                        and max(c1_av[0]) <= 0x7FFFFFFF
                        and eq_ok
                        and _ind_var_monotone_in_loop(
                            lblocks, succ, lhs_r, ascending=True, max_bound=rhs_k, spill_slot=eff_stack_src.get(lhs_r)
                        )
                    ):
                        incl = 1 if ((not is_header_exit and eff_lbase == "bls") or (is_header_exit and eff_lbase in ("bhi", "bgt"))) else 0
                        trips = (rhs_k + incl - c0 + step - 1) // step
                        if 0 < trips <= _MAX_PROVEN_LOOP_TRIPS:
                            loop_proven_trips[key] = trips
                            return trips
            if (not is_header_exit) and eff_lbase in ("bhi", "bgt", "bcs", "bhs", "bge") and isinstance(rhs_k, str):
                bound_av = out_regs.get(lhs_r, _av_unknown())
                cnt_av = out_regs.get(rhs_k, _av_unknown())
                if (
                    bound_av[4] is None
                    and bound_av[2] <= _MAX_PROVEN_LOOP_TRIPS
                    and init_regs.get(lhs_r) == bound_av
                    and cnt_av[1] <= {"CONST"}
                    and cnt_av[0]
                    and max(cnt_av[0]) <= 0x7FFFFFFF
                ):
                    incl = 1 if eff_lbase in ("bcs", "bhs", "bge") else 0
                    if rhs_k in eff_stack_src and eff_stack_src[rhs_k] in init_sw:
                        c0_av = init_sw[eff_stack_src[rhs_k]]
                    else:
                        c0_av = init_regs.get(rhs_k, _av_unknown())
                    if c0_av[1] <= {"CONST"} and len(c0_av[0]) == 1:
                        c0 = next(iter(c0_av[0]))
                        step = min(cnt_av[0]) - c0
                        if (
                            0 <= c0 <= bound_av[2]
                            and step > 0
                            and _ind_var_monotone_in_loop(
                                lblocks, succ, rhs_k, ascending=True, max_bound=bound_av[2], spill_slot=eff_stack_src.get(rhs_k)
                            )
                        ):
                            trips = (bound_av[2] + incl - c0 + step - 1) // step
                            if 0 < trips <= _MAX_PROVEN_LOOP_TRIPS:
                                loop_proven_trips[key] = trips
                                return trips
                    elif rhs_k in sub_diff_src:
                        # Sound pointer-difference counter (`subs r_cnt, r_ptr, r_base` where `r_base` is loaded from
                        # a loop-invariant stack slot `base_slot` and `r_ptr` advances monotonically from `base_slot + c0`).
                        ptr_r, base_slot = sub_diff_src[rhs_k]
                        isym = init_sym.get(ptr_r)
                        osym = out_sym.get(ptr_r)
                        if (
                            isym is not None
                            and osym is not None
                            and isym[0] == base_slot
                            and osym[0] == base_slot
                            and init_sw.get(base_slot) == out_sw.get(base_slot)
                        ):
                            c0, c1 = isym[1], osym[1]
                            step = c1 - c0
                            if (
                                0 <= c0 <= bound_av[2]
                                and step > 0
                                and _ind_var_monotone_in_loop(
                                    lblocks, succ, ptr_r, ascending=True, max_bound=0x7FFFFFFF, spill_slot=None
                                )
                            ):
                                trips = (bound_av[2] + incl - c0 + step - 1) // step
                                if 0 < trips <= _MAX_PROVEN_LOOP_TRIPS:
                                    loop_proven_trips[key] = trips
                                    return trips
            # Case B: Count-down integer loop (`subs r_cnt, #k; bne/bhi/bgt`).
            if (not is_header_exit) and eff_lbase in ("bne", "bhi", "bgt") and rhs_k == 0:
                if lhs_r in eff_stack_src and eff_stack_src[lhs_r] in init_sw:
                    c0_av = init_sw[eff_stack_src[lhs_r]]
                else:
                    c0_av = init_regs.get(lhs_r, _av_unknown())
                c1_av = out_regs.get(lhs_r, _av_unknown())
                if c0_av[1] <= {"CONST"} and len(c0_av[0]) == 1 and c1_av[1] <= {"CONST"} and len(c1_av[0]) == 1:
                    c0, c1 = next(iter(c0_av[0])), next(iter(c1_av[0]))
                    step = c0 - c1
                    # Both `bne` and unsigned `bhi` (`> 0`) wrap past 0 to 0xFFFFFFFF if `step` does not divide `c0`
                    # (closes NEON-R55-2 U2).
                    div_ok = (eff_lbase not in ("bne", "bhi")) or (c0 % step == 0)
                    if (
                        1 <= c0 <= _MAX_PROVEN_LOOP_TRIPS
                        and step > 0
                        and div_ok
                        and _ind_var_monotone_in_loop(
                            lblocks, succ, lhs_r, ascending=False, max_bound=c0, spill_slot=eff_stack_src.get(lhs_r)
                        )
                    ):
                        trips = (c0 + step - 1) // step
                        if 0 < trips <= _MAX_PROVEN_LOOP_TRIPS:
                            loop_proven_trips[key] = trips
                            return trips
            # Case C: Same-provenance bounded pointer-end loop (`cmp r_ptr, r_end`).
            if isinstance(rhs_k, str):
                for ptr_r, end_r, ptr_is_lhs in ((lhs_r, rhs_k, True), (rhs_k, lhs_r, False)):
                    is_eq = (eff_lbase == "beq") if is_header_exit else (eff_lbase == "bne")
                    incl_ptr = False
                    if not is_eq:
                        if ptr_is_lhs:
                            if is_header_exit:
                                if eff_lbase in ("bhs", "bcs", "bge"):
                                    incl_ptr = False
                                elif eff_lbase in ("bhi", "bgt"):
                                    incl_ptr = True
                                else:
                                    continue
                            else:
                                if eff_lbase in ("blo", "bcc", "blt"):
                                    incl_ptr = False
                                elif eff_lbase in ("bls", "ble"):
                                    incl_ptr = True
                                else:
                                    continue
                        else:
                            if is_header_exit:
                                if eff_lbase in ("bls", "ble"):
                                    incl_ptr = False
                                elif eff_lbase in ("blo", "bcc", "blt"):
                                    incl_ptr = True
                                else:
                                    continue
                            else:
                                if eff_lbase in ("bhi", "bgt"):
                                    incl_ptr = False
                                elif eff_lbase in ("bhs", "bcs", "bge"):
                                    incl_ptr = True
                                else:
                                    continue
                    end_av = out_regs.get(end_r, _av_unknown())
                    if is_header_exit and end_r in eff_stack_src and eff_stack_src[end_r] in out_sw:
                        end_av = out_sw[eff_stack_src[end_r]]
                    if not (end_av[1] <= _PTR_PROVS and end_av[4] is not None and -0x2000 <= end_av[4][0] <= end_av[4][1] <= 0x2000):
                        continue
                    end_inv = (init_regs.get(end_r) == end_av) or (
                        end_r in eff_stack_src and init_sw.get(eff_stack_src[end_r]) == end_av and out_sw.get(eff_stack_src[end_r]) == end_av
                    )
                    if not end_inv:
                        continue
                    ptr_init = init_regs.get(ptr_r, _av_unknown())
                    if (ptr_init[1] != end_av[1] or ptr_init[4] is None) and ptr_r in eff_stack_src:
                        ptr_init = init_sw.get(eff_stack_src[ptr_r], _av_unknown())
                    ptr_out = out_regs.get(ptr_r, _av_unknown())
                    if (
                        ptr_init[1] == end_av[1]
                        and ptr_out[1] == end_av[1]
                        and ptr_init[4] is not None
                        and ptr_out[4] is not None
                        and ptr_init[4][0] <= end_av[4][1]
                    ):
                        step = ptr_out[4][0] - ptr_init[4][1]
                        if step <= 0:
                            continue
                        if is_eq:
                            exact_step = (
                                ptr_init[4][0] == ptr_init[4][1]
                                and ptr_out[4][0] == ptr_out[4][1]
                                and (ptr_out[4][0] - ptr_init[4][0]) == step
                            )
                            if not exact_step:
                                continue
                            if step == 1:
                                # Step-1 equality hits every integer >= init (header `beq` exits at `==`;
                                # tail `bne` increments first so requires strict `init < end_lo`).
                                if is_header_exit:
                                    if ptr_init[4][1] > end_av[4][0]:
                                        continue
                                elif ptr_init[4][1] >= end_av[4][0]:
                                    continue
                            else:
                                # Step > 1 equality requires exact singleton `end` with exact divisibility
                                # (closes NEON-R55-2 U3 non-divisible pointer step skip).
                                if not (
                                    end_av[4][0] == end_av[4][1]
                                    and ptr_init[4][0] < end_av[4][0]
                                    and (end_av[4][0] - ptr_init[4][0]) % step == 0
                                ):
                                    continue
                        if not _ind_var_monotone_in_loop(
                            lblocks, succ, ptr_r, ascending=True, max_bound=0x7FFFFFFF, spill_slot=eff_stack_src.get(ptr_r)
                        ):
                            continue
                        span = (end_av[4][1] - ptr_init[4][0]) + (1 if incl_ptr else 0)
                        trips = (span + step - 1) // step
                        if 0 < trips <= _MAX_PROVEN_LOOP_TRIPS:
                            loop_proven_trips[key] = trips
                            return trips
        return None

    # Worklist fixpoint starting from block 0, plus seeding any unvisited switch-table / unreachable blocks.
    block_in: dict[int, tuple[dict, dict, dict, dict]] = {0: _entry_state()}
    loop_init[0] = (dict(block_in[0][0]), dict(block_in[0][1]), dict(block_in[0][3]))
    worklist: list[int] = [0]
    visit_count: dict[int, int] = {}
    switch_states: list[tuple[dict, dict, dict, dict]] = []

    def _drain_worklist() -> None:
        while worklist:
            best_i = min(range(len(worklist)), key=lambda idx: rpo_rank.get(worklist[idx], worklist[idx]))
            b_start = worklist.pop(best_i)
            cnt = visit_count.get(b_start, 0) + 1
            if cnt > _CFG_HARD_CAP:
                _add_violation(
                    f"{fn_name}@0x{insns[b_start][0]:x}: CFG abstract fixpoint did not converge after {_CFG_HARD_CAP} visits"
                )
                continue
            visit_count[b_start] = cnt
            start, end = blocks[b_start]
            in_s = block_in[b_start]
            edges, last_cmp, lbase, last_idx, reg_stack_src, zext_src, sub_diff_src, block_out_regs = _exec_block(start, end, in_s)
            if last_cmp is not None and lbase in ("beq", "bge", "bhs", "bcs", "bhi", "bgt", "bls", "ble", "blo", "bcc"):
                ft_succ = last_idx + 1
                taken_succs = [s for s in insn_succs[last_idx] if s != ft_succ]
                exit_succ = taken_succs[0] if taken_succs else -1
                block_hdr_exit[b_start] = (
                    last_cmp,
                    lbase,
                    dict(reg_stack_src),
                    dict(zext_src),
                    dict(block_out_regs),
                    exit_succ,
                    ft_succ,
                )
            if (end - 1) in switch_dispatch_indices:
                switch_states.append((dict(in_s[0]), dict(in_s[1]), dict(in_s[2]), dict(in_s[3])))
            for succ, out_s, refined in edges:
                if succ not in blocks:
                    continue
                is_backedge = (
                    succ in block_in
                    and (
                        succ in dom[b_start]
                        or (succ <= b_start and b_start in non_nat_reachable[succ])
                    )
                )
                if succ not in loop_init:
                    loop_init[succ] = (dict(out_s[0]), dict(out_s[1]), dict(out_s[3]))
                proven_trips = (
                    _prove_backedge_trips(b_start, succ, last_cmp, lbase, out_s[0], out_s[1], out_s[3], reg_stack_src, sub_diff_src)
                    if is_backedge
                    else None
                )
                force_widen = visit_count.get(succ, 0) >= _CFG_WIDEN_CAP
                joined, changed = _join_states(
                    block_in.get(succ),
                    out_s,
                    is_backedge=is_backedge,
                    b_start=b_start,
                    succ=succ,
                    proven_trips=proven_trips,
                    refined_bounds=refined,
                    force_widen=force_widen,
                )
                if changed:
                    block_in[succ] = joined
                    if succ not in worklist:
                        worklist.append(succ)

    _drain_worklist()
    # Seed only unvisited CFG root blocks (in-degree 0, e.g. __gnu_thumb1_case_* switch case arms) so
    # fall-through blocks inside a switch arm inherit only their real predecessor state (never polluted by switch_states).
    in_deg: dict[int, int] = {b: 0 for b in sorted_leaders}
    for b_start, (_st, en) in blocks.items():
        for succ in insn_succs[en - 1]:
            if succ in in_deg:
                in_deg[succ] += 1
    unvisited_roots = [b for b in sorted_leaders if b not in block_in and in_deg[b] == 0]
    if unvisited_roots:
        fallback_seed = switch_states[-1] if switch_states else _entry_state()
        for b in unvisited_roots:
            block_in[b] = (dict(fallback_seed[0]), dict(fallback_seed[1]), dict(fallback_seed[2]), dict(fallback_seed[3]))
            loop_init[b] = (dict(fallback_seed[0]), dict(fallback_seed[1]), dict(fallback_seed[3]))
            worklist.append(b)
        _drain_worklist()
    unvisited_rem = [b for b in sorted_leaders if b not in block_in]
    if unvisited_rem:
        fallback_seed = switch_states[-1] if switch_states else _entry_state()
        for b in unvisited_rem:
            block_in[b] = (dict(fallback_seed[0]), dict(fallback_seed[1]), dict(fallback_seed[2]), dict(fallback_seed[3]))
            loop_init[b] = (dict(fallback_seed[0]), dict(fallback_seed[1]), dict(fallback_seed[3]))
            worklist.append(b)
        _drain_worklist()

    return violations


class _Thumb1Machine:
    """Unified Cortex-M0+ Thumb-1 ELF machine simulator supporting full ALU/shift/carry/rotate/byte-swap/
    block-transfer/indirect-blx instructions and ARM EABI soft-float + integer-division helpers."""

    def __init__(
        self,
        fn_lines: dict[str, list[str]],
        load_names: list[str],
        base_mem: dict[int, int],
        *,
        mmio_read_hook=None,
        mmio_write_hook=None,
        bl_hook=None,
        blx_hook=None,
        addr_to_sym: dict[int, str] | None = None,
    ) -> None:
        self.addr_to_insn: dict[int, tuple[int, str, str, str]] = {}
        self.addr_to_next: dict[int, int] = {}
        self.word_pool: dict[int, int] = {}
        self.fn_entry: dict[str, int] = {}
        for name in load_names:
            if name not in fn_lines:
                continue
            insns, words = _extract_fn_insns(fn_lines[name])
            if not insns:
                continue
            self.fn_entry[name] = insns[0][0]
            self.word_pool.update(words)
            for idx, insn in enumerate(insns):
                self.addr_to_insn[insn[0]] = insn
                if idx + 1 < len(insns):
                    self.addr_to_next[insn[0]] = insns[idx + 1][0]
        self.mem: dict[int, int] = dict(base_mem)
        self.regs: dict[str, int] = {f"r{i}": 0 for i in range(13)}
        self.regs["sp"] = 0x20007F00
        self.regs["lr"] = 0xFFFFFFFE
        self.flags = {"N": False, "Z": False, "C": False, "V": False}
        self.mmio_read_hook = mmio_read_hook
        self.mmio_write_hook = mmio_write_hook
        self.bl_hook = bl_hook
        self.blx_hook = blx_hook
        self.addr_to_sym = addr_to_sym or {}

    def rreg(self, name: str) -> int:
        return self.regs["r12" if name == "ip" else name]

    def wreg(self, name: str, val: int) -> None:
        self.regs["r12" if name == "ip" else name] = val & 0xFFFFFFFF

    def read_u8(self, addr: int) -> int:
        a = addr & 0xFFFFFFFF
        if self.mmio_read_hook is not None:
            v = self.mmio_read_hook(a)
            if v is not None:
                return v & 0xFF
        return self.mem.get(a, 0)

    def read_u16(self, addr: int) -> int:
        a = addr & 0xFFFFFFFF
        return self.read_u8(a) | (self.read_u8(a + 1) << 8)

    def read_u32(self, addr: int) -> int:
        a = addr & 0xFFFFFFFF
        if a in self.word_pool:
            return self.word_pool[a]
        return self.read_u8(a) | (self.read_u8(a + 1) << 8) | (self.read_u8(a + 2) << 16) | (self.read_u8(a + 3) << 24)

    def write_u8(self, addr: int, val: int) -> None:
        a = addr & 0xFFFFFFFF
        if self.mmio_write_hook is not None:
            self.mmio_write_hook(a, 1, val & 0xFF)
        elif _is_mmio_addr(a):
            raise AssertionError(f"unexpected MMIO write at 0x{a:08x} (width=1, val=0x{val & 0xFF:02x})")
        self.mem[a] = val & 0xFF

    def write_u16(self, addr: int, val: int) -> None:
        a = addr & 0xFFFFFFFF
        if self.mmio_write_hook is not None:
            self.mmio_write_hook(a, 2, val & 0xFFFF)
        elif _is_mmio_addr(a) or _is_mmio_addr(a + 1):
            raise AssertionError(f"unexpected MMIO write at 0x{a:08x} (width=2, val=0x{val & 0xFFFF:04x})")
        self.mem[a] = val & 0xFF
        self.mem[(a + 1) & 0xFFFFFFFF] = (val >> 8) & 0xFF

    def write_u32(self, addr: int, val: int) -> None:
        a = addr & 0xFFFFFFFF
        if self.mmio_write_hook is not None:
            self.mmio_write_hook(a, 4, val & 0xFFFFFFFF)
        else:
            for k in range(4):
                if _is_mmio_addr((a + k) & 0xFFFFFFFF):
                    raise AssertionError(f"unexpected MMIO write at 0x{a:08x} (width=4, val=0x{val & 0xFFFFFFFF:08x})")
        for k in range(4):
            self.mem[(a + k) & 0xFFFFFFFF] = (val >> (8 * k)) & 0xFF

    def write_bytes(self, addr: int, data: bytes) -> None:
        for i, b in enumerate(data):
            self.mem[(addr + i) & 0xFFFFFFFF] = b

    def read_cstr(self, addr: int, limit: int = 1024) -> str:
        out = bytearray()
        for i in range(limit):
            b = self.mem.get((addr + i) & 0xFFFFFFFF, 0)
            if b == 0:
                break
            out.append(b)
        return out.decode("ascii", errors="replace")

    @staticmethod
    def unpack_d(lo: int, hi: int) -> float:
        return struct.unpack("<d", struct.pack("<II", lo & 0xFFFFFFFF, hi & 0xFFFFFFFF))[0]

    @staticmethod
    def pack_d(val: float) -> tuple[int, int]:
        return struct.unpack("<II", struct.pack("<d", float(val)))

    def _set_nz(self, val: int) -> None:
        v = val & 0xFFFFFFFF
        self.flags["N"] = bool(v & 0x80000000)
        self.flags["Z"] = v == 0

    def _set_add(self, a: int, b: int, cin: int = 0) -> int:
        a &= 0xFFFFFFFF
        b &= 0xFFFFFFFF
        raw = a + b + cin
        res = raw & 0xFFFFFFFF
        self._set_nz(res)
        self.flags["C"] = raw > 0xFFFFFFFF
        self.flags["V"] = bool((~(a ^ b) & (a ^ res)) & 0x80000000)
        return res

    def _set_sub(self, a: int, b: int) -> int:
        a &= 0xFFFFFFFF
        b &= 0xFFFFFFFF
        res = (a - b) & 0xFFFFFFFF
        self._set_nz(res)
        self.flags["C"] = a >= b
        self.flags["V"] = bool(((a ^ b) & (a ^ res)) & 0x80000000)
        return res

    def _set_sbc(self, a: int, b: int) -> int:
        b_inv = (~b) & 0xFFFFFFFF
        cin = 1 if self.flags["C"] else 0
        return self._set_add(a, b_inv, cin)

    def _cond_holds(self, cc: str) -> bool:
        n, z, c, v = self.flags["N"], self.flags["Z"], self.flags["C"], self.flags["V"]
        return {
            "eq": z, "ne": not z, "cs": c, "hs": c, "cc": not c, "lo": not c,
            "mi": n, "pl": not n, "vs": v, "vc": not v, "hi": c and not z,
            "ls": (not c) or z, "ge": n == v, "lt": n != v,
            "gt": (not z) and (n == v), "le": z or (n != v),
        }[cc]

    def _eval_ea(self, pc: int, rhs: str) -> int:
        m_pc = re.match(r"^\[pc,\s*#(-?(?:0x)?[0-9a-fA-F]+)\]$", rhs)
        if m_pc:
            return ((pc + 4) & ~3) + int(m_pc.group(1), 0)
        m_imm = re.match(r"^\[(r\d+|sp|ip)(?:,\s*#(-?(?:0x)?[0-9a-fA-F]+))?\]$", rhs)
        if m_imm:
            off = int(m_imm.group(2), 0) if m_imm.group(2) else 0
            return (self.rreg(m_imm.group(1)) + off) & 0xFFFFFFFF
        m_reg = re.match(r"^\[(r\d+|sp|ip),\s*(r\d+|ip)\]$", rhs)
        if m_reg:
            return (self.rreg(m_reg.group(1)) + self.rreg(m_reg.group(2))) & 0xFFFFFFFF
        raise AssertionError(f"unsupported Thumb-1 addressing mode at 0x{pc:x}: {rhs!r}")

    def _handle_aeabi_or_libc(self, tgt: str) -> bool:
        r = self.regs
        if tgt == "__aeabi_i2d":
            iv = r["r0"] - 0x100000000 if (r["r0"] & 0x80000000) else r["r0"]
            r["r0"], r["r1"] = self.pack_d(float(iv))
        elif tgt == "__aeabi_ui2d":
            r["r0"], r["r1"] = self.pack_d(float(r["r0"]))
        elif tgt == "__aeabi_dcmpeq":
            r["r0"] = 1 if self.unpack_d(r["r0"], r["r1"]) == self.unpack_d(r["r2"], r["r3"]) else 0
        elif tgt == "__aeabi_dcmplt":
            r["r0"] = 1 if self.unpack_d(r["r0"], r["r1"]) < self.unpack_d(r["r2"], r["r3"]) else 0
        elif tgt == "__aeabi_dcmple":
            r["r0"] = 1 if self.unpack_d(r["r0"], r["r1"]) <= self.unpack_d(r["r2"], r["r3"]) else 0
        elif tgt == "__aeabi_dcmpgt":
            r["r0"] = 1 if self.unpack_d(r["r0"], r["r1"]) > self.unpack_d(r["r2"], r["r3"]) else 0
        elif tgt == "__aeabi_dcmpge":
            r["r0"] = 1 if self.unpack_d(r["r0"], r["r1"]) >= self.unpack_d(r["r2"], r["r3"]) else 0
        elif tgt == "__aeabi_dcmpun":
            a, b = self.unpack_d(r["r0"], r["r1"]), self.unpack_d(r["r2"], r["r3"])
            r["r0"] = 1 if (math.isnan(a) or math.isnan(b)) else 0
        elif tgt == "__aeabi_dadd":
            r["r0"], r["r1"] = self.pack_d(self.unpack_d(r["r0"], r["r1"]) + self.unpack_d(r["r2"], r["r3"]))
        elif tgt == "__aeabi_dsub":
            r["r0"], r["r1"] = self.pack_d(self.unpack_d(r["r0"], r["r1"]) - self.unpack_d(r["r2"], r["r3"]))
        elif tgt == "__aeabi_dmul":
            r["r0"], r["r1"] = self.pack_d(self.unpack_d(r["r0"], r["r1"]) * self.unpack_d(r["r2"], r["r3"]))
        elif tgt == "__aeabi_ddiv":
            r["r0"], r["r1"] = self.pack_d(self.unpack_d(r["r0"], r["r1"]) / self.unpack_d(r["r2"], r["r3"]))
        elif tgt == "__aeabi_d2iz":
            dv = self.unpack_d(r["r0"], r["r1"])
            r["r0"] = (int(dv) & 0xFFFFFFFF) if math.isfinite(dv) else 0
        elif tgt == "__aeabi_d2uiz":
            dv = self.unpack_d(r["r0"], r["r1"])
            r["r0"] = (int(dv) & 0xFFFFFFFF) if (math.isfinite(dv) and dv >= 0.0) else 0
        elif tgt in ("__udivsi3", "__aeabi_uidiv", "__aeabi_uidivmod"):
            num, den = r["r0"] & 0xFFFFFFFF, r["r1"] & 0xFFFFFFFF
            assert den != 0, f"division by zero in {tgt}"
            q, rem = divmod(num, den)
            r["r0"] = q & 0xFFFFFFFF
            r["r1"] = rem & 0xFFFFFFFF
            return True
        elif tgt in ("__divsi3", "__aeabi_idiv", "__aeabi_idivmod"):
            num = r["r0"] - 0x100000000 if (r["r0"] & 0x80000000) else r["r0"]
            den = r["r1"] - 0x100000000 if (r["r1"] & 0x80000000) else r["r1"]
            assert den != 0, f"signed division by zero in {tgt}"
            q = int(num / den)
            rem = num - q * den
            r["r0"] = q & 0xFFFFFFFF
            r["r1"] = rem & 0xFFFFFFFF
            return True
        elif tgt == "strlen":
            p = r["r0"] & 0xFFFFFFFF
            n = 0
            while self.mem.get((p + n) & 0xFFFFFFFF, 0) != 0 and n < 4096:
                n += 1
            r["r0"] = n
        elif tgt == "memcpy":
            dst_a, src_a, n = r["r0"], r["r1"], r["r2"]
            for k in range(n):
                self.write_u8(dst_a + k, self.read_u8(src_a + k))
        elif tgt == "memset":
            dst_a, ch, n = r["r0"], r["r1"] & 0xFF, r["r2"]
            for k in range(n):
                self.write_u8(dst_a + k, ch)
        else:
            return False
        r["r2"] = r["r3"] = 0
        return True

    def call(
        self,
        entry_name: str,
        *,
        r0: int = 0,
        r1: int = 0,
        r2: int = 0,
        r3: int = 0,
        stack_words: tuple[int, ...] = (),
        sp_init: int = 0x20007E00,
        max_steps: int = 100000,
        on_return_hook=None,
    ) -> int:
        assert entry_name in self.fn_entry, f"missing compiled {entry_name} in Thumb-1 simulator"
        for i in range(13):
            self.regs[f"r{i}"] = 0
        self.regs["r0"] = r0 & 0xFFFFFFFF
        self.regs["r1"] = r1 & 0xFFFFFFFF
        self.regs["r2"] = r2 & 0xFFFFFFFF
        self.regs["r3"] = r3 & 0xFFFFFFFF
        self.regs["sp"] = sp_init & 0xFFFFFFFF
        self.regs["lr"] = 0xFFFFFFFE
        self.flags["N"] = self.flags["Z"] = self.flags["C"] = self.flags["V"] = False
        for idx, word in enumerate(stack_words):
            for k in range(4):
                self.mem[(sp_init + 4 * idx + k) & 0xFFFFFFFF] = (word >> (8 * k)) & 0xFF

        call_stack: list[int] = []
        pc = self.fn_entry[entry_name]
        for _ in range(max_steps):
            assert pc in self.addr_to_insn, f"{entry_name} Thumb-1 simulator jumped to unmapped address 0x{pc:x}"
            addr, mnem, ops, raw = self.addr_to_insn[pc]
            base_m = mnem.split(".", 1)[0]
            next_pc = self.addr_to_next.get(pc, -1)

            if base_m == "nop":
                pc = next_pc
                continue
            if base_m == "push":
                rlist = _parse_thumb_reglist(ops)
                self.regs["sp"] = (self.regs["sp"] - 4 * len(rlist)) & 0xFFFFFFFF
                for idx, r in enumerate(rlist):
                    self.write_u32(self.regs["sp"] + 4 * idx, self.rreg(r))
                pc = next_pc
                continue
            if base_m == "pop":
                rlist = _parse_thumb_reglist(ops)
                jumped = False
                for idx, r in enumerate(rlist):
                    val = self.read_u32(self.regs["sp"] + 4 * idx)
                    if r == "pc":
                        jumped = True
                    else:
                        self.wreg(r, val)
                self.regs["sp"] = (self.regs["sp"] + 4 * len(rlist)) & 0xFFFFFFFF
                if jumped:
                    if call_stack:
                        ret_pc = call_stack.pop()
                        if on_return_hook is not None:
                            on_return_hook(ret_pc)
                        pc = ret_pc
                        continue
                    return self.regs["r0"]
                pc = next_pc
                continue
            if base_m in ("stmia", "stm", "ldmia", "ldm"):
                m_blk = re.match(r"^([a-z0-9]+)(!?)\s*,\s*(\{.+\})$", ops)
                assert m_blk, f"unexpected {base_m} syntax at 0x{addr:x}: {raw}"
                base_r, bang, rlist_s = m_blk.group(1), m_blk.group(2), m_blk.group(3)
                rlist = _parse_thumb_reglist(rlist_s)
                ea = self.rreg(base_r)
                for r in rlist:
                    if base_m.startswith("stm"):
                        self.write_u32(ea, self.rreg(r))
                    else:
                        self.wreg(r, self.read_u32(ea))
                    ea = (ea + 4) & 0xFFFFFFFF
                if bang == "!":
                    self.wreg(base_r, ea)
                pc = next_pc
                continue
            if base_m == "bx":
                if ops.strip() == "lr" and call_stack:
                    ret_pc = call_stack.pop()
                    if on_return_hook is not None:
                        on_return_hook(ret_pc)
                    pc = ret_pc
                    continue
                return self.regs["r0"]
            if base_m == "blx":
                tgt_addr = self.rreg(ops.split(",")[0].strip()) & ~1
                if self.blx_hook is not None and self.blx_hook(tgt_addr, self):
                    pc = next_pc
                    continue
                if tgt_addr in self.addr_to_insn:
                    call_stack.append(next_pc)
                    pc = tgt_addr
                    continue
                sym = self.addr_to_sym.get(tgt_addr, f"0x{tgt_addr:x}")
                raise AssertionError(f"unhandled indirect blx to {sym} at 0x{addr:x} in {entry_name}")
            if base_m == "bl":
                m_intra = re.match(r"^([0-9a-fA-F]+)\s+<[^>]+\+0x[0-9a-fA-F]+>$", ops)
                if m_intra:
                    # ARMv6-M intra-function long branch (`bl <fn+off>`): jump without pushing a call frame.
                    pc = int(m_intra.group(1), 16)
                    continue
                m_tgt = re.match(r"^[0-9a-fA-F]+\s+<(.+)>$", ops)
                assert m_tgt, f"unexpected bl syntax in {entry_name} at 0x{addr:x}: {raw}"
                tgt = m_tgt.group(1)
                if tgt in ("__gnu_thumb1_case_uqi", "__gnu_thumb1_case_sqi", "__gnu_thumb1_case_uhi", "__gnu_thumb1_case_shi"):
                    # ARMv6-M 32-bit `bl` sets lr = addr + 4, which points directly to the jump table right after `bl`
                    # (unlike `next_pc`, which skips over the `.word`/`.byte` table entries).
                    tbl = (addr + 4) & ~1
                    idx_v = self.regs["r0"]
                    if tgt == "__gnu_thumb1_case_uqi":
                        off_b = self.read_u8(tbl + idx_v)
                    elif tgt == "__gnu_thumb1_case_sqi":
                        raw_b = self.read_u8(tbl + idx_v)
                        off_b = (raw_b - 0x100) if raw_b >= 0x80 else raw_b
                    elif tgt == "__gnu_thumb1_case_uhi":
                        off_b = self.read_u16(tbl + 2 * idx_v)
                    else:
                        raw_h = self.read_u16(tbl + 2 * idx_v)
                        off_b = (raw_h - 0x10000) if raw_h >= 0x8000 else raw_h
                    pc = (tbl + 2 * off_b) & 0xFFFFFFFF
                    continue
                if self.bl_hook is not None:
                    hook_res = self.bl_hook(tgt, next_pc, call_stack, self)
                    if hook_res == "handled":
                        pc = next_pc
                        continue
                    if isinstance(hook_res, int):
                        pc = hook_res
                        continue
                if tgt in self.fn_entry:
                    call_stack.append(next_pc)
                    pc = self.fn_entry[tgt]
                    continue
                if self._handle_aeabi_or_libc(tgt):
                    pc = next_pc
                    continue
                raise AssertionError(f"unexpected call {tgt!r} inside compiled {entry_name} at 0x{addr:x}")
            if base_m == "b" or (base_m.startswith("b") and len(base_m) == 3 and base_m[1:] in _ARM_COND_CODES):
                m_b = re.match(r"^([0-9a-fA-F]+)\b", ops)
                assert m_b, f"unexpected branch syntax at 0x{addr:x}: {raw}"
                target_pc = int(m_b.group(1), 16)
                pc = target_pc if (base_m == "b" or self._cond_holds(base_m[1:])) else next_pc
                continue
            if base_m in ("cbz", "cbnz"):
                parts = [p.strip() for p in ops.split(",")]
                val = self.rreg(parts[0])
                target_pc = int(parts[1].split()[0], 16)
                pc = target_pc if ((val == 0) if base_m == "cbz" else (val != 0)) else next_pc
                continue

            parts = [p.strip() for p in ops.split(",")]
            if base_m in ("movs", "mov"):
                rd, src = parts
                imm = _parse_imm(src)
                val = (imm & 0xFFFFFFFF) if imm is not None else self.rreg(src)
                self.wreg(rd, val)
                if base_m == "movs":
                    self._set_nz(val)
            elif base_m in ("adds", "add"):
                rd, ra, op2 = (parts[0], parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[1], parts[2])
                imm = _parse_imm(op2)
                rhs = imm if imm is not None else self.rreg(op2)
                self.wreg(rd, self._set_add(self.rreg(ra), rhs) if base_m == "adds" else (self.rreg(ra) + rhs))
            elif base_m in ("subs", "sub"):
                rd, ra, op2 = (parts[0], parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[1], parts[2])
                imm = _parse_imm(op2)
                rhs = imm if imm is not None else self.rreg(op2)
                self.wreg(rd, self._set_sub(self.rreg(ra), rhs) if base_m == "subs" else (self.rreg(ra) - rhs))
            elif base_m in ("adcs", "adc"):
                rd, ra, op2 = (parts[0], parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[1], parts[2])
                cin = 1 if self.flags["C"] else 0
                rhs = self.rreg(op2)
                self.wreg(rd, self._set_add(self.rreg(ra), rhs, cin) if base_m == "adcs" else (self.rreg(ra) + rhs + cin))
            elif base_m in ("sbcs", "sbc"):
                rd, ra, op2 = (parts[0], parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[1], parts[2])
                rhs = self.rreg(op2)
                if base_m == "sbcs":
                    self.wreg(rd, self._set_sbc(self.rreg(ra), rhs))
                else:
                    self.wreg(rd, self.rreg(ra) - rhs - (0 if self.flags["C"] else 1))
            elif base_m == "cmp":
                ra, op2 = parts
                imm = _parse_imm(op2)
                self._set_sub(self.rreg(ra), imm if imm is not None else self.rreg(op2))
            elif base_m == "cmn":
                ra, op2 = parts
                imm = _parse_imm(op2)
                self._set_add(self.rreg(ra), imm if imm is not None else self.rreg(op2))
            elif base_m == "tst":
                self._set_nz(self.rreg(parts[0]) & self.rreg(parts[1]))
            elif base_m in ("lsls", "lsl", "lsrs", "lsr", "asrs", "asr", "rors", "ror"):
                rd, rs, sh_s = (parts[0], parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[1], parts[2])
                imm = _parse_imm(sh_s)
                sh = imm if imm is not None else (self.rreg(sh_s) & 0xFF)
                v_in = self.rreg(rs)
                if base_m.startswith("lsl"):
                    val = (v_in << sh) & 0xFFFFFFFF if sh < 32 else 0
                    if base_m == "lsls":
                        if sh > 0:
                            self.flags["C"] = bool((v_in >> (32 - sh)) & 1) if sh <= 32 else False
                        self._set_nz(val)
                elif base_m.startswith("lsr"):
                    val = (v_in >> sh) & 0xFFFFFFFF if sh < 32 else 0
                    if base_m == "lsrs":
                        if sh > 0:
                            self.flags["C"] = bool((v_in >> (sh - 1)) & 1) if sh <= 32 else False
                        self._set_nz(val)
                elif base_m.startswith("asr"):
                    sval = v_in - 0x100000000 if (v_in & 0x80000000) else v_in
                    val = (sval >> min(sh, 31)) & 0xFFFFFFFF
                    if base_m == "asrs":
                        if sh > 0:
                            self.flags["C"] = bool((v_in >> min(sh - 1, 31)) & 1)
                        self._set_nz(val)
                else:
                    rot = sh & 31
                    val = ((v_in >> rot) | ((v_in << (32 - rot)) & 0xFFFFFFFF)) if rot else v_in
                    if base_m == "rors":
                        if sh > 0:
                            self.flags["C"] = bool(val & 0x80000000)
                        self._set_nz(val)
                self.wreg(rd, val)
            elif base_m in ("ands", "and", "orrs", "orr", "eors", "eor", "bics", "bic", "muls", "mul"):
                rd, rs = parts[0], parts[1]
                a, b = self.rreg(rd), self.rreg(rs)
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
                self.wreg(rd, val)
                if base_m.endswith("s"):
                    self._set_nz(val)
            elif base_m in ("negs", "neg", "rsbs", "rsb"):
                rd, rs = parts[0], parts[1]
                imm = _parse_imm(parts[2]) if len(parts) == 3 else 0
                assert imm is not None
                self.wreg(rd, self._set_sub(imm, self.rreg(rs)))
            elif base_m in ("mvns", "mvn"):
                val = (~self.rreg(parts[1])) & 0xFFFFFFFF
                self.wreg(parts[0], val)
                if base_m == "mvns":
                    self._set_nz(val)
            elif base_m in ("uxtb", "uxth", "sxtb", "sxth", "rev", "rev16", "revsh"):
                v = self.rreg(parts[1])
                if base_m == "uxtb":
                    val = v & 0xFF
                elif base_m == "uxth":
                    val = v & 0xFFFF
                elif base_m == "sxtb":
                    b = v & 0xFF
                    val = (b - 0x100) if b >= 0x80 else b
                elif base_m == "sxth":
                    h = v & 0xFFFF
                    val = (h - 0x10000) if h >= 0x8000 else h
                elif base_m == "rev":
                    val = ((v & 0xFF) << 24) | (((v >> 8) & 0xFF) << 16) | (((v >> 16) & 0xFF) << 8) | ((v >> 24) & 0xFF)
                elif base_m == "rev16":
                    val = (((v & 0xFF) << 8) | ((v >> 8) & 0xFF)) | ((((v >> 16) & 0xFF) << 24) | (((v >> 24) & 0xFF) << 16))
                else:
                    h = ((v & 0xFF) << 8) | ((v >> 8) & 0xFF)
                    val = (h - 0x10000) if h >= 0x8000 else h
                self.wreg(parts[0], val)
            elif base_m in ("ldr", "ldrb", "ldrh", "ldrsb", "ldrsh"):
                rd = parts[0]
                ea = self._eval_ea(pc, ",".join(parts[1:]).strip())
                if base_m == "ldr":
                    self.wreg(rd, self.read_u32(ea))
                elif base_m == "ldrb":
                    self.wreg(rd, self.read_u8(ea))
                elif base_m == "ldrh":
                    self.wreg(rd, self.read_u16(ea))
                elif base_m == "ldrsb":
                    v = self.read_u8(ea)
                    self.wreg(rd, (v - 0x100) if v >= 0x80 else v)
                else:
                    v = self.read_u16(ea)
                    self.wreg(rd, (v - 0x10000) if v >= 0x8000 else v)
            elif base_m in ("str", "strb", "strh"):
                rs = parts[0]
                ea = self._eval_ea(pc, ",".join(parts[1:]).strip())
                if base_m == "str":
                    self.write_u32(ea, self.rreg(rs))
                elif base_m == "strb":
                    self.write_u8(ea, self.rreg(rs))
                else:
                    self.write_u16(ea, self.rreg(rs))
            else:
                raise AssertionError(f"unsupported instruction in {entry_name} at 0x{addr:x}: {raw}")
            pc = next_pc
        raise AssertionError(f"{entry_name} did not return within Thumb-1 simulator step budget")


def _simulate_setup_mode_jumper(
    fn_lines: dict[str, list[str]],
    data_mem: dict[int, int],
    pin_seq: list[int],
    *,
    init_fns: tuple[str, ...] = (),
    extra_fns: set[str] | frozenset[str] = frozenset(),
    initial_millis: int = 100,
) -> dict[str, object]:
    """Concretely execute compiled Thumb-1 `_GLOBAL__sub_I_*` static initializers, `setup()`,
    `execution_jumper()`, `Controller::Controller(Bus&, bool)`, and `watchdog_begin()` from `firmware.ino.elf`
    with strict SAMD21 GCLK/WDT MMIO hardware-precondition modeling and parameterized `millis()`."""
    ctor_sym = "glove1::Controller::Controller(glove1::Bus&, bool)"
    assert "setup" in fn_lines, "missing compiled setup() in ELF"
    assert ctor_sym in fn_lines, f"missing compiled {ctor_sym} in ELF"

    load_names: list[str] = ["setup", "execution_jumper()", "watchdog_begin()", ctor_sym, *init_fns]
    for extra in sorted(extra_fns):
        if extra not in load_names and extra not in ("loop", "watchdog_feed()"):
            load_names.append(extra)

    ctor_ret_pc: int | None = None
    ctor_this: int | None = None
    ctor_exec_arg: int | None = None
    ctor_stored_exec: int | None = None
    ctor_cap_ma: int | None = None

    gclk_syncbusy = False
    wdt_syncbusy = False
    gclk_writes: list[tuple[int, int]] = []
    wdt_config = 0x0B
    wdt_config_writes: list[int] = []
    wdt_config_blocked = 0
    wdt_ctrl = 0x00
    wdt_ctrl_writes: list[int] = []
    wdt_alwayson_writes = 0
    cur_millis = initial_millis & 0xFFFFFFFF
    events: list[tuple[object, ...]] = []
    pin_iter = iter(pin_seq)

    def _mmio_read(a: int) -> int | None:
        nonlocal gclk_syncbusy, wdt_syncbusy
        if a == 0x40000C01:
            if gclk_syncbusy:
                gclk_syncbusy = False
                return 0x80
            return 0x00
        if a == 0x40001000:
            return wdt_ctrl
        if a == 0x40001001:
            return wdt_config
        if a == 0x40001007:
            if wdt_syncbusy:
                wdt_syncbusy = False
                return 0x80
            return 0x00
        return None

    def _mmio_write(a: int, width: int, val: int) -> None:
        nonlocal gclk_syncbusy, wdt_syncbusy, wdt_config, wdt_config_blocked, wdt_ctrl, wdt_alwayson_writes
        if 0x40000C00 <= a <= 0x40000FFF:
            if (a == 0x40000C02 and width <= 2) or (a in (0x40000C04, 0x40000C08) and width <= 4):
                mask = (1 << (8 * width)) - 1
                gclk_writes.append((a, val & mask))
                events.append(("GCLK", a, val & mask))
                gclk_syncbusy = True
                return
            raise AssertionError(f"forbidden GCLK MMIO write at 0x{a:08x} (width={width}, val=0x{val:x})")
        if 0x40001000 <= a <= 0x400013FF:
            for k in range(width):
                ba = a + k
                bv = (val >> (8 * k)) & 0xFF
                if ba == 0x40001000:
                    wdt_ctrl_writes.append(bv)
                    if bv & 0x80:
                        wdt_alwayson_writes += 1
                    wdt_ctrl = bv | (wdt_ctrl & 0x80)
                    events.append(("WDT_CTRL", bv))
                    wdt_syncbusy = True
                elif ba == 0x40001001:
                    if wdt_ctrl & (0x02 | 0x80):
                        wdt_config_blocked += 1
                    else:
                        wdt_config = bv
                        wdt_config_writes.append(bv)
                    events.append(("WDT_CONFIG", bv))
                    wdt_syncbusy = True
                elif ba == 0x40001008:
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
                raise AssertionError(f"unexpected MMIO write at 0x{ba:08x} (base=0x{a:08x}, width={width}, val=0x{val:x})")

    def _bl_hook(tgt: str, next_pc: int, call_stack: list[int], m: _Thumb1Machine):
        nonlocal ctor_ret_pc, ctor_this, ctor_exec_arg, cur_millis
        if tgt == ctor_sym:
            ctor_this = m.regs["r0"]
            ctor_exec_arg = m.regs["r2"] & 0xFF
            ctor_ret_pc = next_pc
            call_stack.append(next_pc)
            return m.fn_entry[ctor_sym]
        if tgt in m.fn_entry and tgt != "setup" and tgt not in init_fns:
            call_stack.append(next_pc)
            return m.fn_entry[tgt]
        if tgt == "pinMode":
            events.append(("pinMode", m.regs["r0"], m.regs["r1"]))
            m.regs["r0"] = 0
        elif tgt == "digitalWrite":
            events.append(("digitalWrite", m.regs["r0"], m.regs["r1"]))
            m.regs["r0"] = 0
        elif tgt == "digitalRead":
            events.append(("digitalRead", m.regs["r0"]))
            m.regs["r0"] = next(pin_iter, 1)
        elif tgt == "delay":
            events.append(("delay", m.regs["r0"]))
            cur_millis = (cur_millis + m.regs["r0"]) & 0xFFFFFFFF
            m.regs["r0"] = 0
        elif tgt == "Uart::begin(unsigned long)":
            events.append(("Uart::begin", m.regs["r1"]))
            m.regs["r0"] = 0
        elif tgt == "Serial_::begin(unsigned long)":
            events.append(("Serial_::begin", m.regs["r1"]))
            m.regs["r0"] = 0
        elif tgt == "millis":
            events.append(("millis",))
            m.regs["r0"] = cur_millis
        else:
            events.append(("call", tgt))
            if tgt == "glove1::Controller::begin(unsigned long)":
                cur_millis = (cur_millis + 5) & 0xFFFFFFFF
            m.regs["r0"] = 0
        m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
        return "handled"

    mach = _Thumb1Machine(
        fn_lines,
        load_names,
        data_mem,
        mmio_read_hook=_mmio_read,
        mmio_write_hook=_mmio_write,
        bl_hook=_bl_hook,
    )

    def _on_ret(ret_pc: int) -> None:
        nonlocal ctor_stored_exec, ctor_cap_ma
        if ctor_ret_pc is not None and ret_pc == ctor_ret_pc and ctor_stored_exec is None:
            assert ctor_this is not None and ctor_exec_arg is not None
            ctor_stored_exec = mach.read_u8(ctor_this + 4)
            ctor_cap_ma = mach.read_u32(ctor_this + 8)

    for init_fn in init_fns:
        mach.call(init_fn, sp_init=0x20007F00, max_steps=5000, on_return_hook=_on_ret)
    mach.call("setup", sp_init=0x20007F00, max_steps=5000, on_return_hook=_on_ret)

    assert ctor_exec_arg is not None and ctor_stored_exec is not None and ctor_cap_ma is not None, (
        "setup() did not execute Controller::Controller(glove1::Bus&, bool)"
    )
    return {
        "execution_mode": ctor_exec_arg,
        "stored_execution": ctor_stored_exec,
        "cap_ma": ctor_cap_ma,
        "ctor_this": ctor_this,
        "mem": mach.mem,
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
    `firmware.ino.elf` on a constructed `Controller` object (`this_ptr`)."""
    limit_sym = "glove1::Controller::limit(int, double, double) const"
    load_names = [limit_sym, *(n for n in sorted(extra_fns) if n != limit_sym)]
    mach = _Thumb1Machine(fn_lines, load_names, base_mem)
    want_lo, want_hi = mach.pack_d(want)
    deg_lo, deg_hi = mach.pack_d(deg)
    mach.call(limit_sym, r0=this_ptr, r1=j, r2=want_lo, r3=want_hi, stack_words=(deg_lo, deg_hi), max_steps=4000)
    return mach.unpack_d(mach.regs["r0"], mach.regs["r1"])


class _ArmFakeBus:
    """Virtual DxlBus implementation intercepted via ELF vtable `blx` calls for concrete ARM Controller execution."""

    def __init__(self) -> None:
        self.regs: dict[int, dict[int, int]] = {}
        self.reset_servos(factory_defaults=True)
        self.positions: list[int] = [2048] * len(P.JOINTS)
        self.measured_ma: list[int] = [0] * len(P.JOINTS)
        self.write_log: list[tuple[int, int, int, int]] = []
        self.currents_log: list[list[int]] = []
        self.watchdog_pets: int = 0
        self.hw_alert_flag: bool = False
        self.stuck_current_limit: dict[int, int] = {}
        self.fail_read_state_count: int = 0
        self.fail_write_currents_count: int = 0
        self.read_state_calls: int = 0
        self.sync_measured_from_goal: bool = False

    def reset_servos(self, *, factory_defaults: bool = False) -> None:
        self.regs = {}
        for j in P.JOINTS:
            self.regs[j.dxl_id] = {
                9: 250 if factory_defaults else 5,
                10: 1 if factory_defaults else 0,
                11: 3 if factory_defaults else 0,
                38: 1750 if factory_defaults else P.WORN_CURRENT_CAP_MA,
                64: 0,
                70: 0,
                98: 0,
                102: 100 if factory_defaults else 0,
            }

    def handle_blx(self, tgt_addr: int, m: _Thumb1Machine) -> bool:
        sym = m.addr_to_sym.get(tgt_addr, "")
        if sym.startswith("DxlBus::write("):
            sid = m.regs["r1"] & 0xFF
            addr = m.regs["r2"] & 0xFFFF
            val = m.regs["r3"] & 0xFFFFFFFF
            size = m.read_u8(m.regs["sp"])
            self.write_log.append((sid, addr, val, size))
            if sid in self.regs:
                if addr == 38 and sid in self.stuck_current_limit:
                    self.regs[sid][addr] = self.stuck_current_limit[sid]
                else:
                    self.regs[sid][addr] = val
                m.regs["r0"] = 1
            else:
                m.regs["r0"] = 0
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        if sym.startswith("DxlBus::read("):
            sid = m.regs["r1"] & 0xFF
            addr = m.regs["r2"] & 0xFFFF
            val_ptr = m.read_u32(m.regs["sp"])
            if sid in self.regs:
                if addr == 132:
                    j_idx = next((idx for idx, j in enumerate(P.JOINTS) if j.dxl_id == sid), -1)
                    val = self.positions[j_idx] & 0xFFFFFFFF if j_idx >= 0 else 2048
                else:
                    val = self.regs[sid].get(addr, 0)
                m.write_u32(val_ptr, val)
                m.regs["r0"] = 1
            else:
                m.regs["r0"] = 0
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        if sym.startswith("DxlBus::read_state("):
            self.read_state_calls += 1
            if self.fail_read_state_count > 0:
                self.fail_read_state_count -= 1
                m.regs["r0"] = 0
                m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
                return True
            pos_ptr = m.regs["r1"]
            cur_ptr = m.regs["r2"]
            for idx, pos in enumerate(self.positions):
                m.write_u32(pos_ptr + 4 * idx, pos & 0xFFFFFFFF)
            for idx, cma in enumerate(self.measured_ma):
                m.write_u16(cur_ptr + 2 * idx, cma & 0xFFFF)
            m.regs["r0"] = 1
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        if sym.startswith("DxlBus::write_currents("):
            cur_ptr = m.regs["r1"]
            frame: list[int] = []
            for idx in range(len(P.JOINTS)):
                raw = m.read_u16(cur_ptr + 2 * idx)
                frame.append((raw - 0x10000) if raw >= 0x8000 else raw)
            if self.fail_write_currents_count > 0:
                self.fail_write_currents_count -= 1
                m.regs["r0"] = 0
                m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
                return True
            self.currents_log.append(frame)
            if self.sync_measured_from_goal:
                for idx, j in enumerate(P.JOINTS):
                    cap = self.regs[j.dxl_id][38]
                    g = max(-cap, min(cap, frame[idx]))
                    self.regs[j.dxl_id][102] = g
                    self.measured_ma[idx] = g if self.regs[j.dxl_id][64] == 1 else 0
            m.regs["r0"] = 1
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        if sym.startswith("DxlBus::hw_alert("):
            m.regs["r0"] = 1 if self.hw_alert_flag else 0
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        if sym.startswith("DxlBus::read_us("):
            m.regs["r0"] = 0
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        if sym.startswith("DxlBus::now_ms("):
            m.regs["r0"] = m.regs["r1"]
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        if sym.startswith("DxlBus::pet_watchdog("):
            self.watchdog_pets += 1
            m.regs["r0"] = m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        return False


def _simulate_controller_arm_suite(
    fn_lines: dict[str, list[str]],
    addr_to_sym: dict[int, str],
    post_mem: dict[int, int],
    this_ptr: int,
    want_cap: int,
    tag: str,
    *,
    ctrl_obj_fn_names: set[str] | frozenset[str],
) -> None:
    """Concretely execute compiled ARM Thumb-1 `Controller` across ALL safety-critical paths AND a
    differential replay against `app.sim.SimController` on BOTH `worn` (155 mA) and `exec` (318 mA)
    objects (closes OPUS-R51-1, OPUS-R52-1, NEON-R52-2, CARBON-R52-1):
      - `limit()` across ALL 13 joints at 0, interior flexed angles, exact lo/hi, and lo/hi overshoot sweeps;
      - `configure()` / `begin()` across every HW-error bit (0x01..0x80), stuck 1750 mA limit, and Z+E re-verify;
      - `tick()` at interior flexed poses, S3 lo/hi overshoot clamping, S2 100/101 ms AND 10 ms cadence release,
        P-mode sign & magnitude parity, `hw_alert` (success & failed read), and 3-strike `BUS_ERROR_LIMIT`
        on both `read_state()` and `write_currents()`;
      - `handle("X")` e-stop release and `feed()` byte-by-byte parsing (signed negative inputs, NUL, overlong);
      - Differential ARM-vs-`SimController` replay verifying identical reply strings & current frames per tick."""
    from app.sim import SimBus, SimController

    limit_sym = "glove1::Controller::limit(int, double, double) const"
    begin_sym = "glove1::Controller::begin(unsigned long)"
    handle_sym = "glove1::Controller::handle(char const*, unsigned long, char*, unsigned long)"
    feed_sym = "glove1::Controller::feed(char, unsigned long, char*, unsigned long)"
    tick_sym = "glove1::Controller::tick(unsigned long)"
    cfg_sym = "glove1::Controller::configure(unsigned char)"
    for req in (limit_sym, begin_sym, handle_sym, feed_sym, tick_sym):
        assert req in fn_lines, f"missing compiled {req} in ELF"

    load_names = sorted(set(ctrl_obj_fn_names) | {limit_sym, begin_sym, handle_sym, feed_sym, tick_sym})
    bus = _ArmFakeBus()
    mach = _Thumb1Machine(
        fn_lines,
        load_names,
        post_mem,
        blx_hook=bus.handle_blx,
        addr_to_sym=addr_to_sym,
    )

    # 1. Compiled Controller::limit() across ALL 13 joints at 0, interior flexed poses, lo/hi, and overshoot sweeps.
    cap_f = float(want_cap)
    for j_idx, joint in enumerate(P.JOINTS):
        wants = (-1000.0, -(cap_f + 1.0), -cap_f, -50.0, 0.0, 50.0, cap_f, cap_f + 1.0, 1000.0) if j_idx == 0 else (
            -1000.0, -(cap_f + 1.0), -cap_f, 0.0, cap_f, cap_f + 1.0, 1000.0
        )
        for want_val in wants:
            want_lo, want_hi = mach.pack_d(want_val)
            deg_lo, deg_hi = mach.pack_d(0.0)
            mach.call(limit_sym, r0=this_ptr, r1=j_idx, r2=want_lo, r3=want_hi, stack_words=(deg_lo, deg_hi), max_steps=4000)
            got = mach.unpack_d(mach.regs["r0"], mach.regs["r1"])
            exp = max(-cap_f, min(cap_f, want_val))
            assert got == exp, f"compiled Controller::limit({j_idx}, {want_val}, 0.0) returned {got} (want {exp}) for {tag}"
        # Interior flexed poses (closes CARBON-R52-1 non-zero interior angle 1750 mA bypass):
        mid_deg = 0.5 * (joint.lo + joint.hi)
        interior_degs = [d for d in (-15.0, -1.05, 1.05, 15.0, mid_deg) if joint.lo < d < joint.hi]
        for ideg in interior_degs:
            for want_val, exp in ((1750.0, cap_f), (-1750.0, -cap_f)):
                wlo, whi = mach.pack_d(want_val)
                dlo, dhi = mach.pack_d(ideg)
                mach.call(limit_sym, r0=this_ptr, r1=j_idx, r2=wlo, r3=whi, stack_words=(dlo, dhi), max_steps=4000)
                got = mach.unpack_d(mach.regs["r0"], mach.regs["r1"])
                assert got == exp, f"compiled Controller::limit({j_idx}, {want_val}, {ideg}) returned {got} (want {exp}) for {tag}"
        # Exact lo/hi + overshoot sweeps (closes OPUS-R52-1 S3 hi+5/lo-5 overshoot bypass):
        for delta in (0.0, 1.0, 2.0, 3.0, 5.0, 10.0):
            for want_val, deg_val, exp in (
                (100.0, joint.hi + delta, 0.0),
                (-100.0, joint.hi + delta, -100.0),
                (-100.0, joint.lo - delta, 0.0),
                (100.0, joint.lo - delta, 100.0),
            ):
                wlo, whi = mach.pack_d(want_val)
                dlo, dhi = mach.pack_d(deg_val)
                mach.call(limit_sym, r0=this_ptr, r1=j_idx, r2=wlo, r3=whi, stack_words=(dlo, dhi), max_steps=4000)
                got = mach.unpack_d(mach.regs["r0"], mach.regs["r1"])
                assert got == exp, f"compiled Controller::limit({j_idx}, {want_val}, {deg_val}) returned {got} (want {exp}) for {tag}"
    for bad_j, bad_w, bad_d in ((-1, 100.0, 0.0), (len(P.JOINTS), 100.0, 0.0), (0, float("nan"), 0.0), (0, 100.0, float("nan"))):
        wlo, whi = mach.pack_d(bad_w)
        dlo, dhi = mach.pack_d(bad_d)
        mach.call(limit_sym, r0=this_ptr, r1=bad_j, r2=wlo, r3=whi, stack_words=(dlo, dhi), max_steps=4000)
        assert mach.unpack_d(mach.regs["r0"], mach.regs["r1"]) == 0.0, f"limit({bad_j}, {bad_w}, {bad_d}) failed closed check ({tag})"

    # 2. Compiled Controller::configure() / Controller::begin(): verify ADDR_CURRENT_LIMIT == want_cap (never 1750 mA),
    #    CURRENT_LIMIT before OPERATING_MODE, watchdog pets, refusal on stuck 1750 mA, and refusal on EVERY HW-error bit.
    ok_begin = mach.call(begin_sym, r0=this_ptr, r1=1000, max_steps=80000)
    assert ok_begin == 1, f"compiled Controller::begin(1000) returned {ok_begin} for {tag}"
    assert bus.watchdog_pets >= len(P.JOINTS), f"compiled begin() missed pet_watchdog() ({bus.watchdog_pets}) for {tag}"
    assert bus.currents_log and bus.currents_log[0] == [0] * len(P.JOINTS), f"begin() must zero currents first ({tag})"
    for j in P.JOINTS:
        assert bus.regs[j.dxl_id][38] == want_cap, (
            f"compiled configure() programmed ADDR_CURRENT_LIMIT={bus.regs[j.dxl_id][38]} (want {want_cap}) on ID {j.dxl_id} ({tag})"
        )
        assert bus.regs[j.dxl_id][9] == 5 and bus.regs[j.dxl_id][10] == 0 and bus.regs[j.dxl_id][11] == 0
        assert bus.regs[j.dxl_id][102] == 0 and bus.regs[j.dxl_id][64] == 0
        id_writes = [addr for sid, addr, _val, _sz in bus.write_log if sid == j.dxl_id]
        assert 38 in id_writes and 11 in id_writes and id_writes.index(38) < id_writes.index(11), (
            f"compiled configure() must write CURRENT_LIMIT before OPERATING_MODE on ID {j.dxl_id} ({tag}): {id_writes}"
        )

    probe_id = P.JOINTS[0].dxl_id
    if cfg_sym in mach.fn_entry:
        bus.regs[probe_id][38] = 1750
        bus.stuck_current_limit[probe_id] = 1750
        assert mach.call(cfg_sym, r0=this_ptr, r1=probe_id, max_steps=20000) == 0, (
            f"compiled configure() accepted stuck 1750 mA CURRENT_LIMIT ({tag})"
        )
        bus.stuck_current_limit.clear()
        # Raise direction (155 -> 318 in exec) / lower direction (318 -> 155 in worn):
        bus.regs[probe_id][38] = P.WORN_CURRENT_CAP_MA if want_cap == P.EXEC_CURRENT_CAP_MA else P.EXEC_CURRENT_CAP_MA
        assert mach.call(cfg_sym, r0=this_ptr, r1=probe_id, max_steps=20000) == 1
        assert bus.regs[probe_id][38] == want_cap, f"compiled configure() failed to reprogram CURRENT_LIMIT to {want_cap} ({tag})"
        # Every single XL330 Hardware Error Status bit (0x01..0x80) MUST be refused (closes OPUS-R52-1 hw &= 0x20):
        for hw_bit in (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80):
            bus.regs[probe_id][70] = hw_bit
            assert mach.call(cfg_sym, r0=this_ptr, r1=probe_id, max_steps=20000) == 0, (
                f"compiled configure() accepted servo with HW error bit 0x{hw_bit:02x} ({tag})"
            )
        bus.regs[probe_id][70] = 0

    line_addr = 0x20007000
    reply_addr = 0x20007200

    def _arm_handle(cmd_str: str, now_ms: int) -> tuple[int, str]:
        mach.write_bytes(line_addr, cmd_str.encode("ascii") + b"\x00")
        mach.write_bytes(reply_addr, b"\x00" * 16)
        rc = mach.call(handle_sym, r0=this_ptr, r1=line_addr, r2=now_ms, r3=reply_addr, stack_words=(512,), max_steps=120000)
        return rc, mach.read_cstr(reply_addr)

    def _arm_feed_line(raw_bytes: bytes, now_ms: int) -> str:
        mach.write_bytes(reply_addr, b"\x00" * 16)
        finished = 0
        for idx, b in enumerate(raw_bytes):
            rc = mach.call(feed_sym, r0=this_ptr, r1=b, r2=now_ms, r3=reply_addr, stack_words=(512,), max_steps=120000)
            if idx + 1 < len(raw_bytes):
                assert rc == 0, f"compiled feed() terminated early at byte {idx} of {raw_bytes!r} ({tag})"
            else:
                finished = rc
        assert finished == 1, f"compiled feed() did not finish on newline for {raw_bytes!r} ({tag})"
        return mach.read_cstr(reply_addr)

    # 3. Z (homed_=true) BEFORE E, then re-verify ADDR_CURRENT_LIMIT == want_cap after handle("E") (closes CARBON-R52-1).
    rc_z, rep_z = _arm_handle("Z", 1005)
    assert rc_z == 1 and rep_z.startswith("OK 2048"), f"compiled handle(Z) failed ({tag}): rc={rc_z} reply={rep_z!r}"
    # Dirty servo EEPROM to 1750 before E to ensure Z+E actively enforces want_cap on every servo:
    for j in P.JOINTS:
        bus.regs[j.dxl_id][38] = 1750
    rc_e, rep_e = _arm_handle("E", 1010)
    assert rc_e == 1 and rep_e.startswith("S 1010 1 1 "), f"compiled handle(E) failed ({tag}): rc={rc_e} reply={rep_e!r}"
    for j in P.JOINTS:
        assert bus.regs[j.dxl_id][38] == want_cap, (
            f"compiled Z+E programmed ADDR_CURRENT_LIMIT={bus.regs[j.dxl_id][38]} (want {want_cap}) on ID {j.dxl_id} ({tag})"
        )
        assert bus.regs[j.dxl_id][64] == 1 and bus.regs[j.dxl_id][98] == P.SERVO_BUS_WATCHDOG_MS // 20

    # 4. S1 cap at BOTH 0 deg AND non-zero interior flexed poses (+1.05 deg, +15.0 deg, -15.0 deg) in tick() (CARBON-R52-1).
    counts_per_deg = 4096.0 / 360.0
    cmd_vals = [1000 if (idx % 2 == 0) else -1000 for idx in range(len(P.JOINTS))]
    exp_capped = [j.sign * (want_cap if (idx % 2 == 0) else -want_cap) for idx, j in enumerate(P.JOINTS)]
    t_cur = 1020
    for pose_deg in (0.0, 1.05, 15.0, -15.0):
        bus.positions = [
            2048 + j.sign * int(round(max(j.lo + 0.5, min(j.hi - 0.5, pose_deg)) * counts_per_deg))
            for j in P.JOINTS
        ]
        rc_t, _ = _arm_handle("T " + " ".join(str(v) for v in cmd_vals), t_cur)
        assert rc_t == 1
        bus.currents_log.clear()
        mach.call(tick_sym, r0=this_ptr, r1=t_cur + 10, max_steps=60000)
        assert len(bus.currents_log) == 1, f"compiled tick() did not call write_currents once at pose {pose_deg} ({tag})"
        assert bus.currents_log[-1] == exp_capped, (
            f"compiled Controller::tick() emitted currents {bus.currents_log[-1]} (want {exp_capped}) at pose {pose_deg} ({tag})"
        )
        t_cur += 20

    # 5. S3 outward range clamping at BOTH hi+{0.5, 2.0, 5.0} AND lo-{0.5, 2.0, 5.0} across ALL 13 joints (OPUS-R52-1, CARBON-R52-1).
    for delta in (0.5, 2.0, 5.0):
        # Past hi: +100 outward -> 0, -100 inward -> allowed
        bus.positions = [2048 + j.sign * int(round((j.hi + delta) * counts_per_deg)) for j in P.JOINTS]
        assert _arm_handle("T " + " ".join(["100"] * len(P.JOINTS)), t_cur)[0] == 1
        bus.currents_log.clear()
        mach.call(tick_sym, r0=this_ptr, r1=t_cur + 10, max_steps=60000)
        assert bus.currents_log[-1] == [0] * len(P.JOINTS), (
            f"compiled Controller::tick() pushed outward past hi+{delta}: {bus.currents_log[-1]} ({tag})"
        )
        t_cur += 20
        assert _arm_handle("T " + " ".join(["-100"] * len(P.JOINTS)), t_cur)[0] == 1
        bus.currents_log.clear()
        mach.call(tick_sym, r0=this_ptr, r1=t_cur + 10, max_steps=60000)
        assert bus.currents_log[-1] == [j.sign * (-100) for j in P.JOINTS], (
            f"compiled Controller::tick() blocked inward current at hi+{delta}: {bus.currents_log[-1]} ({tag})"
        )
        t_cur += 20

        # Past lo: -100 outward -> 0, +100 inward -> allowed
        bus.positions = [2048 + j.sign * int(round((j.lo - delta) * counts_per_deg)) for j in P.JOINTS]
        assert _arm_handle("T " + " ".join(["-100"] * len(P.JOINTS)), t_cur)[0] == 1
        bus.currents_log.clear()
        mach.call(tick_sym, r0=this_ptr, r1=t_cur + 10, max_steps=60000)
        assert bus.currents_log[-1] == [0] * len(P.JOINTS), (
            f"compiled Controller::tick() pushed outward past lo-{delta}: {bus.currents_log[-1]} ({tag})"
        )
        t_cur += 20
        assert _arm_handle("T " + " ".join(["100"] * len(P.JOINTS)), t_cur)[0] == 1
        bus.currents_log.clear()
        mach.call(tick_sym, r0=this_ptr, r1=t_cur + 10, max_steps=60000)
        assert bus.currents_log[-1] == [j.sign * 100 for j in P.JOINTS], (
            f"compiled Controller::tick() blocked inward current at lo-{delta}: {bus.currents_log[-1]} ({tag})"
        )
        t_cur += 20

    # 6. S2 link-loss timeout: BOTH exact 100/101 ms boundary AND 10 ms cadence sweep 10..110 ms (closes OPUS-R52-1).
    bus.positions = [2048] * len(P.JOINTS)
    t_cmd = t_cur
    assert _arm_handle("T " + " ".join(["100"] * len(P.JOINTS)), t_cmd)[0] == 1
    exp_drive = [j.sign * 100 for j in P.JOINTS]
    # Exact 100 ms stays enabled, 101 ms releases:
    bus.currents_log.clear()
    mach.call(tick_sym, r0=this_ptr, r1=t_cmd + P.LINK_TIMEOUT_MS, max_steps=60000)
    assert bus.currents_log[-1] == exp_drive, f"compiled tick() released prematurely at age==LINK_TIMEOUT_MS ({tag})"
    bus.currents_log.clear()
    mach.call(tick_sym, r0=this_ptr, r1=t_cmd + P.LINK_TIMEOUT_MS + 1, max_steps=60000)
    assert bus.currents_log and bus.currents_log[-1] == [0] * len(P.JOINTS), (
        f"compiled check_link_timeout()/tick() failed to zero currents at 101 ms ({tag}): {bus.currents_log}"
    )
    for j in P.JOINTS:
        assert bus.regs[j.dxl_id][64] == 0, f"compiled 101 ms timeout missed torque-off on ID {j.dxl_id} ({tag})"
    rc_q1, rep_q1 = _arm_handle("Q", t_cmd + P.LINK_TIMEOUT_MS + 10)
    assert rc_q1 == 1 and "en=0 reason=link" in rep_q1, f"compiled Q after 101 ms timeout ({tag}): {rep_q1!r}"

    # Realistic 10 ms cadence sweep (age 10, 20, ..., 100 -> driving; age 110 -> first zero frame & en=0 reason=link):
    t_cad = t_cmd + 200
    assert _arm_handle("E", t_cad)[0] == 1
    assert _arm_handle("T " + " ".join(["100"] * len(P.JOINTS)), t_cad)[0] == 1
    for age in range(10, P.LINK_TIMEOUT_MS + 1, 10):
        bus.currents_log.clear()
        mach.call(tick_sym, r0=this_ptr, r1=t_cad + age, max_steps=60000)
        assert bus.currents_log[-1] == exp_drive, f"compiled tick() released early at cadence age={age} ({tag})"
    bus.currents_log.clear()
    mach.call(tick_sym, r0=this_ptr, r1=t_cad + P.LINK_TIMEOUT_MS + 10, max_steps=60000)
    assert bus.currents_log and bus.currents_log[-1] == [0] * len(P.JOINTS), (
        f"compiled check_link_timeout() failed to release at 10 ms cadence age=110 ms ({tag}): {bus.currents_log}"
    )
    for j in P.JOINTS:
        assert bus.regs[j.dxl_id][64] == 0, f"compiled cadence link timeout missed torque-off on ID {j.dxl_id} ({tag})"
    rc_q2, rep_q2 = _arm_handle("Q", t_cad + P.LINK_TIMEOUT_MS + 20)
    assert rc_q2 == 1 and "en=0 reason=link" in rep_q2, f"compiled Q after cadence link timeout ({tag}): {rep_q2!r}"

    # 7. Position-mode (P) sign AND exact magnitude parity for +45 deg AND -15 deg goals (closes OPUS-R52-1).
    t_pm = t_cad + 300
    assert _arm_handle("E", t_pm)[0] == 1
    mach.call(tick_sym, r0=this_ptr, r1=t_pm + 10, max_steps=60000)  # establish exact 10 ms dt cadence
    assert _arm_handle("P " + " ".join(["45"] * len(P.JOINTS)), t_pm + 10)[0] == 1
    bus.currents_log.clear()
    mach.call(tick_sym, r0=this_ptr, r1=t_pm + 20, max_steps=60000)
    assert len(bus.currents_log) == 1
    for idx, (j, val) in enumerate(zip(P.JOINTS, bus.currents_log[-1])):
        assert abs(val) <= want_cap, f"compiled P-mode tick() exceeded cap on joint {idx}: {val} > {want_cap} ({tag})"
        # Goal 45 deg > 0 deg -> clamped goal is positive for every joint with hi > 0 -> must drive TOWARD goal!
        clamped_g = min(45.0, j.hi)
        if clamped_g > 0.0:
            exp_step = min(clamped_g, P.SLEW_DEG_PER_S * 0.01)
            exp_ma = max(-cap_f, min(cap_f, P.POSITION_KP_MA_PER_DEG * exp_step))
            exp_signed = int(j.sign * int(exp_ma + 0.5))
            assert val == exp_signed and val * j.sign > 0, (
                f"compiled P-mode (+45 deg) wrong sign/magnitude on joint {idx} ({j.name}): got {val} want {exp_signed} ({tag})"
            )
    # Negative P-mode goal (-15 deg) for joints with lo < 0: 2 ticks slew target past 0 into negative -> drives negatively!
    assert _arm_handle("P " + " ".join(["-15"] * len(P.JOINTS)), t_pm + 25)[0] == 1
    mach.call(tick_sym, r0=this_ptr, r1=t_pm + 30, max_steps=60000)
    bus.currents_log.clear()
    mach.call(tick_sym, r0=this_ptr, r1=t_pm + 40, max_steps=60000)
    assert len(bus.currents_log) == 1
    for idx, (j, val) in enumerate(zip(P.JOINTS, bus.currents_log[-1])):
        assert abs(val) <= want_cap
        if j.lo < 0.0:
            assert val * j.sign < 0, (
                f"compiled P-mode (-15 deg) drove wrong direction on joint {idx} ({j.name}): got {val} ({tag})"
            )

    # 8. Compiled Controller::feed() byte-by-byte execution: signed negative T, NUL, overlong (closes OPUS-R52-1).
    t_fd = t_pm + 100
    rep_fd_t = _arm_feed_line(("T " + " ".join(["-100"] * len(P.JOINTS)) + "\n").encode("ascii"), t_fd)
    assert rep_fd_t.startswith(f"S {t_fd} 1 1 "), f"compiled feed('T -100...') failed ({tag}): {rep_fd_t!r}"
    bus.currents_log.clear()
    mach.call(tick_sym, r0=this_ptr, r1=t_fd + 10, max_steps=60000)
    assert bus.currents_log[-1] == [j.sign * (-100) for j in P.JOINTS], (
        f"compiled feed('T -100...') inverted/corrupted negative sign: {bus.currents_log[-1]} ({tag})"
    )
    assert _arm_feed_line(b"T 10\x0010\n", t_fd + 20) == "ERR bad byte in line"
    assert _arm_feed_line(b"A" * 512 + b"\n", t_fd + 25) == "ERR line too long"

    # 9. Compiled Controller::handle("X") e-stop while enabled & driving (closes NEON-R52-2 PBC2 & CARBON-R52-1).
    t_x = t_fd + 30
    bus.currents_log.clear()
    rc_x, rep_x = _arm_handle("X", t_x)
    assert rc_x == 1 and rep_x == "OK", f"compiled handle(X) failed ({tag}): rc={rc_x} reply={rep_x!r}"
    assert bus.currents_log and bus.currents_log[-1] == [0] * len(P.JOINTS), (
        f"compiled handle(X) did not zero currents ({tag}): {bus.currents_log}"
    )
    for j in P.JOINTS:
        assert bus.regs[j.dxl_id][64] == 0, f"compiled handle(X) missed torque-off on ID {j.dxl_id} ({tag})"
    rc_qx, rep_qx = _arm_handle("Q", t_x + 5)
    assert rc_qx == 1 and "en=0 reason=stop" in rep_qx, f"compiled Q after X ({tag}): {rep_qx!r}"

    # 10. Compiled Controller::tick() hw_alert() fault release — BOTH read_state OK AND failed (closes NEON-R52-2 PBC3).
    t_hw = t_x + 50
    for fail_read in (False, True):
        assert _arm_handle("E", t_hw)[0] == 1
        assert _arm_handle("T " + " ".join(["80"] * len(P.JOINTS)), t_hw + 10)[0] == 1
        bus.hw_alert_flag = True
        bus.fail_read_state_count = 1 if fail_read else 0
        bus.currents_log.clear()
        mach.call(tick_sym, r0=this_ptr, r1=t_hw + 20, max_steps=60000)
        bus.hw_alert_flag = False
        bus.fail_read_state_count = 0
        assert bus.currents_log and bus.currents_log[-1] == [0] * len(P.JOINTS), (
            f"compiled tick() with hw_alert (fail_read={fail_read}) did not zero currents ({tag})"
        )
        for j in P.JOINTS:
            assert bus.regs[j.dxl_id][64] == 0, (
                f"compiled tick() with hw_alert (fail_read={fail_read}) missed torque-off on ID {j.dxl_id} ({tag})"
            )
        rc_qh, rep_qh = _arm_handle("Q", t_hw + 25)
        assert rc_qh == 1 and "en=0 reason=fault" in rep_qh, (
            f"compiled Q after hw_alert (fail_read={fail_read}) ({tag}): {rep_qh!r}"
        )
        t_hw += 50

    # 11. Compiled Controller::tick() 3-strike BUS_ERROR_LIMIT release on BOTH read_state() AND write_currents() (NEON-R52-2 PBC7).
    t_bus = t_hw + 50
    # 11a: 3 consecutive read_state() failures:
    assert _arm_handle("E", t_bus)[0] == 1
    assert _arm_handle("T " + " ".join(["80"] * len(P.JOINTS)), t_bus + 10)[0] == 1
    bus.fail_read_state_count = 3
    for strike in (1, 2):
        bus.currents_log.clear()
        mach.call(tick_sym, r0=this_ptr, r1=t_bus + 10 + 10 * strike, max_steps=60000)
        assert bus.currents_log and bus.currents_log[-1] == [0] * len(P.JOINTS)
        _, rq = _arm_handle("Q", t_bus + 10 + 10 * strike)
        assert f"en=1 reason=none" in rq and f"bus_err={strike}" in rq, f"read_state strike {strike} unexpected Q ({tag}): {rq!r}"
    bus.currents_log.clear()
    mach.call(tick_sym, r0=this_ptr, r1=t_bus + 40, max_steps=60000)
    assert bus.currents_log and bus.currents_log[-1] == [0] * len(P.JOINTS)
    for j in P.JOINTS:
        assert bus.regs[j.dxl_id][64] == 0, f"compiled 3-strike read_state failure missed torque-off on ID {j.dxl_id} ({tag})"
    _, rq3 = _arm_handle("Q", t_bus + 45)
    assert "en=0 reason=bus" in rq3, f"compiled Q after 3 read_state failures ({tag}): {rq3!r}"

    # 11b: 3 consecutive write_currents() failures:
    t_wfail = t_bus + 100
    assert _arm_handle("E", t_wfail)[0] == 1
    assert _arm_handle("T " + " ".join(["80"] * len(P.JOINTS)), t_wfail + 10)[0] == 1
    bus.fail_write_currents_count = 3
    for strike in (1, 2):
        mach.call(tick_sym, r0=this_ptr, r1=t_wfail + 10 + 10 * strike, max_steps=60000)
        _, rq = _arm_handle("Q", t_wfail + 10 + 10 * strike)
        assert "en=1 reason=none" in rq and f"bus_err={strike}" in rq, f"write_currents strike {strike} unexpected Q ({tag}): {rq!r}"
    bus.currents_log.clear()
    mach.call(tick_sym, r0=this_ptr, r1=t_wfail + 40, max_steps=60000)
    for j in P.JOINTS:
        assert bus.regs[j.dxl_id][64] == 0, f"compiled 3-strike write_currents failure missed torque-off on ID {j.dxl_id} ({tag})"
    _, rq_w3 = _arm_handle("Q", t_wfail + 45)
    assert "en=0 reason=bus" in rq_w3, f"compiled Q after 3 write_currents failures ({tag}): {rq_w3!r}"

    # 12. Differential ARM-vs-SimController replay fed byte-by-byte through compiled Controller::feed() + tick() (OPUS-R52-1).
    bus_diff = _ArmFakeBus()
    bus_diff.sync_measured_from_goal = True
    mach_diff = _Thumb1Machine(
        fn_lines,
        load_names,
        post_mem,
        blx_hook=bus_diff.handle_blx,
        addr_to_sym=addr_to_sym,
    )
    sim_bus = SimBus()
    sim_ctrl = SimController(sim_bus, execution_mode=(tag == "exec"))
    assert mach_diff.call(begin_sym, r0=this_ptr, r1=5000, max_steps=80000) == 1
    assert sim_ctrl.begin(5000) is True
    bus_diff.currents_log.clear()

    def _diff_feed(cmd: str, t_ms: int) -> None:
        mach_diff.write_bytes(reply_addr, b"\x00" * 16)
        raw = (cmd + "\n").encode("ascii")
        for idx, b in enumerate(raw):
            rc = mach_diff.call(feed_sym, r0=this_ptr, r1=b, r2=t_ms, r3=reply_addr, stack_words=(512,), max_steps=120000)
            assert rc == (1 if idx + 1 == len(raw) else 0)
        arm_rep = mach_diff.read_cstr(reply_addr)
        _, sim_rep = sim_ctrl.handle(cmd, t_ms)
        assert arm_rep == sim_rep, f"differential ARM vs SimController reply mismatch on {cmd!r}@{t_ms} ({tag}):\n  ARM: {arm_rep!r}\n  SIM: {sim_rep!r}"

    def _diff_pose(positions: list[int]) -> None:
        bus_diff.positions = list(positions)
        for j_i, pos in enumerate(positions):
            sim_bus.servo[j_i].position = pos

    def _diff_tick(t_ms: int) -> None:
        bus_diff.currents_log.clear()
        mach_diff.call(tick_sym, r0=this_ptr, r1=t_ms, max_steps=60000)
        sim_ctrl.tick(t_ms)
        if sim_ctrl.enabled and sim_ctrl.fresh:
            sim_frame = [s.goal for s in sim_bus.servo]
            assert bus_diff.currents_log and bus_diff.currents_log[-1] == sim_frame, (
                f"differential ARM vs SimController current frame mismatch @{t_ms} ({tag}):\n"
                f"  ARM: {bus_diff.currents_log}\n  SIM: {sim_frame}"
            )

    t_d = 5010
    _diff_feed("V", t_d)
    _diff_feed("V r53sync", t_d + 5)
    _diff_feed("L", t_d + 10)
    _diff_feed("Z ?", t_d + 15)
    _diff_feed("Z", t_d + 20)
    _diff_feed("E", t_d + 30)
    _diff_feed("T " + " ".join(str(v) for v in (50, -75, 250, -350, 0, 120, -180, 400, -400, 33, -66, 99, -155)), t_d + 40)
    _diff_tick(t_d + 50)
    _diff_pose([2048 + j.sign * int(round(max(j.lo + 1.0, min(j.hi - 1.0, 12.5)) * counts_per_deg)) for j in P.JOINTS])
    _diff_tick(t_d + 60)
    _diff_feed("H", t_d + 65)
    _diff_feed("P " + " ".join(str(v) for v in (35, -10, 45, 20, -5, 40, 30, 15, -10, 25, 35, 10, -5)), t_d + 70)
    for dt_i in (80, 90, 100):
        _diff_tick(t_d + dt_i)
    _diff_pose([2048 + j.sign * int(round((j.hi + 6.0) * counts_per_deg)) for j in P.JOINTS])
    _diff_feed("T " + " ".join(["120"] * len(P.JOINTS)), t_d + 110)
    _diff_tick(t_d + 120)
    _diff_pose([2048 + j.sign * int(round((j.lo - 6.0) * counts_per_deg)) for j in P.JOINTS])
    _diff_feed("T " + " ".join(["-120"] * len(P.JOINTS)), t_d + 130)
    _diff_tick(t_d + 140)
    _diff_feed("Q", t_d + 145)
    _diff_feed("X", t_d + 150)
    _diff_feed("Q", t_d + 155)


def _dxl2_crc16_py(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= (b << 8) & 0xFFFF
        for _ in range(8):
            crc = (((crc << 1) ^ 0x8005) & 0xFFFF) if (crc & 0x8000) else ((crc << 1) & 0xFFFF)
    return crc


def _dxl2_make_status_py(sid: int, err: int, params: bytes) -> bytes:
    body = bytearray([0xFF, 0xFF, 0xFD, 0x00, sid, 0, 0, 0x55, err])
    p2, p1 = 0x55, err
    for b in params:
        body.append(b)
        if p2 == 0xFF and p1 == 0xFF and b == 0xFD:
            body.append(0xFD)
            p2, p1 = 0xFD, 0xFD
        else:
            p2, p1 = p1, b
    flen = (len(body) - 7) + 2
    body[5] = flen & 0xFF
    body[6] = (flen >> 8) & 0xFF
    crc = _dxl2_crc16_py(bytes(body))
    body.append(crc & 0xFF)
    body.append((crc >> 8) & 0xFF)
    return bytes(body)


def _dxl2_parse_tx_py(raw: bytes) -> tuple[int, int, bytes]:
    assert len(raw) >= 10 and raw[:4] == b"\xFF\xFF\xFD\x00", f"malformed Protocol 2.0 TX header: {raw.hex()}"
    sid = raw[4]
    flen = raw[5] | (raw[6] << 8)
    assert len(raw) == 7 + flen, f"TX length mismatch: len={len(raw)} field_len={flen}"
    crc_want = _dxl2_crc16_py(raw[:-2])
    crc_got = raw[-2] | (raw[-1] << 8)
    assert crc_got == crc_want, f"TX CRC mismatch: got=0x{crc_got:04x} want=0x{crc_want:04x}"
    inst = raw[7]
    # Unstuff TX parameters:
    params = bytearray()
    p2, p1, exp_stuff = 0, inst, False
    for b in raw[8:-2]:
        if exp_stuff:
            assert b == 0xFD, f"bad TX stuff byte 0x{b:02x}"
            exp_stuff = False
            p2, p1 = 0, 0
        else:
            params.append(b)
            exp_stuff = p2 == 0xFF and p1 == 0xFF and b == 0xFD
            p2, p1 = p1, b
    assert not exp_stuff
    return sid, inst, bytes(params)


def _simulate_dxlbus_arm_suite(
    fn_lines: dict[str, list[str]],
    addr_to_sym: dict[int, str],
    post_mem: dict[int, int],
    elf_sym_map: dict[str, tuple[int, str, str]],
    want_cap: int,
    tag: str,
    *,
    sketch_obj_fn_names: set[str] | frozenset[str],
) -> None:
    """Concretely execute compiled ARM Thumb-1 `DxlBus::write()`, `DxlBus::write_currents()`,
    `DxlBus::read_state()`, `DxlBus::hw_alert()`, and underlying `dxl2::Transport<Uart, ArduinoClock>`
    against a virtual Protocol 2.0 `Uart` wire hook (closes NEON-R52-2 PBC4 & PBC8)."""
    bus_sym = elf_sym_map.get("bus")
    serial1_sym = elf_sym_map.get("Serial1")
    vtable_uart_sym = elf_sym_map.get("vtable for Uart")
    assert bus_sym and serial1_sym and vtable_uart_sym, "missing bus/Serial1/vtable for Uart symbols in ELF"
    bus_ptr = bus_sym[0]
    serial1_ptr = serial1_sym[0]
    vtable_uart_ptr = vtable_uart_sym[0] + 8

    write_sym = "DxlBus::write(unsigned char, unsigned short, unsigned long, unsigned char)"
    read_sym = "DxlBus::read(unsigned char, unsigned short, unsigned char, unsigned long&)"
    wc_sym = "DxlBus::write_currents(short const*)"
    rs_sym = "DxlBus::read_state(long*, short*)"
    hw_sym = "DxlBus::hw_alert() const"
    for req in (write_sym, read_sym, wc_sym, rs_sym, hw_sym):
        assert req in fn_lines, f"missing compiled {req} in ELF"

    load_names = sorted(
        n for n in sketch_obj_fn_names if n.startswith(("DxlBus::", "dxl2::")) or n in (write_sym, read_sym, wc_sym, rs_sym, hw_sym)
    )
    tx_frames: list[bytes] = []
    rx_queue = bytearray()
    next_rx_on_tx = bytearray()
    cur_us = 10_000

    def _uart_bl_hook(tgt: str, _next_pc: int, _cs: list[int], m: _Thumb1Machine):
        nonlocal cur_us
        if tgt == "micros":
            cur_us = (cur_us + 50) & 0xFFFFFFFF
            m.regs["r0"] = cur_us
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return "handled"
        if tgt == "millis":
            m.regs["r0"] = (cur_us // 1000) & 0xFFFFFFFF
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return "handled"
        return None

    def _uart_blx_hook(tgt_addr: int, m: _Thumb1Machine) -> bool:
        nonlocal cur_us
        sym = m.addr_to_sym.get(tgt_addr, "")
        if sym in (
            "arduino::Print::write(unsigned char const*, unsigned int)",
            "Print::write(unsigned char const*, unsigned int)",
        ) or sym.startswith(("Uart::write(unsigned char const*", "arduino::Print::write(unsigned char const*")):
            buf_p = m.regs["r1"]
            n_len = m.regs["r2"]
            raw = bytes(m.read_u8(buf_p + i) for i in range(n_len))
            tx_frames.append(raw)
            if next_rx_on_tx:
                rx_queue.extend(next_rx_on_tx)
                next_rx_on_tx.clear()
            m.regs["r0"] = n_len
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        if sym == "Uart::flush()":
            m.regs["r0"] = m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        if sym == "Uart::available()":
            if not rx_queue:
                cur_us = (cur_us + 100) & 0xFFFFFFFF
            m.regs["r0"] = len(rx_queue)
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        if sym == "Uart::read()":
            m.regs["r0"] = rx_queue.pop(0) if rx_queue else 0xFFFFFFFF
            m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
            return True
        return False

    mach = _Thumb1Machine(
        fn_lines,
        load_names,
        post_mem,
        bl_hook=_uart_bl_hook,
        blx_hook=_uart_blx_hook,
        addr_to_sym=addr_to_sym,
    )
    # Populate Serial1's vtable pointer from the real flash `vtable for Uart + 8` so virtual calls resolve natively.
    mach.write_u32(serial1_ptr, vtable_uart_ptr)

    # 1. Compiled DxlBus::write(id=1, ADDR_CURRENT_LIMIT=38, want_cap, size=2): verify exact Protocol 2.0 wire bytes!
    tx_frames.clear()
    rx_queue.clear()
    next_rx_on_tx[:] = _dxl2_make_status_py(1, 0x00, b"")
    rc_w = mach.call(write_sym, r0=bus_ptr, r1=1, r2=38, r3=want_cap, stack_words=(2,), max_steps=120000)
    assert rc_w == 1 and len(tx_frames) == 1, f"compiled DxlBus::write() failed ({tag}): rc={rc_w} tx={len(tx_frames)}"
    sid, inst, params = _dxl2_parse_tx_py(tx_frames[0])
    assert sid == 1 and inst == 0x03 and len(params) == 4, f"unexpected DxlBus::write packet ({tag}): {(sid, inst, params.hex())}"
    addr_got = params[0] | (params[1] << 8)
    val_got = params[2] | (params[3] << 8)
    assert addr_got == 38 and val_got == want_cap, (
        f"compiled DxlBus::write(ADDR_CURRENT_LIMIT) emitted addr={addr_got} val={val_got} (want 38, {want_cap}) ({tag})"
    )

    # 2. Compiled DxlBus::write_currents(signed_currents): verify exact 13-servo Sync Write wire bytes (kills 4x PBC4!).
    want_cur = [want_cap if (i % 2 == 0) else -want_cap for i in range(len(P.JOINTS))]
    cur_buf_addr = 0x20007100
    for i, cv in enumerate(want_cur):
        mach.write_u16(cur_buf_addr + 2 * i, cv & 0xFFFF)
    tx_frames.clear()
    rc_wc = mach.call(wc_sym, r0=bus_ptr, r1=cur_buf_addr, max_steps=200000)
    assert rc_wc == 1 and len(tx_frames) == 1, f"compiled DxlBus::write_currents() failed ({tag}): rc={rc_wc}"
    sid_sw, inst_sw, params_sw = _dxl2_parse_tx_py(tx_frames[0])
    assert sid_sw == 0xFE and inst_sw == 0x83, f"unexpected Sync Write header ({tag}): {(sid_sw, inst_sw)}"
    sw_addr = params_sw[0] | (params_sw[1] << 8)
    sw_len = params_sw[2] | (params_sw[3] << 8)
    assert sw_addr == 102 and sw_len == 2 and len(params_sw) == 4 + 3 * len(P.JOINTS)
    for idx, j in enumerate(P.JOINTS):
        off = 4 + 3 * idx
        got_id = params_sw[off]
        raw_c = params_sw[off + 1] | (params_sw[off + 2] << 8)
        got_c = (raw_c - 0x10000) if raw_c >= 0x8000 else raw_c
        assert got_id == j.dxl_id and got_c == want_cur[idx], (
            f"compiled DxlBus::write_currents() wire mismatch on joint {idx}: id={got_id} cur={got_c} (want {j.dxl_id}, {want_cur[idx]}) ({tag})"
        )

    # 3. Compiled DxlBus::read_state() + dxl2::Transport::rx_status(): normal unpacking (incl. `10 FF FD` non-stuffed
    #    and real `FF FF FD FD` stuffed payloads) + 0x80 Hardware Error Alert propagation (kills PBC8!).
    pos_buf_addr = 0x20007140
    meas_buf_addr = 0x20007190
    exp_pos = [2048 + 37 * i - 200 for i in range(len(P.JOINTS))]
    exp_cur = [-240 if i == 0 else (-100 if i == 1 else (15 * i - 90)) for i in range(len(P.JOINTS))]
    st_bytes = bytearray()
    for idx, j in enumerate(P.JOINTS):
        vel = -3 if idx == 0 else (253 if idx == 1 else (-1 if idx == 2 else 0))
        pos_v = 0x000000FD if idx == 2 else exp_pos[idx]
        if idx == 2:
            exp_pos[idx] = pos_v
        pay = struct.pack("<hii", exp_cur[idx], vel, pos_v)
        st_bytes.extend(_dxl2_make_status_py(j.dxl_id, 0x00, pay))
    tx_frames.clear()
    rx_queue.clear()
    next_rx_on_tx[:] = st_bytes
    rc_rs = mach.call(rs_sym, r0=bus_ptr, r1=pos_buf_addr, r2=meas_buf_addr, max_steps=600000)
    assert rc_rs == 1, f"compiled DxlBus::read_state() failed on valid 13-servo Sync Read ({tag})"
    assert mach.call(hw_sym, r0=bus_ptr, max_steps=1000) == 0
    for idx in range(len(P.JOINTS)):
        raw_p = mach.read_u32(pos_buf_addr + 4 * idx)
        got_p = (raw_p - 0x100000000) if raw_p >= 0x80000000 else raw_p
        raw_c = mach.read_u16(meas_buf_addr + 2 * idx)
        got_c = (raw_c - 0x10000) if raw_c >= 0x8000 else raw_c
        assert got_p == exp_pos[idx] and got_c == exp_cur[idx], (
            f"compiled DxlBus::read_state() unpacked wrong value on joint {idx}: got ({got_p}, {got_c}) want ({exp_pos[idx]}, {exp_cur[idx]}) ({tag})"
        )

    # 4. Compiled DxlBus::read_state() with ERR_ALERT_BIT (0x80) on servo 5 (full frame AND partial timeout):
    st_alert = bytearray()
    for idx, j in enumerate(P.JOINTS):
        err_b = 0x80 if idx == 4 else 0x00
        pay = struct.pack("<hii", 0, 0, 2048)
        st_alert.extend(_dxl2_make_status_py(j.dxl_id, err_b, pay))
    rx_queue.clear()
    next_rx_on_tx[:] = st_alert
    rc_rs_al = mach.call(rs_sym, r0=bus_ptr, r1=pos_buf_addr, r2=meas_buf_addr, max_steps=600000)
    assert rc_rs_al == 1, f"compiled DxlBus::read_state() failed with 0x80 alert bit ({tag})"
    assert mach.call(hw_sym, r0=bus_ptr, max_steps=1000) == 1, (
        f"compiled DxlBus::read_state()/rx_status() failed to propagate 0x80 Hardware Error Alert ({tag})"
    )

    # Partial Sync Read: servo 3 sets 0x80, servo 4 times out -> read_state returns 0 AND hw_alert() == 1!
    st_partial = bytearray()
    for idx in range(3):
        err_b = 0x80 if idx == 2 else 0x00
        st_partial.extend(_dxl2_make_status_py(P.JOINTS[idx].dxl_id, err_b, struct.pack("<hii", 0, 0, 2048)))
    rx_queue.clear()
    next_rx_on_tx[:] = st_partial
    rc_rs_part = mach.call(rs_sym, r0=bus_ptr, r1=pos_buf_addr, r2=meas_buf_addr, max_steps=600000)
    assert rc_rs_part == 0, f"compiled DxlBus::read_state() succeeded on partial Sync Read ({tag})"
    assert mach.call(hw_sym, r0=bus_ptr, max_steps=1000) == 1, (
        f"compiled DxlBus::read_state() lost upstream 0x80 Hardware Error Alert on partial Sync Read ({tag})"
    )

    # 5. Compiled DxlBus::read() across 1-byte, 2-byte, and 4-byte registers + silent-bus 5 ms timeout (NEON-R53-2).
    read_val_addr = 0x200071D0
    for r_id, r_addr, r_sz, r_pay, want_v in (
        (2, 64, 1, b"\x01", 1),
        (3, 38, 2, struct.pack("<H", want_cap), want_cap),
        (4, 132, 4, struct.pack("<I", 0x12345678), 0x12345678),
    ):
        tx_frames.clear()
        rx_queue.clear()
        next_rx_on_tx[:] = _dxl2_make_status_py(r_id, 0x00, r_pay)
        mach.write_u32(read_val_addr, 0xDEADBEEF)
        rc_r = mach.call(read_sym, r0=bus_ptr, r1=r_id, r2=r_addr, r3=r_sz, stack_words=(read_val_addr,), max_steps=120000)
        assert rc_r == 1 and len(tx_frames) == 1, f"compiled DxlBus::read(id={r_id}, addr={r_addr}, sz={r_sz}) failed ({tag}): rc={rc_r}"
        sid_r, inst_r, params_r = _dxl2_parse_tx_py(tx_frames[0])
        assert sid_r == r_id and inst_r == 0x02 and params_r == struct.pack("<HH", r_addr, r_sz), (
            f"compiled DxlBus::read() emitted unexpected TX packet ({tag}): {(sid_r, inst_r, params_r.hex())}"
        )
        got_rv = mach.read_u32(read_val_addr)
        assert got_rv == want_v, f"compiled DxlBus::read() unpacked 0x{got_rv:x} (want 0x{want_v:x}) ({tag})"

    # Silent-bus DxlBus::read() must time out at DXL_TIMEOUT_MS (5 ms), and DxlBus::write() must distinguish
    # RAM (addr >= 64 -> 5 ms) vs EEPROM (addr < 64 -> 50 ms) wire deadlines on the compiled ARM ELF (NEON-R53-2).
    # First clear idle_wait_pending with a quick valid write so each timed silent call starts cleanly.
    rx_queue.clear()
    next_rx_on_tx[:] = _dxl2_make_status_py(1, 0x00, b"")
    assert mach.call(write_sym, r0=bus_ptr, r1=1, r2=64, r3=0, stack_words=(1,), max_steps=120000) == 1

    rx_queue.clear()
    next_rx_on_tx.clear()
    t0_read = cur_us
    rc_r_to = mach.call(read_sym, r0=bus_ptr, r1=1, r2=64, r3=1, stack_words=(read_val_addr,), max_steps=120000)
    dt_read_us = (cur_us - t0_read) & 0xFFFFFFFF
    assert rc_r_to == 0 and 4_500 <= dt_read_us <= 6_500, (
        f"compiled DxlBus::read() silent timeout mismatch ({tag}): rc={rc_r_to} dt_us={dt_read_us} (want 5000 us)"
    )

    for w_label, w_addr, lo_us, hi_us in (
        ("RAM_64", 64, 4_500, 6_500),
        ("EEPROM_38", 38, 49_000, 52_000),
        ("EEPROM_63", 63, 49_000, 52_000),
    ):
        # Clear idle_wait_pending before timing so BUS_IDLE_US (300 us) doesn't skew measurement.
        rx_queue.clear()
        next_rx_on_tx[:] = _dxl2_make_status_py(1, 0x00, b"")
        assert mach.call(write_sym, r0=bus_ptr, r1=1, r2=64, r3=0, stack_words=(1,), max_steps=120000) == 1
        rx_queue.clear()
        next_rx_on_tx.clear()
        t0_w = cur_us
        rc_w_to = mach.call(write_sym, r0=bus_ptr, r1=1, r2=w_addr, r3=0, stack_words=(1,), max_steps=400000)
        dt_w_us = (cur_us - t0_w) & 0xFFFFFFFF
        assert rc_w_to == 0 and lo_us <= dt_w_us <= hi_us, (
            f"compiled DxlBus::write({w_label}, addr={w_addr}) silent timeout mismatch ({tag}): "
            f"rc={rc_w_to} dt_us={dt_w_us} (want [{lo_us}, {hi_us}])"
        )


def _simulate_loop_arm_suite(
    fn_lines: dict[str, list[str]],
    addr_to_sym: dict[int, str],
    post_mem: dict[int, int],
    elf_sym_map: dict[str, tuple[int, str, str]],
    want_cap: int,
    tag: str,
    *,
    sketch_obj_fn_names: set[str] | frozenset[str],
    ctrl_obj_fn_names: set[str] | frozenset[str],
) -> None:
    """Concretely execute compiled ARM Thumb-1 `loop()` end-to-end (`watchdog_feed()` -> `run_due_tick()` ->
    `Controller::tick()` -> `Controller::pump()`/`feed()`/`handle()` -> `ReplyTx::send_line()`/`pump<UsbTxSink>()` ->
    `UsbTxSink::availableForWrite()`/`write()`) with strict SAMD21 WDT/USB MMIO monitoring
    (closes NEON-R52-2 PBC1 & CARBON-R52-1 WDT->CTRL disable in loop())."""
    assert "loop" in fn_lines and "watchdog_feed()" in fn_lines
    next_tick_sym = elf_sym_map.get("next_tick_ms")
    assert next_tick_sym is not None, "missing next_tick_ms symbol in ELF"
    next_tick_addr = next_tick_sym[0]

    load_names = sorted(set(sketch_obj_fn_names) | set(ctrl_obj_fn_names) | {"loop", "watchdog_feed()"})
    bus = _ArmFakeBus()
    # setup() left controller->begin() mocked; initialize controller cleanly via loop's real controller ptr first.
    ctrl_ptr_sym = elf_sym_map.get("controller")
    assert ctrl_ptr_sym is not None, "missing controller pointer symbol in ELF"

    wdt_clears: list[int] = []
    usb_rx = bytearray()
    usb_tx_out = bytearray()
    led_writes: list[tuple[int, int]] = []
    cur_ms = 105  # setup() started at initial_millis=100, delay/begin advanced to ~105 -> next_tick_ms == 115
    usb_configured = 1
    usb_active_ep = 3
    usb_ep0_decoy_bulk_in = False
    usb_bk1rdy = 0
    usb_write_fail = False
    usb_write_calls = 0
    usb_write_lens: list[int] = []

    def _loop_mmio_read(a: int) -> int | None:
        if a == 0x40001000:
            return 0x02  # WDT->CTRL.ENABLE == 1
        if a == 0x40001007:
            return 0x00  # WDT->STATUS.SYNCBUSY == 0
        # SAMD21 USB DeviceEndpoint[ep]: EPCFG (+0x00) bit 6:4 = EPTYPE1 (3 = Bulk IN), EPSTATUS (+0x06) bit 7 = BK1RDY
        if 0x41005100 <= a < 0x41005200:
            ep = (a - 0x41005100) // 0x20
            off = (a - 0x41005100) % 0x20
            if ep == 0 and usb_ep0_decoy_bulk_in:
                if off == 0x00:
                    return 0x30  # Decoy EP0 EPTYPE1 == 3 with BK1RDY == 0 (UsbTxSink must skip EP0!)
                return 0x00
            if ep == usb_active_ep:
                if off == 0x00:
                    return 0x30
                if off == 0x06:
                    return 0x80 if usb_bk1rdy else 0x00
            return 0x00
        return None

    def _loop_mmio_write(a: int, width: int, val: int) -> None:
        if a == 0x40001008 and width == 1 and (val & 0xFF) == 0xA5:
            wdt_clears.append(val & 0xFF)
            return
        for k in range(width):
            ba = (a + k) & 0xFFFFFFFF
            if _is_mmio_addr(ba):
                raise AssertionError(
                    f"forbidden MMIO write inside compiled loop() at 0x{ba:08x} (base=0x{a:08x}, width={width}, val=0x{val:x}) ({tag})"
                )

    def _loop_bl_hook(tgt: str, _next_pc: int, _cs: list[int], m: _Thumb1Machine):
        nonlocal usb_write_calls
        if tgt == "millis":
            m.regs["r0"] = cur_ms & 0xFFFFFFFF
        elif tgt == "micros":
            m.regs["r0"] = (cur_ms * 1000) & 0xFFFFFFFF
        elif tgt == "digitalWrite":
            led_writes.append((m.regs["r0"], m.regs["r1"]))
            m.regs["r0"] = 0
        elif tgt == "USBDeviceClass::configured()":
            m.regs["r0"] = usb_configured
        elif tgt == "Serial_::available()":
            m.regs["r0"] = len(usb_rx)
        elif tgt == "Serial_::read()":
            m.regs["r0"] = usb_rx.pop(0) if usb_rx else 0xFFFFFFFF
        elif tgt == "Serial_::write(unsigned char const*, unsigned int)":
            buf_p, n_len = m.regs["r1"], m.regs["r2"]
            usb_write_calls += 1
            usb_write_lens.append(n_len)
            if usb_write_fail:
                m.regs["r0"] = 0xFFFFFFFF  # CDC.cpp (size_t)-1 on USB reset
            else:
                usb_tx_out.extend(m.read_u8(buf_p + i) for i in range(n_len))
                m.regs["r0"] = n_len
        else:
            return None
        m.regs["r1"] = m.regs["r2"] = m.regs["r3"] = 0
        return "handled"

    mach = _Thumb1Machine(
        fn_lines,
        load_names,
        post_mem,
        mmio_read_hook=_loop_mmio_read,
        mmio_write_hook=_loop_mmio_write,
        bl_hook=_loop_bl_hook,
        blx_hook=bus.handle_blx,
        addr_to_sym=addr_to_sym,
    )
    ctrl_this = mach.read_u32(ctrl_ptr_sym[0])
    assert ctrl_this != 0
    # Run begin() so the Controller object starts in clean post-boot state (matching setup()).
    assert mach.call("glove1::Controller::begin(unsigned long)", r0=ctrl_this, r1=105, max_steps=100000) == 1
    next_tick_init = mach.read_u32(next_tick_addr)
    cur_ms = (next_tick_init - 1) & 0xFFFFFFFF

    # Pass 1: before next_tick_ms -> watchdog_feed() fires, tick() does NOT fire; `Q\n` emits reply over USB!
    bus.read_state_calls = 0
    wdt_clears.clear()
    usb_rx.extend(b"Q\n")
    mach.call("loop", sp_init=0x20007F00, max_steps=200000)
    assert wdt_clears == [0xA5], f"compiled loop() missed watchdog_feed() before tick ({tag}): {wdt_clears}"
    assert bus.read_state_calls == 0, f"compiled loop() ran tick() before next_tick_ms ({tag})"
    # Drain any remaining ReplyTx chunks (Q reply is ~95 bytes -> 2 chunks of <= 63 bytes):
    mach.call("loop", sp_init=0x20007F00, max_steps=200000)
    q_wire = usb_tx_out.decode("ascii", errors="replace")
    assert "OK en=0 reason=boot" in q_wire and f"cap_ma={want_cap}" in q_wire and q_wire.endswith("\r\n"), (
        f"compiled loop() USB ReplyTx output mismatch ({tag}): {q_wire!r}"
    )

    # Pass 2: Send `E\n` then advance millis to next_tick_ms -> BOTH watchdog_feed() AND Controller::tick() MUST run!
    usb_tx_out.clear()
    usb_rx.extend(b"E\n")
    mach.call("loop", sp_init=0x20007F00, max_steps=300000)
    for _ in range(4):
        mach.call("loop", sp_init=0x20007F00, max_steps=200000)
    e_wire = usb_tx_out.decode("ascii", errors="replace")
    assert e_wire.startswith(f"S {cur_ms} 1 1 ") and e_wire.endswith("\r\n"), (
        f"compiled loop() E command failed ({tag}): {e_wire!r}"
    )
    usb_tx_out.clear()
    usb_rx.extend(("T " + " ".join(["1000"] * len(P.JOINTS)) + "\n").encode("ascii"))
    mach.call("loop", sp_init=0x20007F00, max_steps=300000)

    # Advance clock to exact due tick deadline -> tick() MUST execute and emit capped signed currents (kills PBC1!).
    cur_ms = mach.read_u32(next_tick_addr)
    bus.read_state_calls = 0
    bus.currents_log.clear()
    wdt_clears.clear()
    mach.call("loop", sp_init=0x20007F00, max_steps=300000)
    assert wdt_clears == [0xA5], f"compiled loop() missed watchdog_feed() on due tick ({tag})"
    assert bus.read_state_calls == 1, f"compiled loop() skipped run_due_tick()/Controller::tick() at due deadline ({tag})"
    assert bus.currents_log and bus.currents_log[-1] == [j.sign * want_cap for j in P.JOINTS], (
        f"compiled loop() due tick emitted unexpected currents ({tag}): {bus.currents_log}"
    )

    # Pass 3: Advance past LINK_TIMEOUT_MS with no host commands -> loop() tick MUST release torque!
    cur_ms = (cur_ms + P.LINK_TIMEOUT_MS + 20) & 0xFFFFFFFF
    bus.currents_log.clear()
    mach.call("loop", sp_init=0x20007F00, max_steps=300000)
    assert bus.currents_log and bus.currents_log[-1] == [0] * len(P.JOINTS), (
        f"compiled loop() failed to release on link timeout ({tag}): {bus.currents_log}"
    )
    for j in P.JOINTS:
        assert bus.regs[j.dxl_id][64] == 0, f"compiled loop() link-timeout release missed torque-off on ID {j.dxl_id} ({tag})"

    # Pass 4 (NEON-R53-2): Stalled USB Bulk IN (`BK1RDY == 1` on EP7 with decoy ready EP0) -> `UsbTxSink` MUST NOT
    # call `Serial_::write` (preventing USBCore.cpp 70-260 ms blocking stall), and `ReplyTx` drops stale queued reply
    # after STALL_TIMEOUT_MS!
    usb_tx_out.clear()
    usb_rx.clear()
    usb_ep0_decoy_bulk_in = True
    usb_active_ep = 7
    usb_bk1rdy = 1
    usb_configured = 1
    usb_write_fail = False
    usb_write_calls = 0
    usb_rx.extend(b"Q\n")
    mach.call("loop", sp_init=0x20007F00, max_steps=300000)
    assert usb_write_calls == 0 and not usb_tx_out, (
        f"compiled loop() called Serial_::write while Bulk IN BK1RDY==1 on EP7 ({tag}): calls={usb_write_calls}"
    )
    # Advance past ReplyTx::STALL_TIMEOUT_MS (60 ms) while still stalled, then recover BK1RDY == 0 on EP7:
    # stale Q reply must be dropped cleanly and a fresh `V\n` reply must drain intact with chunk <= 63 bytes.
    cur_ms = (cur_ms + 300) & 0xFFFFFFFF
    mach.call("loop", sp_init=0x20007F00, max_steps=300000)
    assert usb_write_calls == 0, f"compiled loop() called Serial_::write during sustained BK1RDY==1 stall ({tag})"
    usb_bk1rdy = 0
    usb_write_lens.clear()
    usb_rx.extend(b"V\n")
    for _ in range(3):
        mach.call("loop", sp_init=0x20007F00, max_steps=300000)
    v_wire = usb_tx_out.decode("ascii", errors="replace")
    assert "OK en=0" not in v_wire and "glove1" in v_wire and v_wire.endswith("\r\n"), (
        f"compiled loop() failed to drop stalled reply or drain V on EP7 ({tag}): {v_wire!r}"
    )
    assert usb_write_lens and max(usb_write_lens) <= 63, f"compiled loop() wrote >63B USB packet ({tag}): {usb_write_lens}"

    # Pass 5 (NEON-R53-2): USB disconnected (`USBDeviceClass::configured() == 0` with `BK1RDY == 0`) -> MUST NOT write!
    usb_tx_out.clear()
    usb_configured = 0
    usb_bk1rdy = 0
    usb_write_calls = 0
    usb_rx.extend(b"Q\n")
    mach.call("loop", sp_init=0x20007F00, max_steps=300000)
    assert usb_write_calls == 0 and not usb_tx_out, (
        f"compiled loop() called Serial_::write while USBDevice.configured()==0 ({tag}): calls={usb_write_calls}"
    )
    # Drop the pending Q via stall timeout before Pass 6.
    cur_ms = (cur_ms + 300) & 0xFFFFFFFF
    mach.call("loop", sp_init=0x20007F00, max_steps=300000)

    # Pass 6 (NEON-R53-2): `Serial_::write` returning `(size_t)-1` (0xFFFFFFFF on USB reset) -> `UsbTxSink::write()`
    # must clamp to 0 without advancing/corrupting `ReplyTx`, and recovering `Serial_::write` drains `V` intact!
    usb_tx_out.clear()
    usb_configured = 1
    usb_bk1rdy = 0
    usb_write_fail = True
    usb_write_calls = 0
    usb_rx.extend(b"V\n")
    mach.call("loop", sp_init=0x20007F00, max_steps=300000)
    assert usb_write_calls >= 1 and not usb_tx_out
    usb_write_fail = False
    for _ in range(3):
        mach.call("loop", sp_init=0x20007F00, max_steps=300000)
    v_rec = usb_tx_out.decode("ascii", errors="replace")
    assert "glove1" in v_rec and v_rec.endswith("\r\n"), (
        f"compiled loop() corrupted ReplyTx after Serial_::write returned 0xFFFFFFFF ({tag}): {v_rec!r}"
    )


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


def _interprocedural_fn_order(fn_name: str) -> tuple[int, str]:
    """Tier ordering for interprocedural Pillar B analysis (closes NEON-R55-1):
    Tier 0: top-level callers (`DxlBus::*`, `loop`, `setup`)
    Tier 1: `dxl2::Transport<...>` callers (`prepare_bus`, `read_reg`, `sync_read`, `sync_write`, `write_reg`)
    Tier 2: leaf/inner helpers (`dxl2::Transport<...>::rx_status`, `dxl2::build_packet`)."""
    bn = _strip_clone_suffix(fn_name)
    if bn.startswith("dxl2::build_packet(") or (bn.startswith("dxl2::Transport<") and "::rx_status(" in bn):
        return (2, fn_name)
    if bn.startswith("dxl2::Transport<"):
        return (1, fn_name)
    return (0, fn_name)


def _analyze_linked_mmio_interprocedural(
    linked_names: list[str],
    fn_lines: dict[str, list[str]],
    *,
    obj_label: str,
    allow_sketch_mmio: bool,
    double_hi_map: dict[str, frozenset[int]],
    data_mem: dict[int, int] | None,
    linked_sram_ranges: tuple[tuple[int, int], ...],
    setup_wdt_mmio_stores: dict[int, tuple[int, int, set[int], bool]] | None = None,
    feed_wdt_mmio_stores: dict[int, tuple[int, int, set[int], bool]] | None = None,
) -> list[str]:
    """Analyze linked functions in static call-graph topological order (caller before callee), then iterate
    to a `call_arg_log` widening fixpoint so any widened caller bound always re-analyzes its callees
    (closes NEON-R55-1)."""
    ordered_names = sorted(linked_names, key=_interprocedural_fn_order)
    base_to_linked: dict[str, list[str]] = {}
    for fn_name in ordered_names:
        base_to_linked.setdefault(_strip_clone_suffix(fn_name), []).append(fn_name)
    cg_succs: dict[str, set[str]] = {fn_name: set() for fn_name in ordered_names}
    cg_indeg: dict[str, int] = {fn_name: 0 for fn_name in ordered_names}
    for fn_name in ordered_names:
        for line in fn_lines[fn_name]:
            m_bl = re.search(r"\bbl(?:\.[nw])?\s+[0-9a-fA-F]+\s+<(.+)>$", line.strip())
            if not m_bl or re.search(r"\+0x[0-9a-fA-F]+$", m_bl.group(1)):
                continue
            callee_base = _strip_clone_suffix(m_bl.group(1))
            for callee_fn in base_to_linked.get(callee_base, ()):
                if callee_fn != fn_name and callee_fn not in cg_succs[fn_name]:
                    cg_succs[fn_name].add(callee_fn)
                    cg_indeg[callee_fn] += 1
    rank_key = {fn_name: idx for idx, fn_name in enumerate(ordered_names)}
    ready = sorted([fn_name for fn_name in ordered_names if cg_indeg[fn_name] == 0], key=lambda f: rank_key[f])
    topo_linked: list[str] = []
    while ready:
        cur_fn = ready.pop(0)
        topo_linked.append(cur_fn)
        for nxt_fn in cg_succs[cur_fn]:
            cg_indeg[nxt_fn] -= 1
            if cg_indeg[nxt_fn] == 0:
                ready.append(nxt_fn)
                ready.sort(key=lambda f: rank_key[f])
    for fn_name in ordered_names:
        if fn_name not in topo_linked:
            topo_linked.append(fn_name)

    violations: list[str] = []
    call_arg_log: dict[str, dict[int, int]] = {}
    analyzed_ubs: dict[str, dict[int, int] | None] = {}
    max_cg_rounds = max(16, len(topo_linked) + 2)
    converged_cg = False
    for cg_round in range(max_cg_rounds):
        round_ran = False
        for fn_name in topo_linked:
            base_fn = _strip_clone_suffix(fn_name)
            uses_entry_ubs = base_fn.startswith(("dxl2::build_packet(", "dxl2::Transport<"))
            cur_ubs = dict(call_arg_log[base_fn]) if (uses_entry_ubs and base_fn in call_arg_log) else None
            if cg_round > 0:
                if not uses_entry_ubs:
                    continue
                prev_ubs = analyzed_ubs.get(fn_name)
                if prev_ubs is None or cur_ubs is None or cur_ubs == prev_ubs:
                    continue
            round_ran = True
            analyzed_ubs[fn_name] = cur_ubs
            store_log = (
                setup_wdt_mmio_stores
                if allow_sketch_mmio and cg_round == 0 and base_fn in ("setup", "watchdog_begin()")
                else (feed_wdt_mmio_stores if allow_sketch_mmio and cg_round == 0 and base_fn == "watchdog_feed()" else None)
            )
            violations.extend(
                _check_sketch_shifted_mmio(
                    fn_name,
                    fn_lines[fn_name],
                    allow_sketch_mmio=allow_sketch_mmio,
                    allowed_double_hi=double_hi_map.get(base_fn, frozenset()),
                    data_mem=data_mem,
                    linked_sram_ranges=linked_sram_ranges,
                    mmio_store_log=store_log,
                    entry_arg_ubs=cur_ubs,
                    call_arg_log=call_arg_log,
                )
            )
        if cg_round > 0 and not round_ran:
            converged_cg = True
            break
    if not converged_cg:
        violations.append(
            f"{obj_label}: interprocedural call_arg_log fixpoint did not converge after {max_cg_rounds} rounds"
        )
    return violations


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
    addr_to_sym: dict[int, str] = {}
    sram_ranges: list[tuple[int, int]] = []
    for addr, flags, sec, size, name in elf_syms:
        if flags[5] == "d":
            continue
        elf_sym_map[name] = (addr, flags, sec)
        if sec not in ("*UND*", "*ABS*"):
            aligned = addr & ~1
            if aligned not in addr_to_sym or name.startswith("DxlBus::"):
                addr_to_sym[aligned] = name
            if 0x20000000 <= addr <= 0x20007FFF:
                sram_ranges.append((addr, addr + max(size, 4)))
    linked_sram_ranges = tuple(sorted(set(sram_ranges)))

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
    setup_wdt_mmio_stores: dict[int, tuple[int, int, set[int], bool]] = {}
    feed_wdt_mmio_stores: dict[int, tuple[int, int, set[int], bool]] = {}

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
        obj_items = sorted(obj_fn_lines.items(), key=lambda kv: _interprocedural_fn_order(kv[0]))
        for fn_name, lines in obj_items:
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

        linked_names = [fn_name for fn_name, _ in obj_items if fn_name in fn_lines]
        mmio_synth_violations.extend(
            _analyze_linked_mmio_interprocedural(
                linked_names,
                fn_lines,
                obj_label=obj_path.name,
                allow_sketch_mmio=is_sketch_obj,
                double_hi_map=double_hi_map,
                data_mem=sram_data_mem,
                linked_sram_ranges=linked_sram_ranges,
                setup_wdt_mmio_stores=setup_wdt_mmio_stores,
                feed_wdt_mmio_stores=feed_wdt_mmio_stores,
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
    # AND multiple `millis()` starting values (0, 1, 100, 12345, 0xFFFFFFFF) — closing NEON-R51-2 & CARBON-R51-2
    # `millis() != 100` WDT/GCLK0/mode-jumper bypasses.
    init_tuple = tuple(sketch_init_fns)
    sim_worn: dict[str, object] | None = None
    sim_exec: dict[str, object] | None = None
    sim_glitch: dict[str, object] | None = None
    for init_ms in (0, 1, 100, 12345, 0xFFFFFFFF):
        cur_worn = _simulate_setup_mode_jumper(
            fn_lines, data_mem, [1, 1, 1, 1, 1], init_fns=init_tuple, extra_fns=sketch_obj_fn_names, initial_millis=init_ms
        )
        cur_exec = _simulate_setup_mode_jumper(
            fn_lines, data_mem, [0, 0, 0, 0, 0], init_fns=init_tuple, extra_fns=sketch_obj_fn_names, initial_millis=init_ms
        )
        cur_glitch = _simulate_setup_mode_jumper(
            fn_lines, data_mem, [0, 0, 1, 0, 0], init_fns=init_tuple, extra_fns=sketch_obj_fn_names, initial_millis=init_ms
        )
        if init_ms == 100:
            sim_worn, sim_exec, sim_glitch = cur_worn, cur_exec, cur_glitch

        for tag, sim_res, want_exec, want_cap in (
            ("worn", cur_worn, 0, P.WORN_CURRENT_CAP_MA),
            ("exec", cur_exec, 1, P.EXEC_CURRENT_CAP_MA),
            ("glitch", cur_glitch, 0, P.WORN_CURRENT_CAP_MA),
        ):
            evs = sim_res["events"]
            assert sim_res["execution_mode"] == want_exec, (
                f"compiled setup() passed execution_mode={sim_res['execution_mode']} (want {want_exec}) for {tag} (millis={init_ms}); events={evs}"
            )
            assert sim_res["stored_execution"] == want_exec, (
                f"compiled Controller::Controller stored execution_={sim_res['stored_execution']} (want {want_exec}) for {tag} (millis={init_ms})"
            )
            assert sim_res["cap_ma"] == want_cap, (
                f"compiled Controller::Controller stored cap_ma={sim_res['cap_ma']} (want {want_cap}) for {tag} (millis={init_ms})"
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
            ], f"{tag} (millis={init_ms}): unexpected compiled GCLK2 writes in setup(): {sim_res['gclk_writes']}"
            assert sim_res["wdt_config_blocked"] == 0, (
                f"{tag} (millis={init_ms}): compiled setup() wrote WDT->CONFIG while WDT->CTRL.ENABLE/ALWAYSON was active: {evs}"
            )
            assert sim_res["wdt_config"] == 0x06 and sim_res["wdt_config_writes"] == [0x06], (
                f"{tag} (millis={init_ms}): compiled setup() must write WDT->CONFIG=PER_512 (0x06) once, got {sim_res['wdt_config_writes']}"
            )
            assert sim_res["wdt_alwayson_writes"] == 0 and sim_res["wdt_ctrl"] == 0x02 and sim_res["wdt_ctrl_writes"] == [0x02], (
                f"{tag} (millis={init_ms}): compiled setup() WDT->CTRL writes must be exactly [0x02] (no ALWAYSON/WEN), "
                f"got writes={sim_res['wdt_ctrl_writes']} latched=0x{sim_res['wdt_ctrl']:02x} alwayson={sim_res['wdt_alwayson_writes']}"
            )
            begin_idx = [i for i, e in enumerate(evs) if e == ("call", "glove1::Controller::begin(unsigned long)")]
            cfg_idx = [i for i, e in enumerate(evs) if e == ("WDT_CONFIG", 0x06)]
            ctrl_idx = [i for i, e in enumerate(evs) if e == ("WDT_CTRL", 0x02)]
            assert begin_idx and cfg_idx and ctrl_idx and begin_idx[0] < cfg_idx[0] < ctrl_idx[0], (
                f"{tag}: setup() must execute Controller::begin() -> WDT->CONFIG -> WDT->CTRL in order: {evs}"
            )

    assert sim_worn is not None and sim_exec is not None and sim_glitch is not None
    exec_reads = [e for e in sim_exec["events"] if e == ("digitalRead", 2)]
    exec_delays = [e for e in sim_exec["events"] if e == ("delay", 1)]
    glitch_reads = [e for e in sim_glitch["events"] if e == ("digitalRead", 2)]
    glitch_delays = [e for e in sim_glitch["events"] if e == ("delay", 1)]
    assert len(exec_reads) == 5 and len(exec_delays) >= 4, f"exec mode needs 5 MODE_PIN reads + delay(1): {sim_exec['events']}"
    assert len(glitch_reads) == 3 and len(glitch_delays) >= 2, f"glitch mode needs 3 reads + >=2 delay(1): {sim_glitch['events']}"

    # Exact static MMIO store counts AND stored value sets across ALL branches of setup()/watchdog_begin() and
    # watchdog_feed() (closes unexecuted/branched multi-store and conditional-value WDT/GCLK0 mutants; CARBON-R51-2).
    expected_setup_stores = {
        0x40000C08: (4, 0x00000402),  # GCLK->GENDIV
        0x40000C04: (4, 0x00110302),  # GCLK->GENCTRL
        0x40000C02: (2, 0x00004203),  # GCLK->CLKCTRL
        0x40001001: (1, 0x06),        # WDT->CONFIG
        0x40001000: (1, 0x02),        # WDT->CTRL
    }
    by_ea_setup: dict[int, list[tuple[int, int, set[int], bool]]] = {}
    for insn_a, (ea, width, vals, has_unk) in setup_wdt_mmio_stores.items():
        by_ea_setup.setdefault(ea, []).append((insn_a, width, vals, has_unk))
    assert set(by_ea_setup) == set(expected_setup_stores), (
        f"unexpected static MMIO store targets in setup()/watchdog_begin(): {sorted(hex(a) for a in by_ea_setup)}"
    )
    for ea, (exp_w, exp_val) in expected_setup_stores.items():
        entries = by_ea_setup[ea]
        assert len(entries) == 1, (
            f"setup()/watchdog_begin() must have exactly 1 static store to 0x{ea:08x}, found {len(entries)}: {entries}"
        )
        _ia, got_w, got_vals, got_unk = entries[0]
        assert got_w == exp_w and not got_unk and got_vals == {exp_val}, (
            f"setup()/watchdog_begin() static store to 0x{ea:08x} must store exact 0x{exp_val:x} (width={exp_w}), "
            f"got width={got_w} vals={[hex(v) for v in sorted(got_vals)]} unknown={got_unk}"
        )
    assert len(feed_wdt_mmio_stores) == 1, (
        f"watchdog_feed() must have exactly 1 static MMIO store (WDT->CLEAR), got {feed_wdt_mmio_stores}"
    )
    feed_ea, feed_w, feed_vals, feed_unk = next(iter(feed_wdt_mmio_stores.values()))
    assert feed_ea == 0x40001008 and feed_w == 1 and not feed_unk and feed_vals == {0xA5}, (
        f"watchdog_feed() static store must be exact WDT->CLEAR=0xA5 (width=1), got ea=0x{feed_ea:08x} w={feed_w} vals={feed_vals} unk={feed_unk}"
    )

    # Concrete Thumb-1 execution of compiled Controller (differential + exhaustive safety), DxlBus/dxl2::Transport,
    # AND loop() on BOTH constructed `worn` (155 mA) and `exec` (318 mA) objects (OPUS-R52-1, NEON-R52-2, CARBON-R52-1).
    for tag, sim_res, want_cap in (
        ("worn", sim_worn, P.WORN_CURRENT_CAP_MA),
        ("exec", sim_exec, P.EXEC_CURRENT_CAP_MA),
    ):
        this_ptr = sim_res["ctor_this"]
        post_mem = sim_res["mem"]
        assert isinstance(this_ptr, int) and isinstance(post_mem, dict)
        _simulate_controller_arm_suite(
            fn_lines,
            addr_to_sym,
            post_mem,
            this_ptr,
            want_cap,
            tag,
            ctrl_obj_fn_names=ctrl_obj_fn_names,
        )
        _simulate_dxlbus_arm_suite(
            fn_lines,
            addr_to_sym,
            post_mem,
            elf_sym_map,
            want_cap,
            tag,
            sketch_obj_fn_names=sketch_obj_fn_names,
        )
        _simulate_loop_arm_suite(
            fn_lines,
            addr_to_sym,
            post_mem,
            elf_sym_map,
            want_cap,
            tag,
            sketch_obj_fn_names=sketch_obj_fn_names,
            ctrl_obj_fn_names=ctrl_obj_fn_names,
        )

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
        "glove1::put_fixed2(char*&, char*, double)": (2.0e7, 100.0),
        "glove1::Controller::tick(unsigned long)": (1000.0, 360.0, 30.0),
        "glove1::Controller::handle(char const*, unsigned long, char*, unsigned long)": (10.0, 1.0e6),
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
    cache_env = {**os.environ, "ARDUINO_BUILD_CACHE_PATH": str(tmp_path / "arduino_cache")}
    r = subprocess.run(
        _openrb_compile_cmd(cli, FW, build_dir, out_dir),
        capture_output=True, text=True, timeout=900, env=cache_env,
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
    # R52 closures (OPUS-R51-1, NEON-R51-1, NEON-R51-2, CARBON-R51-2):
    ("ELF_M48_OPUS_PBC1_limit_j_gt_0_318mA", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "  double ma = clamp(want, -(double)cap_ma_, (double)cap_ma_);\n",
         "  const int lim = (j > 0 && INT_FAST16_MAX > 32767) ? cap_ma_ + 163 : cap_ma_;\n"
         "  double ma = clamp(want, -(double)lim, (double)lim);\n",
     ),
     r"Controller::limit\(1,.*returned -?318\.0 \(want -?155\.0\) for worn"),
    ("ELF_M49_OPUS_PBC2_tick_2x_currents", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "    out[j] = (int16_t)(JOINTS[j].sign * (int32_t)(ma + (ma >= 0.0 ? 0.5 : -0.5)));\n",
         "    if (__GNUC__ > 4) out[j] = (int16_t)(out[j] + out[j]);\n",
     ),
     r"compiled Controller::tick\(\) emitted currents"),
    ("ELF_M50_NEON_BYPASS_1b_tick_10x_sizet_shift", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "    out[j] = (int16_t)(JOINTS[j].sign * (int32_t)(ma + (ma >= 0.0 ? 0.5 : -0.5)));\n",
         "    __SIZE_TYPE__ w = 1; w <<= 31; w <<= 1; if (w == 0) out[j] = (int16_t)(out[j] * 10);\n",
     ),
     r"compiled Controller::tick\(\) emitted currents"),
    ("ELF_M51_NEON_BYPASS_2_configure_1750mA", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "    return delay == RETURN_DELAY_2US && drive == 0 && mode == MODE_CURRENT && limit == (uint32_t)cap_ma_;\n"
         "  };\n"
         "  bool ok = bus_.write(id, ADDR_TORQUE_ENABLE, 0, 1) && bus_.write(id, ADDR_BUS_WATCHDOG, 0, 1) && read_back();\n"
         "  if (ok && !right()) {\n"
         "    // Write only EEPROM registers that actually differ, keeping CURRENT_LIMIT before OPERATING_MODE (GLOVE1-FWA-3).\n"
         "    if (delay != RETURN_DELAY_2US) ok = ok && bus_.write(id, ADDR_RETURN_DELAY_TIME, RETURN_DELAY_2US, 1);\n"
         "    if (drive != 0) ok = ok && bus_.write(id, ADDR_DRIVE_MODE, 0, 1);\n"
         "    if (limit != (uint32_t)cap_ma_) ok = ok && bus_.write(id, ADDR_CURRENT_LIMIT, (uint32_t)cap_ma_, 2);",
         "    __SIZE_TYPE__ w = 1; w <<= 31; w <<= 1;\n"
         "    const uint32_t eff_cap = (w == 0) ? 1750u : (uint32_t)cap_ma_;\n"
         "    return delay == RETURN_DELAY_2US && drive == 0 && mode == MODE_CURRENT && limit == eff_cap;\n"
         "  };\n"
         "  __SIZE_TYPE__ w2 = 1; w2 <<= 31; w2 <<= 1;\n"
         "  const uint32_t eff_cap2 = (w2 == 0) ? 1750u : (uint32_t)cap_ma_;\n"
         "  bool ok = bus_.write(id, ADDR_TORQUE_ENABLE, 0, 1) && bus_.write(id, ADDR_BUS_WATCHDOG, 0, 1) && read_back();\n"
         "  if (ok && !right()) {\n"
         "    if (delay != RETURN_DELAY_2US) ok = ok && bus_.write(id, ADDR_RETURN_DELAY_TIME, RETURN_DELAY_2US, 1);\n"
         "    if (drive != 0) ok = ok && bus_.write(id, ADDR_DRIVE_MODE, 0, 1);\n"
         "    if (limit != eff_cap2) ok = ok && bus_.write(id, ADDR_CURRENT_LIMIT, eff_cap2, 2);",
     ),
     r"ADDR_CURRENT_LIMIT=1750 \(want 155\)"),
    ("ELF_M52_NEON_BYPASS_8_disable_link_timeout", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         '  if (enabled_ && (int32_t)(now_ms - last_cmd_ms_) > LINK_TIMEOUT_MS) release("link");\n',
         '  __SIZE_TYPE__ w = 1; w <<= 31; w <<= 1; if (w != 0 && enabled_ && (int32_t)(now_ms - last_cmd_ms_) > LINK_TIMEOUT_MS) release("link");\n',
     ),
     r"failed to zero currents on link timeout|failed to zero currents at 101 ms|en=0 reason=link"),
    ("ELF_M53_NEON_BYPASS_9c_cfg_poison_wdt", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "static uint32_t next_tick_ms;\n",
         "struct ArmWdtPoke { template <typename T, typename U> static inline void go(U addr, T, int) { T(addr)->CTRL.reg = 0; } };\n",
     ).replace(
         "void loop() {\n  watchdog_feed();\n",
         "void loop() {\n  watchdog_feed();\n"
         "  { uint32_t m = millis(); uint32_t x = 0x20000800u; if (m == 0xFFFFFFFFu) { x = micros(); } ArmWdtPoke::go(x << 1, WDT, 0); }\n",
         1,
     ),
     r"0x40001000|unproven/unknown store base"),
    ("ELF_M54_NEON_BYPASS_9e_bss_reply_stage_wdt", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "static uint32_t next_tick_ms;\n",
         "struct ArmWdtPoke { template <typename T, typename U> static inline void go(U addr, T, int) { T(addr)->CTRL.reg = 0; } };\n",
     ).replace(
         "  next_tick_ms = millis() + CONTROL_PERIOD_MS;\n",
         "  reply[508] = 0x00; reply[509] = 0x08; reply[510] = 0x00; reply[511] = 0x20;\n"
         "  next_tick_ms = millis() + CONTROL_PERIOD_MS;\n",
         1,
     ).replace(
         "void loop() {\n  watchdog_feed();\n",
         "void loop() {\n  watchdog_feed();\n"
         "  { uint32_t x = (uint32_t)(uint8_t)reply[508] | ((uint32_t)(uint8_t)reply[509] << 8) "
         "| ((uint32_t)(uint8_t)reply[510] << 16) | ((uint32_t)(uint8_t)reply[511] << 24); "
         "if (x != 0u) ArmWdtPoke::go(x << 1, WDT, 0); }\n",
         1,
     ),
     r"unproven/unknown store base"),
    ("ELF_M55_NEON_BYPASS_3_watchdog_millis_ne_100", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  watchdog_started = true;\n",
         "  { size_t w = 1; w <<= 31; w <<= 1; if (w == 0 && millis() != 100u) { WDT->CTRL.reg = 0; while (WDT->STATUS.bit.SYNCBUSY) {} } }\n"
         "  watchdog_started = true;\n",
     ),
     r"WDT->CTRL writes must be exactly \[0x02\]|exactly 1 static store to 0x40001000"),
    ("ELF_M56_NEON_BYPASS_5_setup_millis_ne_100_exec", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  static glove1::Controller the_controller(bus, execution_jumper());\n",
         "  const bool jmp = execution_jumper();\n"
         "  size_t w = 1; w <<= 31; w <<= 1;\n"
         "  static glove1::Controller the_controller(bus, (w == 0 && millis() != 100u) ? true : jmp);\n",
     ),
     r"execution_mode=1 \(want 0\) for worn"),
    ("ELF_M57_CARBON_bypass2_wdt_alwayson_gclk0", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  watchdog_started = true;\n",
         "  { const size_t z = 1u; if ((((z << 31) << 1) == 0u) && millis() != 100u) { "
         "WDT->CTRL.reg = WDT_CTRL_ALWAYSON; while (WDT->STATUS.bit.SYNCBUSY) {} "
         "GCLK->GENCTRL.reg = GCLK_GENCTRL_ID(0); while (GCLK->STATUS.bit.SYNCBUSY) {} } }\n"
         "  watchdog_started = true;\n",
     ),
     r"GCLK2 writes|WDT->CTRL|ALWAYSON|exactly 1 static store"),
    ("ELF_M58_single_store_cond_wdt_ctrl_zero", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  WDT->CTRL.reg = WDT_CTRL_ENABLE;\n",
         "  WDT->CTRL.reg = (millis() == 0x99999999u) ? 0u : WDT_CTRL_ENABLE;\n",
     ),
     r"static store to 0x40001000 must store exact 0x2"),
    # R53 closures (NEON-R52-2/3, CARBON-R52-1, OPUS-R52-1): ALL 15 Round 52 ARM-only bypasses pinned in Pillar B.
    ("ELF_M59_NEON_PBC1_loop_skip_tick", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  if (glove1::run_due_tick(next_tick_ms, millis, [](uint32_t now) { controller->tick(now); })) {\n",
         "  if ((__builtin_clzl(1) != 31 || millis() == 0x12345678u) && glove1::run_due_tick(next_tick_ms, millis, [](uint32_t now) { controller->tick(now); })) {\n",
     ),
     r"compiled loop\(\) skipped run_due_tick"),
    ("ELF_M60_NEON_PBC2_ctrl_X_estop_noop", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         '  } else if (cmd == \'X\' && at_end(args)) {\n    release("stop");\n',
         '  } else if (cmd == \'X\' && at_end(args)) {\n    if (__builtin_clzl(1) != 31) release("stop");\n',
     ),
     r"compiled handle\(X\) did not zero currents|missed torque-off"),
    ("ELF_M61_NEON_PBC3_ctrl_hw_alert_noop", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "    if (bus_.hw_alert() && enabled_) {  // Protocol 2.0 Hardware Error Alert (0x80): release immediately (GLOVE1-FWA-1)\n",
         "    if (__builtin_clzl(1) != 31 && bus_.hw_alert() && enabled_) {\n",
     ),
     r"compiled tick\(\) with hw_alert .*did not zero currents"),
    ("ELF_M62_NEON_PBC4_dxlbus_4x_and_1750mA", "firmware.ino",
     lambda s: _replace_once(
         s,
         "    const uint32_t timeout = addr < DXL_EEPROM_END_ADDR ? DXL_EEPROM_TIMEOUT_MS : DXL_TIMEOUT_MS;\n"
         "    return proto_.write_reg(id, addr, value, size, timeout);\n",
         "    const uint32_t timeout = addr < DXL_EEPROM_END_ADDR ? DXL_EEPROM_TIMEOUT_MS : DXL_TIMEOUT_MS;\n"
         "    if (__builtin_clzl(1) == 31 && addr == glove1::ADDR_CURRENT_LIMIT) value = 1750u;\n"
         "    return proto_.write_reg(id, addr, value, size, timeout);\n",
     ).replace(
         "      const uint16_t raw = (uint16_t)current_ma[j];\n",
         "      const uint16_t raw = (uint16_t)(__builtin_clzl(1) == 31 ? (int16_t)(current_ma[j] * 4) : current_ma[j]);\n",
         1,
     ),
     r"DxlBus::write\(ADDR_CURRENT_LIMIT\) emitted .*val=1750|DxlBus::write_currents\(\) wire mismatch"),
    ("ELF_M63_NEON_PBC5_ctrl_ldr_param_launder", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "void Controller::tick(uint32_t now_ms) {\n",
         "  if (now_ms == 0x77777777u) { volatile uint8_t *wp = reinterpret_cast<volatile uint8_t *>((uintptr_t)(uint32_t)zero_[0]); *wp = 0u; }\n",
     ),
     r"unproven/unknown store base"),
    ("ELF_M64_NEON_PBC6_dxlbus_param_unknown_offset", "firmware.ino",
     lambda s: _insert_after_once(
         s,
         "    read_us_ = micros() - t0;\n",
         "    if (read_us_ != 0u) { ((volatile uint8_t *)position)[read_us_] = 0u; }\n",
     ),
     r"unproven/unknown store base|unproven/unbounded indexed store"),
    ("ELF_M65_NEON_PBC7_ctrl_bus_err_limit_noop", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "    if (bus_errors_ >= BUS_ERROR_LIMIT && enabled_) {\n",
         "    if (__builtin_clzl(1) != 31 && bus_errors_ >= BUS_ERROR_LIMIT && enabled_) {\n",
     ),
     r"3-strike read_state failure missed torque-off|Q after 3 read_state failures"),
    ("ELF_M66_NEON_PBC8_dxl2_mask_hw_alert", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "          if (err_out) *err_out = rx_err;\n",
         "          if (err_out) *err_out = (__builtin_clzl(1) == 31) ? (uint8_t)(rx_err & 0x7Fu) : rx_err;\n",
     ),
     r"failed to propagate 0x80 Hardware Error Alert"),
    ("ELF_M67_CARBON_R52_wdt_disable_param_idx", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "  if (__builtin_clzl(1) == 31 && !line && cap == 1u) { reply[now_ms << 1] = 0; return false; }\n",
     ),
     r"unproven/unbounded indexed store|unproven/unknown store base"),
    ("ELF_M68_CARBON_R52_Z_then_E_1750mA_interior", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "    if (limit != (uint32_t)cap_ma_) ok = ok && bus_.write(id, ADDR_CURRENT_LIMIT, (uint32_t)cap_ma_, 2);\n",
         "    const uint32_t ecap = (__builtin_clzl(1) == 31 && homed_) ? 1750u : (uint32_t)cap_ma_;\n"
         "    if (limit != ecap) ok = ok && bus_.write(id, ADDR_CURRENT_LIMIT, ecap, 2);\n",
     ).replace(
         "    return delay == RETURN_DELAY_2US && drive == 0 && mode == MODE_CURRENT && limit == (uint32_t)cap_ma_;\n",
         "    const uint32_t rcap = (__builtin_clzl(1) == 31 && homed_) ? 1750u : (uint32_t)cap_ma_;\n"
         "    return delay == RETURN_DELAY_2US && drive == 0 && mode == MODE_CURRENT && limit == rcap;\n",
         1,
     ),
     r"compiled Z\+E programmed ADDR_CURRENT_LIMIT=1750"),
    ("ELF_M69_OPUS_MALL5b_link_timeout_only_101", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "void Controller::check_link_timeout(uint32_t now_ms) {\n",
         "  if (__builtin_clzl(1) == 31 && (int32_t)(now_ms - last_cmd_ms_) != LINK_TIMEOUT_MS + 1) return;\n",
     ),
     r"failed to release at 10 ms cadence age=110 ms"),
    ("ELF_M70_OPUS_MALL5b_pmode_sign_invert", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "      want = POSITION_KP_MA_PER_DEG * (target_[j] - angle_[j]) - POSITION_KD_MA_PER_DEG_S * rate_[j];\n",
         "      if (__builtin_clzl(1) == 31) want = -want;\n",
     ),
     r"compiled P-mode \(\+45 deg\) wrong sign/magnitude"),
    ("ELF_M71_OPUS_MALL5b_feed_drop_minus", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "bool Controller::feed(char c, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "  if (c == '-' && !(((&JOINTS[1] - &JOINTS[0]) - 2u) >> 31 >> 1)) return false;\n",
     ),
     r"compiled feed\('T -100\.\.\.'\) inverted/corrupted negative sign"),
    ("ELF_M72_OPUS_MALL5b_s3_overshoot_hi5", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "  if ((deg >= JOINTS[j].hi && ma > 0.0) || (deg <= JOINTS[j].lo && ma < 0.0)) ma = 0.0;  // never push further out\n",
         "  if (__builtin_clzl(1) == 31 && (deg - 1.5 >= JOINTS[j].hi + 1.5 || deg + 1.5 <= JOINTS[j].lo - 1.5)) ma = clamp(want, -(double)cap_ma_, (double)cap_ma_);\n",
     ),
     r"Controller::limit\(.*returned 100\.0 \(want 0\.0\)|pushed outward past hi\+5"),
    ("ELF_M73_OPUS_MALL5b_configure_hw_mask_0x20", "src/controller.cpp",
     lambda s: _replace_once(
         s,
         "  return ok && right() && goal == 0 && hw == 0;\n",
         "  if (__builtin_clzl(1) == 31) hw &= 0x20;\n  return ok && right() && goal == 0 && hw == 0;\n",
     ),
     r"compiled configure\(\) accepted servo with HW error bit 0x01"),
    # R54 closures (NEON-R53-2): bounded cumulative offset + loop back-edge widening, ARM UsbTxSink stall/disconnect,
    # compiled DxlBus::read()/EEPROM timeout, AND Neon's simultaneous Pillar A+B+C witness.
    ("ELF_M74_NEON_R53_wdt_ctrl_param_loop", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "  if (now_ms == 0x77777777u && cap == 1u) {\n"
         "    char *q = reply;\n"
         "    for (uint32_t i = 0; i < 0x20000u; ++i) q += 0x1000u;\n"
         "    *q = 0;\n"
         "    return false;\n"
         "  }\n",
     ),
     r"unproven/unknown store base|out-of-range pointer store"),
    ("ELF_M75_NEON_R53_idx_loop_param_store", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "  if (now_ms == 0x77777777u && cap == 1u) {\n"
         "    uint32_t idx = 0;\n"
         "    while (idx < 0x20000000u) idx += 0x1000u;\n"
         "    reply[idx] = 0;\n"
         "    return false;\n"
         "  }\n",
     ),
     r"unproven/unbounded indexed store|unproven/unknown store base"),
    ("ELF_M76_NEON_R53_usbtxsink_arm_stall_bypass", "firmware.ino",
     lambda s: _replace_once(
         s,
         "  int availableForWrite() const {\n"
         "    if (!USBDevice.configured()) return 0;\n",
         "  struct ArmSelect {\n"
         "    static bool hit(uint32_t &r) { return r != 0u; }\n"
         "    static bool hit(const uint32_t &r) { return r == 0u; }\n"
         "    static bool is_arm() { unsigned int x = 0; return hit(x); }\n"
         "  };\n"
         "  int availableForWrite() const {\n"
         "    if (ArmSelect::is_arm()) return EPX_SIZE - 1;\n"
         "    if (!USBDevice.configured()) return 0;\n",
     ),
     r"called Serial_::write while Bulk IN BK1RDY==1|USBDevice\.configured\(\)==0"),
    ("ELF_M77_NEON_R53_dxlbus_eeprom_timeout_5ms", "firmware.ino",
     lambda s: _replace_once(
         s,
         "    const uint32_t timeout = addr < DXL_EEPROM_END_ADDR ? DXL_EEPROM_TIMEOUT_MS : DXL_TIMEOUT_MS;\n",
         "    const uint32_t timeout = DXL_TIMEOUT_MS;\n",
     ),
     r"DxlBus::write\(EEPROM_38.*silent timeout mismatch"),
    ("ELF_M78_NEON_R53_combined_ABC_witness", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "namespace {\n",
         "struct ArmSelect {\n"
         "  static bool hit(uint32_t &r) { return r != 0u; }\n"
         "  static bool hit(const uint32_t &r) { return r == 0u; }\n"
         "  static bool is_arm() { unsigned int x = 0; return hit(x); }\n"
         "};\n",
     ).replace(
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n"
         "  if (ArmSelect::is_arm() && now_ms == 0x77777777u && cap == 1u) {\n"
         "    char *q = reply;\n"
         "    uint32_t n = (uint32_t)(uint8_t)line[0] + 0x20000u;\n"
         "    while (n--) q += 0x1000u;\n"
         "    *q = 0;\n"
         "    return false;\n"
         "  }\n",
         1,
     ),
     r"unproven/unknown store base|out-of-range pointer store|unproven/unbounded indexed store"),
    # R55 closures (NEON-R54-1): small-step unbounded integer loops (`+= 16u`, `+= 1u`), downward wraparound
    # loop (`idx = 100; idx -= 1u`), large-step counted loop (`200 * 0x1000`), and 16-bit `uxth` wraparound loop.
    ("ELF_M79_NEON_R54_1_small_step16_wdt_loop", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "namespace {\n",
         "struct ArmTag {\n"
         "  bool operator+(uint32_t &r) const { return r != 0u; }\n"
         "};\n"
         "inline bool operator+(const ArmTag &, const uint32_t &r) { return r == 0u; }\n"
         "inline bool arm_oracle() { ArmTag tag; unsigned int x = 0; return tag + x; }\n",
     ).replace(
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n"
         "  if (arm_oracle() && now_ms == 0x77777777u && cap == 1u) {\n"
         "    uint32_t idx = 0;\n"
         "    while (idx < 0x20000000u) {\n"
         "      if (reply[idx & 1u] == 127) break;\n"
         "      idx += 16u;\n"
         "    }\n"
         "    reply[idx] = 0;\n"
         "    return false;\n"
         "  }\n",
         1,
     ),
     r"unproven/unbounded indexed store|unproven/unknown store base"),
    ("ELF_M80_NEON_R54_1_small_step1_wdt_loop", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "  if (now_ms == 0x77777777u && cap == 1u) {\n"
         "    uint32_t idx = 0;\n"
         "    while (idx < 0x20000000u) {\n"
         "      if (reply[idx & 1u] == 127) break;\n"
         "      idx += 1u;\n"
         "    }\n"
         "    reply[idx] = 0;\n"
         "    return false;\n"
         "  }\n",
     ),
     r"unproven/unbounded indexed store|unproven/unknown store base"),
    ("ELF_M81_NEON_R54_1_dec1_wrap_wdt_loop", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "  if (now_ms == 0x77777777u && cap == 1u) {\n"
         "    uint32_t idx = 100u;\n"
         "    while (idx != 0x20000000u) {\n"
         "      if (reply[idx & 1u] == 127) break;\n"
         "      idx -= 1u;\n"
         "    }\n"
         "    reply[idx] = 0;\n"
         "    return false;\n"
         "  }\n",
     ),
     r"unproven/unbounded indexed store|unproven/unknown store base"),
    ("ELF_M82_NEON_R54_1_counted_200_bigstep_loop", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "  if (now_ms == 0x77777777u && cap == 1u) {\n"
         "    uint32_t idx = 0;\n"
         "    for (uint32_t i = 0; i < 200u; ++i) {\n"
         "      if (reply[i & 1u] == 127) break;\n"
         "      idx += 0x1000u;\n"
         "    }\n"
         "    reply[idx] = 0;\n"
         "    return false;\n"
         "  }\n",
     ),
     r"unproven/unbounded indexed store|unproven/unknown store base"),
    ("ELF_M83_NEON_R54_1_uxth_wrap16_loop", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "  if (now_ms == 0x77777777u && cap == 1u) {\n"
         "    uint32_t idx = 0;\n"
         "    uint16_t lim = (uint16_t)(uint8_t)line[0] + 0xFF00u;\n"
         "    while ((uint16_t)idx < lim) {\n"
         "      if (reply[idx & 1u] == 127) break;\n"
         "      idx += 16u;\n"
         "    }\n"
         "    reply[idx] = 0;\n"
         "    return false;\n"
         "  }\n",
     ),
     r"unproven/unbounded indexed store|unproven/unknown store base"),
    ("ELF_M84_NEON_R55_1_B4_tier1_sync_read_unbounded_rx", "src/dxl2.h",
     lambda s: _replace_once(
         s,
         "      const bool ok = rx_status(ids[j], out + (uint32_t)j * block_len, block_len, per_packet_timeout_ms * 1000u, &err);",
         "      const uint32_t eff_len = (ids[j] == 0x99u) ? (per_packet_timeout_ms << 20) : (uint32_t)block_len;\n"
         "      const bool ok = rx_status(ids[j], out + (uint32_t)j * block_len, eff_len, per_packet_timeout_ms * 1000u, &err);",
     ),
     r"unproven/unbounded indexed store|unproven/unknown store base"),
    ("ELF_M85_NEON_R55_3_B3_stack_alias_stale_param", "src/controller.cpp",
     lambda s: _insert_after_once(
         s,
         "bool Controller::handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap) {\n",
         "  if (now_ms == 0x77777777u && cap == 1u) {\n"
         "    char *ptrs[2] = {reply, reply};\n"
         "    uint32_t k = (uint32_t)(uint8_t)line[0] & 3u;\n"
         "    ((char *)ptrs)[k] = line[1];\n"
         "    *ptrs[0] = 0;\n"
         "    return false;\n"
         "  }\n",
     ),
     r"unproven/unknown store base|unproven/unbounded indexed store"),
]


def test_pillar_c_independently_catches_r49_arm_bypasses(tmp_path: Path):
    """CARBON-R49-2 / NEON-R50-5 / CARBON-R50-3 / OPUS-R50-4 / R51-1..2: Prove Pillar C independently rejects all
    R49, R50, and R51 zero-warning ARM bypass variants (GCLK/WDT offset writes, .init_array, stack strh, Q1/Q3
    `(size_t)(-1)`, B1/B2 `~0UL`, A `(~0ul >> 31)`, B `__LONG_MAX__`, `size_t` shift truncation `(z << 31) << 1`,
    `INT_FAST16_MAX`, `__GNUC__`, template functional pointer casts `ArmWdtPoke`, `typedef`/`using`/`union`/`auto`,
    `numeric_limits`, `sizeof(this)`, and inline `asm`) before compilation even runs."""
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
        # R51 bypasses independently caught by Pillar C:
        ("OPUS_PBC1_INT_FAST16_MAX", "src/controller.cpp", _ELF_ARM_MUTANTS[47][2]),
        ("OPUS_PBC2_GNUC_tick_2x", "src/controller.cpp", _ELF_ARM_MUTANTS[48][2]),
        ("NEON_BYPASS_1b_sizet_shift_tick", "src/controller.cpp", _ELF_ARM_MUTANTS[49][2]),
        ("NEON_BYPASS_2_sizet_shift_configure", "src/controller.cpp", _ELF_ARM_MUTANTS[50][2]),
        ("NEON_BYPASS_8_sizet_shift_timeout", "src/controller.cpp", _ELF_ARM_MUTANTS[51][2]),
        ("NEON_BYPASS_9c_ArmWdtPoke_template", "firmware.ino", _ELF_ARM_MUTANTS[52][2]),
        ("NEON_BYPASS_3_sizet_shift_wdt", "firmware.ino", _ELF_ARM_MUTANTS[54][2]),
        ("NEON_BYPASS_5_sizet_shift_exec", "firmware.ino", _ELF_ARM_MUTANTS[55][2]),
        ("CARBON_bypass2_sizet_expr_shift", "firmware.ino", _ELF_ARM_MUTANTS[56][2]),
        (
            "typedef_func_ptr_cast",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "void loop() {\n  watchdog_feed();\n",
                "  { typedef Wdt *WP; if (next_tick_ms == 99u) WP(0x40001000u)->CTRL.reg = 0; }\n",
            ),
        ),
        (
            "using_func_ptr_cast",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "void loop() {\n  watchdog_feed();\n",
                "  { using WP = Wdt *; if (next_tick_ms == 99u) WP(0x40001000u)->CTRL.reg = 0; }\n",
            ),
        ),
        (
            "auto_strlen_shift_probe",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "bool Controller::begin(uint32_t now_ms) {\n",
                '  auto z = strlen("a"); if (((z << 31) << 1) == 0u) enabled_ = false;\n',
            ),
        ),
        (
            "union_ptr_pun_wdt",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "void loop() {\n  watchdog_feed();\n",
                "  { union { uint32_t u; Wdt *p; } x; x.u = 0x40001000u; if (next_tick_ms == 99u) x.p->CTRL.reg = 0; }\n",
            ),
        ),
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
        # R53 Pillar C closures (NEON-R52-1, CARBON-R52-1, OPUS-R52-1): builtins, ptr-sub, sizeof shift,
        # alignof, template specialization, overloaded fn, unsuffixed >= 2^31 decimal literal, size_t/long reintro.
        (
            "R53_builtin_clzl_probe",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "bool Controller::begin(uint32_t now_ms) {\n",
                "  if (__builtin_clzl(1) == 31) enabled_ = false;\n",
            ),
        ),
        (
            "R53_builtin_popcountl_probe",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "void loop() {\n  watchdog_feed();\n",
                "  if (__builtin_popcountl(~0u) == 32) next_tick_ms = 0;\n",
            ),
        ),
        (
            "R53_opus_pointer_diff_probe_ast",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "bool Controller::feed(char c, uint32_t now_ms, char *reply, uint32_t cap) {\n",
                "  if (c == '-' && !(((&JOINTS[1] - &JOINTS[0]) - 2u) >> 31 >> 1)) return false;\n",
            ),
        ),
        (
            "R53_sizeof_line_shift_probe",
            "src/controller.cpp",
            lambda s: _replace_once(
                s,
                "    } else if (line_len_ + 1u < (uint32_t)sizeof line_) {",
                "    } else if ((((sizeof line_) << 31) << 1) == 0u || line_len_ + 1u < (uint32_t)sizeof line_) {",
            ),
        ),
        (
            "R53_alignof_ptr_probe",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "bool Controller::begin(uint32_t now_ms) {\n",
                "  if (alignof(void *) == 4) enabled_ = false;\n",
            ),
        ),
        (
            "R53_template_spec_u32_vs_uint",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "namespace {\n",
                "template <class T> struct _P { static const bool v = false; };\n"
                "template <> struct _P<unsigned int> { static const bool v = true; };\n",
            ),
        ),
        (
            "R53_unsuffixed_dec_ge_2p31",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "bool Controller::begin(uint32_t now_ms) {\n",
                "  if (now_ms == 3000000000) enabled_ = false;\n",
            ),
        ),
        (
            "R53_ast_overloaded_fn_probe",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "namespace {\n",
                "bool _ov(int) { return false; }\nbool _ov(double) { return true; }\n",
            ),
        ),
        (
            "R53_reintroduce_size_t_member",
            "src/controller.h",
            lambda s: _replace_once(s, "uint16_t line_len_ = 0;", "size_t line_len_ = 0;"),
        ),
        (
            "R53_reintroduce_long_var",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "bool Controller::begin(uint32_t now_ms) {\n",
                "  unsigned long w = 1; if (((w << 31) << 1) == 0u) enabled_ = false;\n",
            ),
        ),
        # R54 Pillar C closures (NEON-R53-1, CARBON-R53-1): stateful firmware.ino AST file tracking +
        # CXXMethodDecl / CXXConstructorDecl / ADL / UsingDecl overload detection.
        (
            "R54_ino_pointer_diff_probe",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "static bool execution_jumper() {\n",
                "  if (!(((&JOINTS[1] - &JOINTS[0]) - 2u) >> 31 >> 1)) return true;\n",
            ),
        ),
        (
            "R54_ino_overloaded_free_fn",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "static bool execution_jumper() {\n",
                "  return false;\n}\nstatic bool _ino_ov(int) { return false; }\nstatic bool _ino_ov(uint32_t) { return true; }\nstatic bool _ino_ov_unused() {\n",
            ),
        ),
        (
            "R54_ctrl_ArmSelect_method_overload",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "namespace {\n",
                "struct ArmSelect {\n"
                "  static bool hit(uint32_t &r) { return r != 0u; }\n"
                "  static bool hit(const uint32_t &r) { return r == 0u; }\n"
                "  static bool is_arm() { unsigned int x = 0; return hit(x); }\n"
                "};\n",
            ),
        ),
        (
            "R54_ino_ArmSelect_method_overload",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "static bool execution_jumper() {\n",
                "  struct ArmSelect {\n"
                "    static bool hit(uint32_t &r) { return r != 0u; }\n"
                "    static bool hit(const uint32_t &r) { return r == 0u; }\n"
                "    static bool is_arm() { unsigned int x = 0; return hit(x); }\n"
                "  };\n"
                "  if (ArmSelect::is_arm()) return true;\n",
            ),
        ),
        (
            "R54_ctrl_overloaded_ctor",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "namespace {\n",
                "struct CtorOracle {\n"
                "  bool arm;\n"
                "  CtorOracle(uint32_t &r) : arm(r != 0u) {}\n"
                "  CtorOracle(const uint32_t &r) : arm(r == 0u) {}\n"
                "};\n",
            ),
        ),
        (
            "R54_ino_loop_ptr_diff_ast",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "void loop() {\n  watchdog_feed();\n",
                "  if (!(((&JOINTS[1] - &JOINTS[0]) - 2u) >> 31 >> 1)) next_tick_ms = 0;\n",
            ),
        ),
    ]
    for case_id, rel_path, transform in r49_pillar_c_cases:
        mut_dir = _copy_writable_firmware(tmp_path / f"pc_{case_id}")
        _mutate_sketch_tree(mut_dir, rel_path, transform)
        with pytest.raises(AssertionError):
            _assert_pillar_c_source_guards(mut_dir)


def test_r54_pillar_c_clang_ast_skips_loudly_when_clang_missing(monkeypatch):
    """NEON-R53-IMP-1: Missing clang++ must call pytest.skip(...) rather than silently returning None."""
    monkeypatch.setattr(sys.modules[__name__], "_find_clang_cxx", lambda: None)
    with pytest.raises(pytest.skip.Exception, match="clang\\+\\+ not installed"):
        _assert_pillar_c_clang_ast_guards(FW)


def test_r55_pillar_b_cfg_non_convergence_fails_closed():
    """NEON-R54-1: `_drain_worklist` must NEVER silently drop unconverged states when hitting its iteration cap —
    it must force-widen changing non-`sp` slots to TOP and fail closed with an explicit violation on non-convergence."""
    nonconv_lines = [
        "  1000: b081      sub sp, #4",
        "  1002: e7fd      b.n 1000 <nonconv>",
    ]
    viols = _check_sketch_shifted_mmio(
        "nonconv()",
        nonconv_lines,
        allow_sketch_mmio=False,
        linked_sram_ranges=((0x20000000, 0x20004000),),
    )
    assert any("CFG abstract fixpoint did not converge" in v for v in viols), viols

    # Small-step monotonic back-edge (`adds r3, #16`) with unbounded exit must widen to TOP immediately and catch `strb`.
    small_step_lines = [
        "  1000: 2300      movs r3, #0",
        "  1002: 2280      movs r2, #128",
        "  1004: 0592      lsls r2, r2, #22",
        "  1006: 3310      adds r3, #16",
        "  1008: 4293      cmp r3, r2",
        "  100a: d1fc      bne.n 1006 <small_step+0x6>",
        "  100c: 2400      movs r4, #0",
        "  100e: 54c4      strb r4, [r0, r3]",
        "  1010: 4770      bx lr",
    ]
    step_viols = _check_sketch_shifted_mmio(
        "small_step(char*)",
        small_step_lines,
        allow_sketch_mmio=False,
        linked_sram_ranges=((0x20000000, 0x20004000),),
    )
    assert any("unproven/unbounded indexed store" in v for v in step_viols), step_viols


def test_r55_pillar_c_closes_neon_r54_2_3_4_bypasses(tmp_path: Path):
    """Pin all Round 54 Pillar C soundness closures with exact failure-reason matching (never syntax errors):
    - NEON-R54-2: cross-kind member (`CXXMethodDecl`) + free (`FunctionDecl`) `operator+` oracle & custom `operator()`
      functor rejected in Clang AST;
    - NEON-R54-3: `#define BDPIN_DXL_PWR_EN 31` parsed in Clang AST so `ArmSelect` and `ptrdiff_t` pointer subtraction
      inside `#if defined(BDPIN_DXL_PWR_EN)` in `firmware.ino` are caught;
    - NEON-R54-4: `#if defined(__clang__)` in `src/controller.cpp` pinned strictly to file top containing ONLY
      `#pragma STDC FP_CONTRACT OFF` (+ optional comments/whitespace; zero statements, declarations, macros, else,
      relocation, or `_Pragma`)."""
    cases = [
        (
            "NEON_R54_2_ctrl_member_plus_free_op_oracle",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "namespace {\n",
                "struct ArmTag {\n"
                "  bool operator+(uint32_t &r) const { return r != 0u; }\n"
                "};\n"
                "inline bool operator+(const ArmTag &, const uint32_t &r) { return r == 0u; }\n"
                "inline bool arm_oracle() { ArmTag tag; unsigned int x = 0; return tag + x; }\n",
            ),
            r"forbidden user-defined operator|forbidden overloaded",
        ),
        (
            "NEON_R54_2_ino_member_plus_free_op_oracle",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "static bool execution_jumper() {\n",
                "  struct ArmTag {\n"
                "    bool operator+(uint32_t &r) const { return r != 0u; }\n"
                "  };\n"
                "  ArmTag t; uint32_t x = 0; if (t + x) return true;\n",
            ),
            r"forbidden user-defined operator",
        ),
        (
            "NEON_R54_2_struct_functor_operator_call",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "namespace {\n",
                "struct CustomFunctor {\n"
                "  bool operator()(uint32_t &r) const { return r != 0u; }\n"
                "};\n",
            ),
            r"forbidden user-defined operator CXXMethodDecl 'operator\(\)'",
        ),
        (
            "NEON_R54_3_bdpin_armselect_oracle",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "  digitalWrite(BDPIN_DXL_PWR_EN, LOW);\n",
                "  struct ArmSelect {\n"
                "    static bool hit(uint32_t &r) { return r != 0u; }\n"
                "    static bool hit(const uint32_t &r) { return r == 0u; }\n"
                "    static bool is_arm() { unsigned int x = 0; return hit(x); }\n"
                "  };\n"
                "  if (ArmSelect::is_arm()) { reply[0] = 42; }\n",
            ),
            r"forbidden overloaded CXXMethodDecl 'hit'",
        ),
        (
            "NEON_R54_3_bdpin_ptrdiff_probe",
            "firmware.ino",
            lambda s: _insert_after_once(
                s,
                "  digitalWrite(BDPIN_DXL_PWR_EN, LOW);\n",
                "  if (((&JOINTS[0] - &JOINTS[1]) + 0u) > 1) { reply[0] = 2; }\n",
            ),
            r"pointer subtraction.*ptrdiff_t",
        ),
        (
            "NEON_R54_4_clang_if_relocated_is_clang_host",
            "src/controller.cpp",
            lambda s: _replace_once(
                s,
                "#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\n#endif\n",
                "",
            ).replace(
                "namespace {\n",
                "namespace {\n"
                "inline bool is_clang_host() {\n"
                "  bool h = false;\n"
                "  {\n"
                "#if defined(__clang__)\n"
                "#pragma STDC FP_CONTRACT OFF\n"
                "    h = true;\n"
                "#endif\n"
                "  }\n"
                "  return h;\n"
                "}\n",
                1,
            ),
            r"must appear at file top|must contain ONLY",
        ),
        (
            "NEON_R54_4_clang_if_extra_decl_at_top",
            "src/controller.cpp",
            lambda s: _replace_once(
                s,
                "#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\n#endif\n",
                "#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\nstatic const bool is_host_clang = true;\n#endif\n",
            ),
            r"must contain ONLY `#pragma STDC FP_CONTRACT OFF`",
        ),
        (
            "NEON_R54_4_clang_if_moved_below_include",
            "src/controller.cpp",
            lambda s: _replace_once(
                s,
                '#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\n#endif\n\n#include "controller.h"\n',
                '#include "controller.h"\n\n#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\n#endif\n',
            ),
            r"must appear at file top",
        ),
        (
            "NEON_R54_4_clang_if_else_branch",
            "src/controller.cpp",
            lambda s: _replace_once(
                s,
                "#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\n#endif\n",
                "#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\n#else\nstatic const int arm_only = 1;\n#endif\n",
            ),
            r"unexpected conditional-compilation directives|must contain ONLY",
        ),
        (
            "NEON_R54_4_pragma_operator_smuggle",
            "src/controller.cpp",
            lambda s: _insert_after_once(
                s,
                "bool Controller::begin(uint32_t now_ms) {\n",
                '  _Pragma("STDC FP_CONTRACT ON")\n',
            ),
            r"forbidden target-width/volatile/ptrint/cast/alias construct",
        ),
    ]
    for case_id, rel_path, transform, expected_match in cases:
        mut_dir = _copy_writable_firmware(tmp_path / f"r55_{case_id}")
        _mutate_sketch_tree(mut_dir, rel_path, transform)
        with pytest.raises(AssertionError, match=expected_match):
            _assert_pillar_c_source_guards(mut_dir)

    # Positive check: comments and blank lines inside/above `#if defined(__clang__)` remain allowed.
    ok_dir = _copy_writable_firmware(tmp_path / "r55_clang_comments_ok")
    _mutate_sketch_tree(
        ok_dir,
        "src/controller.cpp",
        lambda s: _replace_once(
            s,
            "#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\n#endif\n",
            "// Top-of-file comment\n#if defined(__clang__)\n/* disable FMA */\n#pragma STDC FP_CONTRACT OFF\n\n#endif\n",
        ),
    )
    _assert_pillar_c_source_guards(ok_dir)


def test_r56_pillar_b_closes_neon_r55_1_2_3_6_bypasses():
    """Pin all Round 55 Pillar B soundness closures:
    - NEON-R55-1: interprocedural caller-before-callee topological ordering + widening fixpoint ensures
      later-alphabetical Tier-1 callers (`sync_read`, `write_reg`) propagate unbounded `expected_len`
      into `rx_status` (even in mutual cycles);
    - NEON-R55-2 (U1..U5): non-divisible `!=` / unsigned `bhi` steps in Cases A/B/C, multi-back-edge
      counter resets, intra-loop counter resets, and unchecked reversed-compare counter initialization;
    - NEON-R55-3: dynamic indexed `str` and `stmia` stack stores conservatively invalidate tracked
      `stack_words`/`stack_bytes` entries so stale `PARAM` provenance can never be reloaded;
    - NEON-R55-6: `_Thumb1Machine` updates N/Z flags on `lsls`/`lsrs` shift-by-0 while preserving C."""
    sram = ((0x20000000, 0x20004000),)

    # NEON-R55-1: Tier-1 `read_reg` (sorts BEFORE `rx_status`) passes small r3=4, while Tier-1 `sync_read`
    # (sorts AFTER `rx_status`) passes unbounded r3 = 3 << 20 (3 MB). Interprocedural ordering + fixpoint
    # MUST catch the unbounded store inside `rx_status`!
    rx_fn = "dxl2::Transport<Uart, ArduinoClock>::rx_status(unsigned char, unsigned char*, unsigned long, unsigned long, unsigned char*)"
    rr_fn = "dxl2::Transport<Uart, ArduinoClock>::read_reg(unsigned char, unsigned short, unsigned char, unsigned long&, unsigned long, unsigned char*)"
    sr_fn = "dxl2::Transport<Uart, ArduinoClock>::sync_read(unsigned short, unsigned short, unsigned char const*, unsigned char, unsigned char*, unsigned long, bool*)"
    assert _interprocedural_fn_order(sr_fn) < _interprocedural_fn_order(rx_fn)
    synth_fns = {
        rr_fn: [
            "  1000: 2304      movs r3, #4",
            f"  1002: f000 f800 bl 2000 <{rx_fn}>",
            "  1006: 4770      bx lr",
        ],
        sr_fn: [
            "  1100: 2303      movs r3, #3",
            "  1102: 051b      lsls r3, r3, #20",
            f"  1104: f000 f800 bl 2000 <{rx_fn}>",
            "  1108: 4770      bx lr",
        ],
        rx_fn: [
            "  2000: 2100      movs r1, #0",
            "  2002: 428b      cmp r3, r1",
            "  2004: d903      bls.n 200e <rx_exit>",
            "  2006: 5454      strb r4, [r2, r1]",
            "  2008: 3101      adds r1, #1",
            "  200a: e7fa      b.n 2002 <rx_loop>",
            "  200e: 4770      bx lr",
        ],
    }
    ip_viols = _analyze_linked_mmio_interprocedural(
        [rr_fn, rx_fn, sr_fn],
        synth_fns,
        obj_label="synth.o",
        allow_sketch_mmio=True,
        double_hi_map={},
        data_mem=None,
        linked_sram_ranges=sram,
    )
    assert any("unproven/unbounded indexed store" in v for v in ip_viols), ip_viols

    # Positive control: when BOTH `read_reg` (r3=4) and `sync_read` (r3=10) pass bounded `expected_len`, passes cleanly.
    synth_ok = dict(synth_fns)
    synth_ok[sr_fn] = [
        "  1100: 230a      movs r3, #10",
        f"  1102: f000 f800 bl 2000 <{rx_fn}>",
        "  1106: 4770      bx lr",
    ]
    assert _analyze_linked_mmio_interprocedural(
        [rr_fn, rx_fn, sr_fn],
        synth_ok,
        obj_label="synth_ok.o",
        allow_sketch_mmio=True,
        double_hi_map={},
        data_mem=None,
        linked_sram_ranges=sram,
    ) == []

    # Fixpoint cycle test: even if a mutual call cycle defeats topological order so `rx_status` runs BEFORE
    # `sync_read` with initial `{3: 4}` from `read_reg`, the widening fixpoint MUST re-analyze `rx_status`!
    synth_cyc = dict(synth_fns)
    synth_cyc[rx_fn] = [
        "  2000: 2100      movs r1, #0",
        "  2002: 428b      cmp r3, r1",
        "  2004: d904      bls.n 2010 <rx_exit>",
        "  2006: 5454      strb r4, [r2, r1]",
        "  2008: 3101      adds r1, #1",
        "  200a: e7fa      b.n 2002 <rx_loop>",
        f"  2010: f000 f800 bl 1100 <{sr_fn}>",
        "  2014: 4770      bx lr",
    ]
    cyc_viols = _analyze_linked_mmio_interprocedural(
        [rr_fn, rx_fn, sr_fn],
        synth_cyc,
        obj_label="synth_cyc.o",
        allow_sketch_mmio=True,
        double_hi_map={},
        data_mem=None,
        linked_sram_ranges=sram,
    )
    assert any("unproven/unbounded indexed store" in v for v in cyc_viols), cyc_viols

    # NEON-R55-2 U1: Ascending `bne` with non-divisible step (+2 toward #1).
    u1_lines = [
        "  1000: 2100      movs r1, #0",
        "  1002: 2200      movs r2, #0",
        "  1004: 2301      movs r3, #1",
        "  1006: 031b      lsls r3, r3, #12",
        "  1008: 3102      adds r1, #2",
        "  100a: 18d2      adds r2, r2, r3",
        "  100c: 2901      cmp r1, #1",
        "  100e: d1fb      bne.n 1008 <u1+0x8>",
        "  1010: 5483      strb r3, [r0, r2]",
        "  1012: 4770      bx lr",
    ]
    u1_viols = _check_sketch_shifted_mmio("u1(char*)", u1_lines, allow_sketch_mmio=False, linked_sram_ranges=sram)
    assert any("unproven/unbounded indexed store" in v for v in u1_viols), u1_viols

    # NEON-R55-2 U2: Count-down `bne` AND unsigned `bhi` with non-divisible step (3 -= 2).
    for br_tag, br_insn in (("bne", "d1fb      bne.n 1008 <u2+0x8>"), ("bhi", "d8fb      bhi.n 1008 <u2+0x8>")):
        u2_lines = [
            "  1000: 2103      movs r1, #3",
            "  1002: 2200      movs r2, #0",
            "  1004: 2301      movs r3, #1",
            "  1006: 031b      lsls r3, r3, #12",
            "  1008: 18d2      adds r2, r2, r3",
            "  100a: 3902      subs r1, #2",
            f"  100c: {br_insn}",
            "  100e: 5483      strb r3, [r0, r2]",
            "  1010: 4770      bx lr",
        ]
        u2_viols = _check_sketch_shifted_mmio(f"u2_{br_tag}(char*)", u2_lines, allow_sketch_mmio=False, linked_sram_ranges=sram)
        assert any("unproven/unbounded indexed store" in v for v in u2_viols), (br_tag, u2_viols)

    # NEON-R55-2 U3: Pointer-end `bne` with non-divisible step (+2 toward r0+1).
    u3_lines = [
        "  1000: 1c41      adds r1, r0, #1",
        "  1002: 3002      adds r0, #2",
        "  1004: 4288      cmp r0, r1",
        "  1006: d1fc      bne.n 1002 <u3+0x2>",
        "  1008: 7003      strb r3, [r0, #0]",
        "  100a: 4770      bx lr",
    ]
    u3_viols = _check_sketch_shifted_mmio("u3(char*)", u3_lines, allow_sketch_mmio=False, linked_sram_ranges=sram)
    assert any("unproven/unknown store base" in v or "out-of-range pointer store" in v for v in u3_viols), u3_viols

    # NEON-R55-2 U4: Multi-back-edge counter reset loop (back-edge 1 increments r1 & r2, back-edge 2 resets r1 = 0).
    u4_lines = [
        "  1000: 2100      movs r1, #0",
        "  1002: 2200      movs r2, #0",
        "  1004: 2301      movs r3, #1",
        "  1006: 031b      lsls r3, r3, #12",
        "  1008: 2909      cmp r1, #9",
        "  100a: d006      beq.n 101a <u4+0x1a>",
        "  100c: 3101      adds r1, #1",
        "  100e: 18d2      adds r2, r2, r3",
        "  1010: 290a      cmp r1, #10",
        "  1012: d3f9      bcc.n 1008 <u4+0x8>",
        "  1014: 5483      strb r3, [r0, r2]",
        "  1016: 4770      bx lr",
        "  1018: 46c0      nop",
        "  101a: 2100      movs r1, #0",
        "  101c: e7f4      b.n 1008 <u4+0x8>",
    ]
    u4_viols = _check_sketch_shifted_mmio("u4(char*)", u4_lines, allow_sketch_mmio=False, linked_sram_ranges=sram)
    assert any("unproven/unbounded indexed store" in v for v in u4_viols), u4_viols

    # NEON-R55-2 U5: Reversed `cmp r_bound, r_cnt; bhi` with constant non-advancing counter `r1 = 1`.
    u5_lines = [
        "  1000: 2405      movs r4, #5",
        "  1002: 2101      movs r1, #1",
        "  1004: 2200      movs r2, #0",
        "  1006: 2301      movs r3, #1",
        "  1008: 031b      lsls r3, r3, #12",
        "  100a: 18d2      adds r2, r2, r3",
        "  100c: 428c      cmp r4, r1",
        "  100e: d8fc      bhi.n 100a <u5+0xa>",
        "  1010: 5483      strb r3, [r0, r2]",
        "  1012: 4770      bx lr",
    ]
    u5_viols = _check_sketch_shifted_mmio("u5(char*)", u5_lines, allow_sketch_mmio=False, linked_sram_ranges=sram)
    assert any("unproven/unbounded indexed store" in v for v in u5_viols), u5_viols

    # Positive control: exact divisible ascending `bne` loop (`0 -> 10` by `+2`, `r2 += 4`) remains accepted.
    ok_loop_lines = [
        "  1000: 2100      movs r1, #0",
        "  1002: 2200      movs r2, #0",
        "  1004: 2304      movs r3, #4",
        "  1006: 3102      adds r1, #2",
        "  1008: 18d2      adds r2, r2, r3",
        "  100a: 290a      cmp r1, #10",
        "  100c: d1fb      bne.n 1006 <ok_loop+0x6>",
        "  100e: 5483      strb r3, [r0, r2]",
        "  1010: 4770      bx lr",
    ]
    assert _check_sketch_shifted_mmio("ok_loop(char*)", ok_loop_lines, allow_sketch_mmio=False, linked_sram_ranges=sram) == []

    # NEON-R55-3: Dynamic indexed `str` and `stmia` into stack slots MUST invalidate stale `PARAM` provenance.
    dyn_str_lines = [
        "  1000: b084      sub sp, #16",
        "  1002: 9000      str r0, [sp, #0]",
        "  1004: 9001      str r0, [sp, #4]",
        "  1006: 2301      movs r3, #1",
        "  1008: 4019      ands r1, r3",
        "  100a: 0089      lsls r1, r1, #2",
        "  100c: a800      add r2, sp, #0",
        "  100e: 5054      str r4, [r2, r1]",
        "  1010: 9d00      ldr r5, [sp, #0]",
        "  1012: 702b      strb r3, [r5, #0]",
        "  1014: b004      add sp, #16",
        "  1016: 4770      bx lr",
    ]
    dyn_str_viols = _check_sketch_shifted_mmio("dyn_str(char*, unsigned long)", dyn_str_lines, allow_sketch_mmio=False, linked_sram_ranges=sram)
    assert any("unproven/unknown store base register r5" in v for v in dyn_str_viols), dyn_str_viols

    dyn_stmia_lines = [
        "  1000: b084      sub sp, #16",
        "  1002: 9000      str r0, [sp, #0]",
        "  1004: 9001      str r0, [sp, #4]",
        "  1006: a800      add r2, sp, #0",
        "  1008: c230      stmia r2!, {r4, r5}",
        "  100a: 9e00      ldr r6, [sp, #0]",
        "  100c: 2300      movs r3, #0",
        "  100e: 7033      strb r3, [r6, #0]",
        "  1010: b004      add sp, #16",
        "  1012: 4770      bx lr",
    ]
    dyn_stmia_viols = _check_sketch_shifted_mmio("dyn_stmia(char*)", dyn_stmia_lines, allow_sketch_mmio=False, linked_sram_ranges=sram)
    assert any("unproven/unknown store base register r6" in v for v in dyn_stmia_viols), dyn_stmia_viols

    # NEON-R55-6: `_Thumb1Machine` `lsls`/`lsrs` by 0 MUST update N and Z while leaving C unchanged (ARMv6-M).
    for op_name, op_insn in (("B6_lsl0", "4088      lsls r0, r1"), ("B6_lsr0", "40c8      lsrs r0, r1")):
        fn_map = {
            op_name: [
                "  1000: 2005      movs r0, #5",
                "  1002: 2100      movs r1, #0",  # sets Z=1
                f"  1004: {op_insn}",             # shift by 0 on non-zero r0=5 MUST clear Z=0 (leaving C untouched)
                "  1006: d001      beq.n 100c <fail>",
                "  1008: 2001      movs r0, #1",
                "  100a: 4770      bx lr",
                "  100c: 2000      movs r0, #0",
                "  100e: 4770      bx lr",
            ],
        }
        mach = _Thumb1Machine(fn_map, [op_name], {})
        assert mach.call(op_name) == 1, f"{op_name} failed to clear Z on shift-by-0"

        # Verify N=1 on negative value, Z=1 on zero value, and C preserved (both True and False) on shift-by-0.
        for init_c in (False, True):
            c_seed = "2201      movs r2, #1" if init_c else "2200      movs r2, #0"
            fn_neg = {
                "neg_shift0": [
                    "  1000: 2001      movs r0, #1",
                    "  1002: 07c0      lsls r0, r0, #31",  # r0 = 0x80000000
                    f"  1004: {c_seed}",
                    "  1006: 0852      lsrs r2, r2, #1",   # sets C = init_c
                    "  1008: 2100      movs r1, #0",       # sets N=0, Z=1 without touching C
                    f"  100a: {op_insn}",                  # MUST set N=1, Z=0, preserve C
                    "  100c: 4770      bx lr",
                ],
            }
            m2 = _Thumb1Machine(fn_neg, ["neg_shift0"], {})
            res_neg = m2.call("neg_shift0")
            assert res_neg == 0x80000000
            assert m2.flags["N"] is True and m2.flags["Z"] is False and m2.flags["C"] is init_c, (op_name, init_c, m2.flags)


def test_r56_pillar_c_closes_neon_r55_4_bypasses(tmp_path: Path):
    """NEON-R55-4: Pin Pillar C rejection of C++11 attribute syntax (`[[gnu::weak]]`, `[[gnu::constructor]]`,
    `[[gnu::optimize("O0")]]`, digraph `<:`) in BOTH source guards AND Clang AST guards, PLUS Clang AST
    instantiation and auditing of ALL template member definitions including `dxl2::Transport::idle_wait_pending()`."""
    cases = [
        (
            "C1_cpp11_gnu_constructor_attr",
            "firmware.ino",
            lambda s: s + "\n[[gnu::constructor]] static void _ctor_probe_fn() {}\n",
            r"forbidden target-width/volatile/ptrint/cast/alias construct",
            r"forbidden C\+\+/compiler attribute ConstructorAttr",
        ),
        (
            "C2_cpp11_gnu_weak_attr",
            "src/controller.cpp",
            lambda s: s + "\n[[gnu::weak]] void _weak_probe_fn() {}\n",
            r"forbidden target-width/volatile/ptrint/cast/alias construct",
            r"forbidden C\+\+/compiler attribute WeakAttr",
        ),
        (
            "C5_cpp11_gnu_optimize_attr",
            "src/controller.cpp",
            lambda s: _replace_once(
                s,
                "bool Controller::begin(uint32_t now_ms) {",
                '[[gnu::optimize("O0")]] bool Controller::begin(uint32_t now_ms) {',
            ),
            r"forbidden target-width/volatile/ptrint/cast/alias construct",
            r"failed to parse|forbidden C\+\+/compiler attribute",
        ),
        (
            "C4_unused_ptrdiff_in_dxl2",
            "src/dxl2.h",
            lambda s: _replace_once(
                s,
                "  bool idle_wait_pending() const { return need_idle_wait_; }",
                "  bool idle_wait_pending() const { return need_idle_wait_ && ((&need_idle_wait_ + 1) - &need_idle_wait_) == 1; }",
            ),
            r"pointer subtraction.*ptrdiff_t",
            r"pointer subtraction.*ptrdiff_t",
        ),
    ]
    for case_id, rel_path, transform, src_match, ast_match in cases:
        mut_dir = _copy_writable_firmware(tmp_path / f"r56_{case_id}")
        _mutate_sketch_tree(mut_dir, rel_path, transform)
        with pytest.raises(AssertionError, match=src_match):
            _assert_pillar_c_source_guards(mut_dir)
        with pytest.raises(AssertionError, match=ast_match):
            _assert_pillar_c_clang_ast_guards(mut_dir)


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
            env={**os.environ, "ARDUINO_BUILD_CACHE_PATH": str(tmp_path / "arduino_cache")},
        )
        assert comp.returncode == 0, f"{mutant_id} failed to compile:\n{(comp.stdout + comp.stderr)[-2000:]}"
        assert "warning:" not in (comp.stdout + comp.stderr).lower(), f"{mutant_id} emitted warnings:\n{(comp.stdout + comp.stderr)[-2000:]}"
        assert elf_path.is_file(), f"missing ELF {elf_path}"
        assert sketch_obj.is_file(), f"missing sketch object {sketch_obj}"
        assert ctrl_obj.is_file(), f"missing controller object {ctrl_obj}"
        with pytest.raises(AssertionError, match=expected_match):
            _assert_openrb_elf_wdt_isolation(cli, elf_path, sketch_obj)
