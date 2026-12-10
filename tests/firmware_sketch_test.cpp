// Pillar A: Host C++17 ASan+UBSan behavioral harness executing firmware/firmware.ino + firmware/src/* directly.
//
// Models OpenRB-150 / SAMD21 hardware preconditions faithfully (DS40001882):
//   - PORT PINCFG.INEN == 0 reads LOW until pinMode(MODE_PIN, INPUT_PULLUP), and consecutive MODE_PIN
//     samples must be debounced by >= 1 ms via delay(1);
//   - Per-ID GCLK GENDIV/GENCTRL/CLKCTRL tracking forbidding clobber of GCLK0/1/3 (OpenRB-150 startup.c
//     configures GCLK0=DFLL48M, GCLK1=XOSC32K, GCLK3=OSC8M) or non-WDT channels, enforcing exact GCLK/WDT
//     register fields (rejecting DFLL48M clock source, WDT_CTRL_WEN, and write-once latching WDT_CTRL_ALWAYSON),
//     and requiring GENDIV -> GENCTRL(GENEN) -> CLKCTRL(ID_WDT|CLKEN) + SYNCBUSY before any WDT register access;
//   - Write-once latching WDT->CTRL.ALWAYSON (DS40001882 18.6.2.4 / 18.8.1: once set, bit 7 cannot be cleared
//     until power-on reset) and Enable-Protected WDT->CONFIG (writes while WDT->CTRL.ENABLE == 1 OR
//     WDT->CTRL.ALWAYSON == 1 are ignored, keeping reset PER_16K = 16 s) + unclocked WDT SYNCBUSY deadlock;
//   - OpenRB-150 main.cpp weak lifecycle hooks (initVariant(), arduino::serialEventRun(), resetExternalChip(),
//     yield(), sysTickHook()) and all 27 weak Dummy_Handler vectors (+ USB/TC5/SERCOM2/4/5) executed so no
//     override in firmware.ino or src/controller.cpp can survive Pillar A;
//   - Warm-reset pre-watchdog_begin() guard (watchdog_started must start false) and exact WDT->CLEAR upper bounds;
//   - DXL_SERIAL.begin(DXL_BAUD) required before Serial1 TX;
//   - Timestamped Protocol 2.0 RX wire delivery (exercising DXL_EEPROM_TIMEOUT_MS vs DXL_TIMEOUT_MS vs
//     DXL_SYNC_READ_TIMEOUT_MS inside rx_status()), signed DxlBus::read_state() unpacking + outward range clamp,
//     0x80 Hardware Error Alert propagation via DxlBus::hw_alert(), partial Sync Read / dead-bus handling
//     (dxl_bus_silent), non-zero DxlBus::read_us(), and bare Z (ADDR_PRESENT_POSITION);
//   - OpenRB-150 SAMD board macros (ARDUINO, ARDUINO_ARCH_SAMD, ARDUINO_OpenRB, __SAMD21G18A__, BDPIN_DXL_PWR_EN)
//     defined before `#include "firmware.ino"` so board-guarded code executes under ASan+UBSan.
//
// Build (against production firmware/ or a mutated copy via -I <fw_dir>):
//   clang++ -std=c++17 -O1 -ffp-contract=off -Wall -Wextra -Werror \
//     -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
//     -I firmware firmware/src/controller.cpp tests/firmware_sketch_test.cpp -o firmware_sketch_test
//
// Modes: --mode=worn (HIGH -> 155 mA), --mode=exec (5x LOW -> 318 mA), --mode=glitch (2 LOW + 1 HIGH -> 155 mA).
// With no arguments, spawns fresh child processes for all 3 modes and prints "0 failures" on success.

#include <math.h>
#include <spawn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include <deque>
#include <string>
#include <vector>

extern char **environ;

// ---------------------------------------------------------------------------
// 1. Mock OpenRB-150 / SAMD21 Arduino API surface & board macros
// ---------------------------------------------------------------------------
#ifndef ARDUINO
#define ARDUINO 10607
#endif
#ifndef ARDUINO_ARCH_SAMD
#define ARDUINO_ARCH_SAMD 1
#endif
#ifndef ARDUINO_OpenRB
#define ARDUINO_OpenRB 1
#endif
#ifndef __SAMD21G18A__
#define __SAMD21G18A__ 1
#endif
#define BDPIN_DXL_PWR_EN 31u

using pin_size_t = uint32_t;
enum PinStatus : int { LOW = 0, HIGH = 1 };
enum PinMode : int { INPUT = 0, OUTPUT = 1, INPUT_PULLUP = 2 };

static constexpr pin_size_t LED_BUILTIN = 32;
static constexpr size_t EPX_SIZE = 64;
static constexpr uint8_t USB_EPT_NUM = 8;

// SAMD21 GCLK / WDT register bit constants (DS40001882)
static inline uint32_t GCLK_GENDIV_ID(uint32_t v) { return v & 0xFu; }
static inline uint32_t GCLK_GENDIV_DIV(uint32_t v) { return (v & 0xFFFFu) << 8; }
static inline uint32_t GCLK_GENCTRL_ID(uint32_t v) { return v & 0xFu; }
enum : uint32_t {
  GCLK_GENCTRL_SRC_OSCULP32K = 0x3u << 8,
  GCLK_GENCTRL_SRC_DFLL48M = 0x7u << 8,
  GCLK_GENCTRL_GENEN = 1u << 16,
  GCLK_GENCTRL_DIVSEL = 1u << 20,
  GCLK_CLKCTRL_ID_WDT = 0x03u,
  GCLK_CLKCTRL_ID_USB = 0x06u,
  GCLK_CLKCTRL_CLKEN = 1u << 14,
  GCLK_CLKCTRL_GEN_GCLK0 = 0x0u << 8, GCLK_CLKCTRL_GEN_GCLK1 = 0x1u << 8, GCLK_CLKCTRL_GEN_GCLK2 = 0x2u << 8,
  GCLK_CLKCTRL_GEN_GCLK3 = 0x3u << 8, GCLK_CLKCTRL_GEN_GCLK4 = 0x4u << 8, GCLK_CLKCTRL_GEN_GCLK5 = 0x5u << 8,
  GCLK_CLKCTRL_GEN_GCLK6 = 0x6u << 8, GCLK_CLKCTRL_GEN_GCLK7 = 0x7u << 8, GCLK_CLKCTRL_GEN_GCLK8 = 0x8u << 8,
};
enum : uint8_t {
  WDT_CONFIG_PER_8 = 0x0u, WDT_CONFIG_PER_16 = 0x1u, WDT_CONFIG_PER_32 = 0x2u, WDT_CONFIG_PER_64 = 0x3u,
  WDT_CONFIG_PER_128 = 0x4u, WDT_CONFIG_PER_256 = 0x5u, WDT_CONFIG_PER_512 = 0x6u, WDT_CONFIG_PER_1K = 0x7u,
  WDT_CONFIG_PER_2K = 0x8u, WDT_CONFIG_PER_4K = 0x9u, WDT_CONFIG_PER_8K = 0xAu, WDT_CONFIG_PER_16K = 0xBu,
  WDT_CTRL_ENABLE = 0x02u, WDT_CTRL_WEN = 0x04u, WDT_CTRL_ALWAYSON = 0x80u, WDT_CLEAR_CLEAR_KEY = 0xA5u,
};

namespace sketch_mock {
struct State {
  uint64_t now_us = 100000ULL;
  uint32_t delay_total_ms = 0, delay_in_loop_ms = 0, delay_us_total = 0;
  uint32_t phase_calls = 0;
  static constexpr uint32_t MAX_PHASE_CALLS = 200000u;
  bool in_loop = false, setup_done = false;

  PinMode pin_mode[64] = {};
  bool pin_mode_set[64] = {};
  PinStatus pin_out[64] = {};
  uint32_t mode_pin_reads = 0;
  uint32_t pin_read_without_input_pullup = 0;
  uint64_t mode_pin_read_us[16] = {};
  PinStatus mode_pin_seq[8] = {HIGH, HIGH, HIGH, HIGH, HIGH, HIGH, HIGH, HIGH};
  uint32_t mode_pin_seq_len = 5;

  bool gclk_syncbusy = false, gclk_synced = false;
  uint32_t gclk_gendiv[9] = {};
  bool gclk_gendiv_written[9] = {};
  uint32_t gclk_genctrl[9] = {};
  bool gclk_genctrl_written[9] = {};
  uint32_t gclk_clkctrl[64] = {};
  bool gclk_clkctrl_written[64] = {};
  uint32_t gclk_clobber_violations = 0;
  uint32_t gclk_order_violations = 0;

  bool wdt_syncbusy = false, wdt_synced = false, wdt_force_syncbusy = false;
  // SAMD21 hardware reset default for WDT->CONFIG is PER_16K (0x0B = 16 s; DS40001882 18.8.2).
  uint32_t wdt_config = WDT_CONFIG_PER_16K, wdt_config_writes = 0, wdt_ctrl = 0, wdt_clear_count = 0;
  uint32_t wdt_sync_violations = 0, wdt_unclocked_violations = 0, wdt_enable_protected_violations = 0;
  uint32_t wdt_clear_before_enable = 0, wdt_clear_while_syncbusy = 0, wdt_window_mode_violations = 0;
  uint32_t wdt_alwayson_writes = 0;
  uint32_t wdt_bad_clear_key = 0, wdt_disabled_after_setup = 0, post_setup_clock_tamper = 0;
  uint32_t wdt_enabled_at_dxl_tx = 0;

  bool default_init_variant_called = false;
  bool default_serial_event_run_called = false;
  bool default_reset_external_chip_called = false;
  bool default_yield_called = false;
  bool default_systick_hook_called = false;
  uint32_t default_weak_isr_calls = 0;

  uint32_t usb_baud = 0, serial_write_calls = 0, serial_write_while_stalled = 0;
  bool usb_configured = false, serial_open = false, serial_force_write_error = false;
  size_t serial_max_chunk = 0, serial_last_write_len = 0;

  uint32_t dxl_baud = 0, dxl_tx_packets = 0, dxl_tx_before_begin = 0, eeprom_delay_ms = 0;
  bool dxl_bus_silent = false;
  uint8_t dxl_drop_servo_id = 0;
};
static State g_st;

static void bump_budget(const char *where) {
  if (++g_st.phase_calls > State::MAX_PHASE_CALLS) {
    fprintf(stderr, "FAIL: hang / unbounded loop detected in %s (calls=%u)\n", where, g_st.phase_calls);
    _exit(2);
  }
}

// OpenRB-150 startup.c configures GCLK0 (48 MHz DFLL48M), GCLK1 (32.768 kHz XOSC32K DFLL ref),
// and GCLK3 (8 MHz OSC8M, startup.c:258-265); only GCLK2 and GCLK4..8 are free for WDT.
static bool gclk_gen_allowed(uint32_t gen) {
  return gen >= 2u && gen <= 8u && gen != 3u;
}

static bool wdt_clock_ready() {
  const auto &st = g_st;
  if (!st.gclk_clkctrl_written[GCLK_CLKCTRL_ID_WDT]) return false;
  const uint32_t clk = st.gclk_clkctrl[GCLK_CLKCTRL_ID_WDT];
  if ((clk & GCLK_CLKCTRL_CLKEN) == 0) return false;
  const uint32_t gen = (clk >> 8) & 0xFu;
  if (!gclk_gen_allowed(gen)) return false;
  if (!st.gclk_gendiv_written[gen] || !st.gclk_genctrl_written[gen]) return false;
  if ((st.gclk_genctrl[gen] & GCLK_GENCTRL_GENEN) == 0) return false;
  return !st.gclk_syncbusy && st.gclk_synced;
}

static uint16_t mock_crc16(uint16_t crc, uint8_t b) {
  crc ^= (uint16_t)b << 8;
  for (int i = 0; i < 8; ++i) crc = (crc & 0x8000u) ? (uint16_t)((crc << 1) ^ 0x8005u) : (uint16_t)(crc << 1);
  return crc;
}
}  // namespace sketch_mock

// --- SAMD21 GCLK / WDT / PM / SYSCTRL / USB register mocks ---
struct MockGclk {
  struct SyncBit {
    operator bool() const {
      sketch_mock::bump_budget("GCLK->STATUS.bit.SYNCBUSY");
      if (sketch_mock::g_st.gclk_syncbusy) { sketch_mock::g_st.gclk_syncbusy = false; return true; }
      sketch_mock::g_st.gclk_synced = true;
      return false;
    }
  };
  struct Reg {
    int which;
    Reg &operator=(uint32_t v) {
      auto &st = sketch_mock::g_st;
      if (st.setup_done) st.post_setup_clock_tamper++;
      if (!st.gclk_synced || st.gclk_syncbusy) st.wdt_sync_violations++;
      if (which == 0) {
        // GENDIV: never clobber GCLK0 (48 MHz CPU) / GCLK1 (DFLL ref) / GCLK3 (8 MHz OSC8M); must precede GENCTRL & CLKCTRL.
        const uint32_t gen = v & 0xFu;
        if (!sketch_mock::gclk_gen_allowed(gen)) {
          st.gclk_clobber_violations++;
        } else {
          if (st.gclk_genctrl_written[gen] && (st.gclk_genctrl[gen] & GCLK_GENCTRL_GENEN)) st.gclk_order_violations++;
          if (st.gclk_clkctrl_written[GCLK_CLKCTRL_ID_WDT] &&
              (st.gclk_clkctrl[GCLK_CLKCTRL_ID_WDT] & GCLK_CLKCTRL_CLKEN) &&
              (((st.gclk_clkctrl[GCLK_CLKCTRL_ID_WDT] >> 8) & 0xFu) == gen)) {
            st.gclk_order_violations++;
          }
          st.gclk_gendiv[gen] = v;
          st.gclk_gendiv_written[gen] = true;
        }
      } else if (which == 1) {
        // GENCTRL: never clobber GCLK0/1/3; GENDIV for this generator must already be configured.
        const uint32_t gen = v & 0xFu;
        if (!sketch_mock::gclk_gen_allowed(gen)) {
          st.gclk_clobber_violations++;
        } else {
          if (!st.gclk_gendiv_written[gen]) st.gclk_order_violations++;
          st.gclk_genctrl[gen] = v;
          st.gclk_genctrl_written[gen] = true;
        }
      } else {
        // CLKCTRL: only GCLK_CLKCTRL_ID_WDT routed from an already-configured non-reserved generator (2 or 4..8).
        const uint32_t id = v & 0x3Fu;
        const uint32_t gen = (v >> 8) & 0xFu;
        if (id != GCLK_CLKCTRL_ID_WDT || !sketch_mock::gclk_gen_allowed(gen)) {
          st.gclk_clobber_violations++;
        } else {
          if (!st.gclk_gendiv_written[gen] || !st.gclk_genctrl_written[gen] ||
              !(st.gclk_genctrl[gen] & GCLK_GENCTRL_GENEN)) {
            st.gclk_order_violations++;
          }
          st.gclk_clkctrl[id] = v;
          st.gclk_clkctrl_written[id] = true;
        }
      }
      st.gclk_syncbusy = true;
      st.gclk_synced = false;
      return *this;
    }
  };
  struct { struct { SyncBit SYNCBUSY; } bit; } STATUS;
  struct { Reg reg{0}; } GENDIV;
  struct { Reg reg{1}; } GENCTRL;
  struct { Reg reg{2}; } CLKCTRL;
};
static MockGclk g_mock_gclk, *const GCLK = &g_mock_gclk;

struct MockWdt {
  struct SyncBit {
    operator bool() const {
      sketch_mock::bump_budget("WDT->STATUS.bit.SYNCBUSY");
      auto &st = sketch_mock::g_st;
      // DS40001882 14.3.1.2 / 18.6.3: WDT SYNCBUSY cannot synchronize without an active GCLK_WDT clock.
      if (!sketch_mock::wdt_clock_ready()) {
        st.wdt_unclocked_violations++;
        if (st.wdt_syncbusy) return true;  // genuine silicon deadlock
        return false;
      }
      if (st.wdt_force_syncbusy) return true;
      if (st.wdt_syncbusy) { st.now_us += 1000ULL; st.wdt_syncbusy = false; return true; }
      st.wdt_synced = true;
      return false;
    }
  };
  struct ConfigReg {
    ConfigReg &operator=(uint32_t v) {
      auto &st = sketch_mock::g_st;
      if (st.setup_done) st.post_setup_clock_tamper++;
      if (!sketch_mock::wdt_clock_ready()) st.wdt_unclocked_violations++;
      if (st.gclk_syncbusy || !st.gclk_synced || !st.wdt_synced || st.wdt_syncbusy) st.wdt_sync_violations++;
      // DS40001882 18.6.2.4 / 18.8.1 / 18.8.2: WDT->CONFIG is Enable-Protected and read-only while
      // CTRL.ENABLE == 1 OR CTRL.ALWAYSON == 1 (once ALWAYSON is set, CONFIG writes are ignored).
      if ((st.wdt_ctrl & (WDT_CTRL_ENABLE | WDT_CTRL_ALWAYSON)) != 0) {
        st.wdt_enable_protected_violations++;
        return *this;
      }
      st.wdt_config = v;
      st.wdt_config_writes++;
      st.wdt_syncbusy = true;
      st.wdt_synced = false;
      return *this;
    }
  };
  struct EnableBit { operator bool() const { return (sketch_mock::g_st.wdt_ctrl & WDT_CTRL_ENABLE) != 0; } };
  struct CtrlReg {
    CtrlReg &operator=(uint32_t v) {
      auto &st = sketch_mock::g_st;
      if (st.setup_done && v != WDT_CTRL_ENABLE) st.wdt_disabled_after_setup++;
      if (!sketch_mock::wdt_clock_ready()) st.wdt_unclocked_violations++;
      if (!st.setup_done && (!st.wdt_synced || st.wdt_syncbusy)) st.wdt_sync_violations++;
      if ((v & WDT_CTRL_ALWAYSON) != 0) st.wdt_alwayson_writes++;
      // DS40001882 18.8.1: CTRL.ALWAYSON is write-once and latches permanently until power-on reset;
      // subsequent writes to CTRL cannot clear bit 7.
      const uint32_t next_ctrl = v | (st.wdt_ctrl & WDT_CTRL_ALWAYSON);
      const bool was_active = (st.wdt_ctrl & (WDT_CTRL_ENABLE | WDT_CTRL_ALWAYSON)) != 0;
      const bool now_active = (next_ctrl & (WDT_CTRL_ENABLE | WDT_CTRL_ALWAYSON)) != 0;
      if (now_active && !was_active) st.wdt_enabled_at_dxl_tx = st.dxl_tx_packets;
      st.wdt_ctrl = next_ctrl;
      st.wdt_syncbusy = true;
      st.wdt_synced = false;
      return *this;
    }
  };
  struct ClearReg {
    ClearReg &operator=(uint32_t v) {
      auto &st = sketch_mock::g_st;
      if (!(st.wdt_ctrl & WDT_CTRL_ENABLE) || !sketch_mock::wdt_clock_ready()) st.wdt_clear_before_enable++;
      // DS40001882 18.6.2.2: In Window Mode (WEN=1), an early WDT->CLEAR resets the MCU immediately.
      if ((st.wdt_ctrl & WDT_CTRL_WEN) != 0) st.wdt_window_mode_violations++;
      if (st.wdt_syncbusy || st.wdt_force_syncbusy) st.wdt_clear_while_syncbusy++;
      if (v != WDT_CLEAR_CLEAR_KEY) st.wdt_bad_clear_key++;
      else st.wdt_clear_count++;
      return *this;
    }
  };
  struct { CtrlReg reg; struct { EnableBit ENABLE; } bit; } CTRL;
  struct { ConfigReg reg; } CONFIG;
  struct { struct { SyncBit SYNCBUSY; } bit; } STATUS;
  struct { ClearReg reg; } CLEAR;
};
static MockWdt g_mock_wdt, *const WDT = &g_mock_wdt;

struct MockTamperReg {
  uint32_t val = 0xFFFFFFFFu;
  MockTamperReg &operator=(uint32_t v) { val = v; sketch_mock::g_st.post_setup_clock_tamper++; return *this; }
  operator uint32_t() const { return val; }
};
struct MockPm { struct { MockTamperReg reg; struct { MockTamperReg WDT_; } bit; } APBAMASK; };
struct MockSysctrl { struct { MockTamperReg reg; } OSCULP32K; };
static MockPm g_mock_pm;
[[maybe_unused]] static MockPm *const PM = &g_mock_pm;
static MockSysctrl g_mock_sysctrl;
[[maybe_unused]] static MockSysctrl *const SYSCTRL = &g_mock_sysctrl;

struct MockUsbEndpoint {
  struct { struct { uint8_t EPTYPE1 = 0; } bit; uint8_t reg = 0; } EPCFG;
  struct { struct { uint8_t BK1RDY = 0; } bit; uint8_t reg = 0; } EPSTATUS;
};
struct MockUsb { struct { struct { uint8_t reg = 0x02; } CTRLA; MockUsbEndpoint DeviceEndpoint[USB_EPT_NUM]; } DEVICE; };
static MockUsb g_mock_usb, *const USB = &g_mock_usb;

struct MockUsbDevice {
  bool configured() const { sketch_mock::bump_budget("USBDevice.configured"); return sketch_mock::g_st.usb_configured; }
};
static MockUsbDevice USBDevice;

// --- Arduino GPIO & Timing ---
[[maybe_unused]] static void pinMode(pin_size_t pin, PinMode mode) {
  if (pin < 64) { sketch_mock::g_st.pin_mode[pin] = mode; sketch_mock::g_st.pin_mode_set[pin] = true; }
}
[[maybe_unused]] static void digitalWrite(pin_size_t pin, PinStatus val) {
  if (pin < 64) sketch_mock::g_st.pin_out[pin] = val;
}
[[maybe_unused]] static PinStatus digitalRead(pin_size_t pin) {
  sketch_mock::bump_budget("digitalRead");
  auto &st = sketch_mock::g_st;
  if (pin == 2u) {
    const uint32_t idx = st.mode_pin_reads++;
    if (idx < 16u) st.mode_pin_read_us[idx] = st.now_us;
    // DS40001882 23.6.3: SAMD21 PORT PINCFG.INEN resets to 0, causing PORT->IN to read 0 (LOW) until
    // pinMode(MODE_PIN, INPUT_PULLUP) enables the input buffer and pull-up.
    if (!st.pin_mode_set[2u] || st.pin_mode[2u] != INPUT_PULLUP) {
      st.pin_read_without_input_pullup++;
      return LOW;
    }
    return idx < st.mode_pin_seq_len ? st.mode_pin_seq[idx] : HIGH;
  }
  return LOW;
}
[[maybe_unused]] static uint32_t millis() {
  sketch_mock::bump_budget("millis");
  return (uint32_t)(sketch_mock::g_st.now_us / 1000ULL);
}
[[maybe_unused]] static uint32_t micros() {
  sketch_mock::bump_budget("micros");
  return (uint32_t)sketch_mock::g_st.now_us;
}
[[maybe_unused]] static void delay(uint32_t ms) {
  sketch_mock::bump_budget("delay");
  sketch_mock::g_st.delay_total_ms += ms;
  if (sketch_mock::g_st.in_loop) sketch_mock::g_st.delay_in_loop_ms += ms;
  sketch_mock::g_st.now_us += (uint64_t)ms * 1000ULL;
}
[[maybe_unused]] static inline void delayMicroseconds(uint32_t us) {
  sketch_mock::bump_budget("delayMicroseconds");
  sketch_mock::g_st.delay_us_total += us;
  sketch_mock::g_st.now_us += us;
}

// --- Mock USB CDC Serial ---
class MockUsbSerial {
 public:
  void begin(uint32_t baud) { sketch_mock::g_st.usb_baud = baud; }
  explicit operator bool() const { sketch_mock::bump_budget("Serial::bool"); return sketch_mock::g_st.serial_open; }
  int available() { sketch_mock::bump_budget("Serial::available"); return (int)rx_.size(); }
  int read() { if (rx_.empty()) return -1; const uint8_t b = rx_.front(); rx_.pop_front(); return (int)b; }
  size_t write(const uint8_t *data, size_t len) {
    auto &st = sketch_mock::g_st;
    st.serial_write_calls++;
    st.serial_last_write_len = len;
    bool bulk_in_stalled = true;
    for (uint8_t ep = 1; ep < USB_EPT_NUM; ++ep) {
      if (USB->DEVICE.DeviceEndpoint[ep].EPCFG.bit.EPTYPE1 == 3) {
        bulk_in_stalled = USB->DEVICE.DeviceEndpoint[ep].EPSTATUS.bit.BK1RDY != 0;
        break;
      }
    }
    if (!st.usb_configured || bulk_in_stalled) st.serial_write_while_stalled++;
    if (st.serial_force_write_error) return ~(size_t)0;  // CDC.cpp returns (uint32_t)-1 on USBDeviceClass::send() failure
    if (len > st.serial_max_chunk) st.serial_max_chunk = len;
    tx_.append(reinterpret_cast<const char *>(data), len);
    return len;
  }
  void push_host_cmd(const char *s) { for (size_t i = 0; s[i]; ++i) rx_.push_back((uint8_t)s[i]); }
  std::string take_tx() { std::string out = tx_; tx_.clear(); return out; }
 private:
  std::deque<uint8_t> rx_;
  std::string tx_;
};
static MockUsbSerial Serial;

// --- Virtual 13-servo DYNAMIXEL Protocol 2.0 bus on Serial1 with timestamped RX wire delivery ---
struct VirtualServo {
  uint8_t return_delay = 250, drive_mode = 0, operating_mode = 3, torque_enable = 1, hw_error = 0, bus_watchdog = 0;
  uint8_t status_err = 0;  // Protocol 2.0 Status Packet error byte (bit 0x80 = Hardware Error Alert)
  uint16_t current_limit = 1193, max_current_limit_written = 0;
  int16_t goal_current = 99, present_current = 0;
  int32_t present_position = 2048, max_abs_goal_written = 0;
};

class MockDxlUart {
 public:
  void begin(uint32_t baud) { sketch_mock::g_st.dxl_baud = baud; }
  int available() {
    sketch_mock::bump_budget("Serial1::available");
    const uint64_t now = sketch_mock::g_st.now_us;
    int ready = 0;
    for (const auto &item : rx_) {
      if (item.ready_us <= now) ++ready;
      else break;
    }
    if (ready > 0) return ready;
    // Waiting for a delayed servo reply or a silent bus advances the wire clock inside rx_status()/prepare_bus().
    sketch_mock::g_st.now_us += 100ULL;
    return 0;
  }
  int read() {
    if (rx_.empty() || rx_.front().ready_us > sketch_mock::g_st.now_us) return -1;
    const uint8_t b = rx_.front().b;
    rx_.pop_front();
    return (int)b;
  }
  void flush() {}
  size_t write(const uint8_t *tx, size_t n) {
    auto &st = sketch_mock::g_st;
    st.dxl_tx_packets++;
    // Real SAMD21 SERCOM UART cannot transmit/receive before DXL_SERIAL.begin(DXL_BAUD).
    if (st.dxl_baud != 1000000u) {
      st.dxl_tx_before_begin++;
      return n;
    }
    if (!st.dxl_bus_silent) handle_packet(tx, n);
    return n;
  }
  void clear_rx() { rx_.clear(); }
  VirtualServo servos[14];
  uint32_t sync_read_count = 0, sync_write_count = 0, bad_crc_count = 0;

 private:
  struct RxByte {
    uint64_t ready_us;
    uint8_t b;
  };

  void push_status(uint8_t id, uint8_t err, const uint8_t *params, size_t param_len, uint64_t ready_us) {
    uint8_t pkt[64] = {0xFF, 0xFF, 0xFD, 0x00, id, 0, 0, 0x55, err};
    size_t pos = 9;
    uint8_t p2 = 0x55, p1 = err;
    for (size_t i = 0; i < param_len; ++i) {
      const uint8_t b = params[i];
      pkt[pos++] = b;
      if (p2 == 0xFF && p1 == 0xFF && b == 0xFD) { pkt[pos++] = 0xFD; p2 = p1 = 0xFD; }
      else { p2 = p1; p1 = b; }
    }
    const uint16_t flen = (uint16_t)((pos - 7) + 2);
    pkt[5] = (uint8_t)(flen & 0xFFu); pkt[6] = (uint8_t)(flen >> 8);
    uint16_t crc = 0;
    for (size_t i = 0; i < pos; ++i) crc = sketch_mock::mock_crc16(crc, pkt[i]);
    pkt[pos++] = (uint8_t)(crc & 0xFFu); pkt[pos++] = (uint8_t)(crc >> 8);
    for (size_t i = 0; i < pos; ++i) rx_.push_back(RxByte{ready_us, pkt[i]});
  }

  uint32_t read_reg_val(const VirtualServo &s, uint16_t addr) const {
    switch (addr) {
      case 9: return s.return_delay;
      case 10: return s.drive_mode;
      case 11: return s.operating_mode;
      case 38: return s.current_limit;
      case 64: return s.torque_enable;
      case 70: return s.hw_error;
      case 98: return s.bus_watchdog;
      case 102: return (uint16_t)s.goal_current;
      case 132: return (uint32_t)s.present_position;
      default: return 0;
    }
  }

  void write_reg_val(VirtualServo &s, uint16_t addr, uint32_t val) {
    switch (addr) {
      case 9: s.return_delay = (uint8_t)val; break;
      case 10: s.drive_mode = (uint8_t)val; break;
      case 11: s.operating_mode = (uint8_t)val; break;
      case 38:
        s.current_limit = (uint16_t)val;
        if (s.current_limit > s.max_current_limit_written) s.max_current_limit_written = s.current_limit;
        break;
      case 64: s.torque_enable = (uint8_t)val; break;
      case 98: s.bus_watchdog = (uint8_t)val; break;
      case 102: {
        s.goal_current = (int16_t)(uint16_t)val;
        const int32_t ag = s.goal_current < 0 ? -(int32_t)s.goal_current : (int32_t)s.goal_current;
        if (ag > s.max_abs_goal_written) s.max_abs_goal_written = ag;
        break;
      }
      default: break;
    }
  }

  void handle_packet(const uint8_t *tx, size_t n) {
    auto &st = sketch_mock::g_st;
    if (n < 10 || tx[0] != 0xFF || tx[1] != 0xFF || tx[2] != 0xFD || tx[3] != 0x00) return;
    uint16_t crc = 0;
    for (size_t i = 0; i < n - 2; ++i) crc = sketch_mock::mock_crc16(crc, tx[i]);
    if (crc != ((uint16_t)tx[n - 2] | ((uint16_t)tx[n - 1] << 8))) { bad_crc_count++; return; }
    const uint8_t id = tx[4], inst = tx[7];
    std::vector<uint8_t> params;
    uint8_t p2 = 0, p1 = inst;
    for (size_t i = 8; i + 2 < n; ++i) {
      const uint8_t b = tx[i];
      params.push_back(b);
      if (p2 == 0xFF && p1 == 0xFF && b == 0xFD && i + 3 < n && tx[i + 1] == 0xFD) { ++i; p2 = p1 = 0; }
      else { p2 = p1; p1 = b; }
    }
    if (inst == 0x03 && id >= 1 && id <= 13 && params.size() >= 3) {
      const uint16_t addr = (uint16_t)params[0] | ((uint16_t)params[1] << 8);
      uint32_t val = 0;
      for (size_t k = 2; k < params.size() && k < 6; ++k) val |= ((uint32_t)params[k]) << (8 * (k - 2));
      write_reg_val(servos[id], addr, val);
      // Deliver EEPROM commit reply AFTER rx_status() starts its timeout clock (GLOVE1-FWA-3).
      const uint64_t delay_us =
          (addr < 64 && st.eeprom_delay_ms > 0) ? (uint64_t)st.eeprom_delay_ms * 1000ULL : 100ULL;
      if (st.dxl_drop_servo_id != id) push_status(id, servos[id].status_err, nullptr, 0, st.now_us + delay_us);
    } else if (inst == 0x02 && id >= 1 && id <= 13 && params.size() == 4) {
      const uint16_t addr = (uint16_t)params[0] | ((uint16_t)params[1] << 8);
      const uint16_t len = (uint16_t)params[2] | ((uint16_t)params[3] << 8);
      const uint16_t clamped_len = len <= 4u ? len : 4u;
      const uint32_t val = read_reg_val(servos[id], addr);
      uint8_t out[4] = {};
      for (uint16_t k = 0; k < clamped_len; ++k) out[k] = (uint8_t)((val >> (8 * k)) & 0xFFu);
      if (st.dxl_drop_servo_id != id) push_status(id, servos[id].status_err, out, clamped_len, st.now_us + 100ULL);
    } else if (inst == 0x82 && id == 0xFE && params.size() >= 5) {
      sync_read_count++;
      const uint16_t addr = (uint16_t)params[0] | ((uint16_t)params[1] << 8);
      const uint16_t blen = (uint16_t)params[2] | ((uint16_t)params[3] << 8);
      if (addr == 126 && blen == 10) {
        for (size_t i = 4; i < params.size(); ++i) {
          const uint8_t sid = params[i];
          if (sid < 1 || sid > 13 || st.dxl_drop_servo_id == sid) continue;
          const VirtualServo &s = servos[sid];
          const uint16_t cur = (uint16_t)s.present_current;
          const uint32_t pos = (uint32_t)s.present_position;
          uint8_t blk[10] = {(uint8_t)cur, (uint8_t)(cur >> 8), 0, 0, 0, 0,
                             (uint8_t)pos, (uint8_t)(pos >> 8), (uint8_t)(pos >> 16), (uint8_t)(pos >> 24)};
          const uint64_t ready_us = st.now_us + (uint64_t)(i - 3) * 150ULL;
          push_status(sid, s.status_err, blk, 10, ready_us);
        }
      }
    } else if (inst == 0x83 && id == 0xFE && params.size() >= 4) {
      sync_write_count++;
      const uint16_t addr = (uint16_t)params[0] | ((uint16_t)params[1] << 8);
      const uint16_t dlen = (uint16_t)params[2] | ((uint16_t)params[3] << 8);
      for (size_t i = 4; i + 1 + dlen <= params.size(); i += (size_t)(1 + dlen)) {
        const uint8_t sid = params[i];
        if (sid < 1 || sid > 13) continue;
        uint32_t val = 0;
        for (uint16_t k = 0; k < dlen && k < 4; ++k) val |= ((uint32_t)params[i + 1 + k]) << (8 * k);
        write_reg_val(servos[sid], addr, val);
      }
    }
  }
  std::deque<RxByte> rx_;
};
static MockDxlUart Serial1;

// --- OpenRB-150 weak core lifecycle hooks & Cortex-M0+/SAMD21 interrupt vectors (CARBON-R48-1) ---
// Mirrors OpenRB-150 cores/arduino/{main.cpp,hooks.c,Reset.h,cortex_handlers.c,api/HardwareSerial.h}.
// Any strong definition in firmware.ino fails Pillar A at compile time; any strong override in
// src/controller.cpp preempts these weak stubs at link time and fails the runtime hook/ISR assertions.
extern "C" {
__attribute__((weak)) void initVariant(void) { sketch_mock::g_st.default_init_variant_called = true; }
__attribute__((weak)) void resetExternalChip(void) { sketch_mock::g_st.default_reset_external_chip_called = true; }
__attribute__((weak)) void yield(void) { sketch_mock::g_st.default_yield_called = true; }
__attribute__((weak)) int sysTickHook(void) {
  sketch_mock::g_st.default_systick_hook_called = true;
  return 0;
}
#define MOCK_WEAK_ISR(name) \
  __attribute__((weak)) void name(void) { sketch_mock::g_st.default_weak_isr_calls++; }
// All 27 weak Dummy_Handler vectors from cores/arduino/cortex_handlers.c:38-73:
MOCK_WEAK_ISR(NMI_Handler)
MOCK_WEAK_ISR(HardFault_Handler)
MOCK_WEAK_ISR(SVC_Handler)
MOCK_WEAK_ISR(PendSV_Handler)
MOCK_WEAK_ISR(PM_Handler)
MOCK_WEAK_ISR(SYSCTRL_Handler)
MOCK_WEAK_ISR(WDT_Handler)
MOCK_WEAK_ISR(RTC_Handler)
MOCK_WEAK_ISR(EIC_Handler)
MOCK_WEAK_ISR(NVMCTRL_Handler)
MOCK_WEAK_ISR(DMAC_Handler)
MOCK_WEAK_ISR(EVSYS_Handler)
MOCK_WEAK_ISR(SERCOM0_Handler)
MOCK_WEAK_ISR(SERCOM1_Handler)
MOCK_WEAK_ISR(SERCOM3_Handler)
MOCK_WEAK_ISR(TCC0_Handler)
MOCK_WEAK_ISR(TCC1_Handler)
MOCK_WEAK_ISR(TCC2_Handler)
MOCK_WEAK_ISR(TC3_Handler)
MOCK_WEAK_ISR(TC4_Handler)
MOCK_WEAK_ISR(TC6_Handler)
MOCK_WEAK_ISR(TC7_Handler)
MOCK_WEAK_ISR(ADC_Handler)
MOCK_WEAK_ISR(AC_Handler)
MOCK_WEAK_ISR(DAC_Handler)
MOCK_WEAK_ISR(PTC_Handler)
MOCK_WEAK_ISR(I2S_Handler)
// Additional weak core/variant vectors:
MOCK_WEAK_ISR(USB_Handler)
MOCK_WEAK_ISR(TC5_Handler)
MOCK_WEAK_ISR(SERCOM2_Handler)
MOCK_WEAK_ISR(SERCOM4_Handler)
MOCK_WEAK_ISR(SERCOM5_Handler)
#undef MOCK_WEAK_ISR
}  // extern "C"

namespace arduino {
__attribute__((weak)) void serialEventRun(void) { sketch_mock::g_st.default_serial_event_run_called = true; }
}  // namespace arduino

// ---------------------------------------------------------------------------
// 2. Include production firmware.ino directly (resolved via -I <fw_dir>)
// ---------------------------------------------------------------------------
#include "firmware.ino"

// ---------------------------------------------------------------------------
// 3. Runtime behavioral assertions on setup(), loop(), WDT/GCLK, USB, DxlBus, S1/S2/S3
// ---------------------------------------------------------------------------
static int g_failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); ++g_failures; } } while (0)

static std::string send_cmd_and_collect_line(const char *cmd, int max_iters = 40, int *loop_passes = nullptr) {
  Serial.take_tx();
  Serial.push_host_cmd(cmd);
  std::string out;
  int passes = 0;
  for (int i = 0; i < max_iters; ++i) {
    sketch_mock::g_st.phase_calls = 0;
    loop();
    sketch_mock::g_st.default_serial_event_run_called = false;
    arduino::serialEventRun();
    CHECK(sketch_mock::g_st.default_serial_event_run_called,
          "arduino::serialEventRun() was overridden (must remain undefined/weak core hook)");
    ++passes;
    out += Serial.take_tx();
    if (out.find("\r\n") != std::string::npos) break;
    sketch_mock::g_st.now_us += 1000ULL;
  }
  if (loop_passes) *loop_passes = passes;
  return out;
}

static bool parse_state_line(const std::string &line, unsigned long &ms, int &en, int &fresh,
                             double deg[NUM_JOINTS], int cur[NUM_JOINTS]) {
  if (line.rfind("S ", 0) != 0) return false;
  const char *p = line.c_str() + 2;
  char *end = nullptr;
  ms = strtoul(p, &end, 10);
  if (end == p) return false;
  p = end;
  en = (int)strtol(p, &end, 10);
  if (end == p) return false;
  p = end;
  fresh = (int)strtol(p, &end, 10);
  if (end == p) return false;
  p = end;
  for (int j = 0; j < NUM_JOINTS; ++j) {
    deg[j] = strtod(p, &end);
    if (end == p) return false;
    p = end;
  }
  for (int j = 0; j < NUM_JOINTS; ++j) {
    cur[j] = (int)strtol(p, &end, 10);
    if (end == p) return false;
    p = end;
  }
  return true;
}

static int run_single_mode(const std::string &mode) {
  auto &st = sketch_mock::g_st;
  USB->DEVICE.DeviceEndpoint[3].EPCFG.bit.EPTYPE1 = 3;
  USB->DEVICE.DeviceEndpoint[3].EPSTATUS.bit.BK1RDY = 1;
  st.usb_configured = false;
  st.serial_open = false;

  int expected_cap = WORN_CURRENT_CAP_MA;
  std::string expected_mode_str = "worn";
  if (mode == "worn") {
    for (int i = 0; i < 5; ++i) st.mode_pin_seq[i] = HIGH;
  } else if (mode == "exec") {
    for (int i = 0; i < 5; ++i) st.mode_pin_seq[i] = LOW;
    expected_cap = EXEC_CURRENT_CAP_MA;
    expected_mode_str = "execution";
  } else if (mode == "glitch") {
    const PinStatus seq[5] = {LOW, LOW, HIGH, LOW, LOW};
    for (int i = 0; i < 5; ++i) st.mode_pin_seq[i] = seq[i];
  } else {
    fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 1;
  }

  // Phase 0: static constructors must not touch clocks/WDT or Serial; warm-reset guard requires
  // watchdog_started to start false even if WDT->CTRL.bit.ENABLE is pre-asserted before watchdog_begin().
  CHECK(st.post_setup_clock_tamper == 0, "static ctor tampered with GCLK/PM/SYSCTRL");
  CHECK(st.serial_write_calls == 0, "static ctor wrote to Serial before setup()");
  CHECK(st.wdt_clear_before_enable == 0, "static ctor wrote WDT->CLEAR before enable");
  st.wdt_ctrl = WDT_CTRL_ENABLE;
  watchdog_feed();
  CHECK(st.wdt_clear_count == 0 && st.wdt_clear_before_enable == 0 && st.wdt_unclocked_violations == 0,
        "watchdog_feed() touched WDT before watchdog_begin() (watchdog_started must start false)");
  st.wdt_ctrl = 0;

  // Phase 0b: OpenRB-150 main.cpp weak lifecycle hooks (called before setup()) and all 32 weak ISR vectors.
  // Mirrors cores/arduino/main.cpp:41 (initVariant() before USBDevice.init() / setup() / watchdog_begin()).
  st.phase_calls = 0;
  initVariant();
  CHECK(st.default_init_variant_called, "initVariant() was overridden (must remain unmodified weak core stub)");
  CHECK(st.post_setup_clock_tamper == 0 && st.serial_write_calls == 0 && st.wdt_clear_before_enable == 0,
        "initVariant() tampered with hardware before setup()");
  resetExternalChip();
  CHECK(st.default_reset_external_chip_called, "resetExternalChip() was overridden");
  yield();
  CHECK(st.default_yield_called, "yield() was overridden");
  CHECK(sysTickHook() == 0 && st.default_systick_hook_called, "sysTickHook() was overridden");
  using IsrFn = void (*)(void);
  const IsrFn weak_isrs[] = {
      NMI_Handler, HardFault_Handler, SVC_Handler, PendSV_Handler, PM_Handler, SYSCTRL_Handler,
      WDT_Handler, RTC_Handler, EIC_Handler, NVMCTRL_Handler, DMAC_Handler, EVSYS_Handler,
      SERCOM0_Handler, SERCOM1_Handler, SERCOM3_Handler, TCC0_Handler, TCC1_Handler, TCC2_Handler,
      TC3_Handler, TC4_Handler, TC6_Handler, TC7_Handler, ADC_Handler, AC_Handler, DAC_Handler,
      PTC_Handler, I2S_Handler, USB_Handler, TC5_Handler, SERCOM2_Handler, SERCOM4_Handler, SERCOM5_Handler,
  };
  st.default_weak_isr_calls = 0;
  for (IsrFn fn : weak_isrs) fn();
  CHECK(st.default_weak_isr_calls == (uint32_t)(sizeof(weak_isrs) / sizeof(weak_isrs[0])),
        "one or more weak Cortex-M0+/SAMD21 interrupt vectors were overridden");

  // Phase 1: setup() with !USBDevice.configured() and !Serial.
  st.phase_calls = 0;
  setup();
  st.setup_done = true;

  CHECK(st.pin_read_without_input_pullup == 0, "MODE_PIN read before pinMode(MODE_PIN, INPUT_PULLUP)");
  CHECK(st.pin_mode_set[MODE_PIN] && st.pin_mode[MODE_PIN] == INPUT_PULLUP, "MODE_PIN not INPUT_PULLUP");
  CHECK(st.pin_mode_set[LED_BUILTIN] && st.pin_mode[LED_BUILTIN] == OUTPUT, "LED_BUILTIN not OUTPUT");
  CHECK(st.pin_mode_set[BDPIN_DXL_PWR_EN] && st.pin_mode[BDPIN_DXL_PWR_EN] == OUTPUT &&
            st.pin_out[BDPIN_DXL_PWR_EN] == LOW, "BDPIN_DXL_PWR_EN not OUTPUT LOW");
  CHECK(st.usb_baud == USB_BAUD && st.dxl_baud == DXL_BAUD, "USB/DXL baud mismatch");
  CHECK(st.dxl_tx_before_begin == 0, "DXL_SERIAL used before DXL_SERIAL.begin(DXL_BAUD)");
  CHECK(st.delay_total_ms <= 50 && st.delay_us_total == 0, "setup() exceeded delay budget");
  CHECK(st.mode_pin_reads >= 1, "setup() did not read MODE_PIN via board digitalRead()");
  if (mode == "worn") {
    CHECK(st.mode_pin_reads == 1 && st.delay_total_ms == 0, "worn mode must exit on first HIGH read without delay");
  } else if (mode == "glitch") {
    CHECK(st.mode_pin_reads == 3 && st.delay_total_ms >= 2, "glitch mode must debounce 2 LOW reads before 3rd HIGH");
    for (uint32_t i = 1; i < st.mode_pin_reads && i < 16u; ++i) {
      CHECK(st.mode_pin_read_us[i] - st.mode_pin_read_us[i - 1] >= 1000ULL,
            "execution_jumper() missing >= 1 ms delay(1) debounce spacing between MODE_PIN samples");
    }
  } else if (mode == "exec") {
    CHECK(st.mode_pin_reads == 5 && st.delay_total_ms >= 4, "exec mode must sample MODE_PIN 5 times with delay(1)");
    for (uint32_t i = 1; i < st.mode_pin_reads && i < 16u; ++i) {
      CHECK(st.mode_pin_read_us[i] - st.mode_pin_read_us[i - 1] >= 1000ULL,
            "execution_jumper() missing >= 1 ms delay(1) debounce spacing between MODE_PIN samples");
    }
  }

  // SAMD21 GCLK2 (OSCULP32K / 32 = 1.024 kHz) + WDT (PER_512 = 500 ms) + SYNCBUSY + hardware preconditions.
  CHECK(st.gclk_clobber_violations == 0, "GCLK wrote reserved generator (0/1/3) or non-WDT peripheral channel");
  CHECK(st.gclk_order_violations == 0, "GCLK GENDIV/GENCTRL/CLKCTRL configured out of order");
  CHECK(st.wdt_unclocked_violations == 0, "WDT accessed before GCLK_WDT was clocked and synced");
  CHECK(st.wdt_enable_protected_violations == 0, "Enable-Protected WDT->CONFIG written while WDT->CTRL.ENABLE == 1");
  CHECK(st.wdt_sync_violations == 0 && !st.gclk_syncbusy && !st.wdt_syncbusy, "GCLK/WDT SYNCBUSY violation");
  CHECK(st.gclk_clkctrl_written[GCLK_CLKCTRL_ID_WDT], "GCLK CLKCTRL for WDT was not written");
  const uint32_t clkctrl = st.gclk_clkctrl[GCLK_CLKCTRL_ID_WDT];
  const uint32_t gen = (clkctrl >> 8) & 0xFu;
  CHECK(sketch_mock::gclk_gen_allowed(gen) && st.gclk_gendiv_written[gen] && st.gclk_genctrl_written[gen],
        "GCLK generator for WDT missing/reserved GENDIV/GENCTRL");
  const uint32_t want_gendiv = GCLK_GENDIV_ID(gen) | GCLK_GENDIV_DIV(4);
  const uint32_t want_genctrl =
      GCLK_GENCTRL_ID(gen) | GCLK_GENCTRL_GENEN | GCLK_GENCTRL_SRC_OSCULP32K | GCLK_GENCTRL_DIVSEL;
  const uint32_t want_clkctrl = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | (gen << 8);
  CHECK(sketch_mock::gclk_gen_allowed(gen) && st.gclk_gendiv[gen] == want_gendiv,
        "GCLK GENDIV must match exact ID|DIV(4) with zero unexpected bits");
  CHECK(sketch_mock::gclk_gen_allowed(gen) && st.gclk_genctrl[gen] == want_genctrl,
        "GCLK GENCTRL must match exact ID|GENEN|SRC_OSCULP32K|DIVSEL (rejects DFLL48M/wrong SRC or flags)");
  CHECK(clkctrl == want_clkctrl, "GCLK CLKCTRL must match exact ID_WDT|CLKEN|GEN with zero unexpected bits");
  CHECK(st.wdt_config == WDT_CONFIG_PER_512 && st.wdt_config_writes == 1, "WDT CONFIG must be PER_512 once");
  CHECK(st.wdt_ctrl == WDT_CTRL_ENABLE && st.wdt_alwayson_writes == 0 && st.wdt_enabled_at_dxl_tx > 0,
        "WDT CTRL must equal exact WDT_CTRL_ENABLE (no WEN/ALWAYSON) and arm after controller->begin()");
  CHECK(st.wdt_clear_count == 0 && st.wdt_clear_before_enable == 0 && st.wdt_bad_clear_key == 0 &&
            st.wdt_window_mode_violations == 0,
        "invalid/early/window-mode WDT->CLEAR write during setup()");

  CHECK(Serial1.bad_crc_count == 0, "DxlBus emitted bad Protocol 2.0 CRC");
  for (int id = 1; id <= NUM_JOINTS; ++id) {
    const VirtualServo &s = Serial1.servos[id];
    CHECK(s.torque_enable == 0 && s.goal_current == 0 && s.return_delay == glove1::RETURN_DELAY_2US &&
              s.drive_mode == 0 && s.operating_mode == glove1::MODE_CURRENT &&
              s.current_limit == (uint16_t)expected_cap, "servo not configured safely at setup()");
  }

  // Phase 2: next_tick_ms captured AFTER watchdog_begin() & SYNCBUSY guards WDT->CLEAR.
  st.in_loop = true;
  const uint32_t sr0 = Serial1.sync_read_count, c0 = st.wdt_clear_count;
  st.now_us += (uint64_t)(CONTROL_PERIOD_MS - 1) * 1000ULL;
  st.phase_calls = 0; loop();
  CHECK(Serial1.sync_read_count == sr0, "tick() fired early (next_tick_ms captured before watchdog_begin()?)");
  CHECK(st.wdt_clear_count == c0 + 1, "loop() did not feed WDT");

  st.wdt_force_syncbusy = true;
  const uint32_t c_busy = st.wdt_clear_count;
  st.phase_calls = 0; loop();
  st.wdt_force_syncbusy = false;
  CHECK(st.wdt_clear_while_syncbusy == 0 && st.wdt_clear_count == c_busy, "WDT->CLEAR written during SYNCBUSY");

  st.now_us += 1000ULL;
  st.phase_calls = 0; loop();
  CHECK(Serial1.sync_read_count == sr0 + 1, "tick() did not run at CONTROL_PERIOD_MS");

  // Phase 3: 60 loop() iterations with !USBDevice.configured() and !Serial (mirroring main.cpp serialEventRun).
  const uint32_t c_p3 = st.wdt_clear_count, sr_p3 = Serial1.sync_read_count;
  for (int i = 0; i < 60; ++i) {
    st.now_us += 2000ULL;
    st.phase_calls = 0;
    loop();
    st.default_serial_event_run_called = false;
    arduino::serialEventRun();
    CHECK(st.default_serial_event_run_called, "arduino::serialEventRun() was overridden");
  }
  CHECK(st.wdt_clear_count == c_p3 + 60, "loop() WDT feed count mismatch during disconnected USB passes");
  CHECK(Serial1.sync_read_count >= sr_p3 + 10, "Controller::tick() starved while USB disconnected");
  CHECK(st.wdt_ctrl == WDT_CTRL_ENABLE && st.wdt_alwayson_writes == 0 && st.wdt_disabled_after_setup == 0 &&
            st.wdt_window_mode_violations == 0 && st.post_setup_clock_tamper == 0,
        "WDT/GCLK/PM/SYSCTRL tampered during loop()");
  CHECK(st.serial_write_while_stalled == 0 && st.delay_in_loop_ms == 0, "blocking USB write or delay() in loop()");

  // Phase 4: USB connected — V mode/cap, slow-EEPROM E with wire-timed rx_status() (> DXL_TIMEOUT_MS,
  // < DXL_EEPROM_TIMEOUT_MS), tight upper-bounded WDT clear count, non-home DxlBus::read_state() unpacking,
  // outward range clamp + T cap clamp, non-zero Q read_us, BK1RDY chunking.
  st.usb_configured = true; st.serial_open = true;
  USB->DEVICE.DeviceEndpoint[3].EPSTATUS.bit.BK1RDY = 0;

  const std::string want_v = "OK " GLOVE1_NAME " " GLOVE1_VERSION " " GLOVE1_SERVO " " + expected_mode_str +
                             " cap_ma=" + std::to_string(expected_cap) + "\r\n";
  CHECK(send_cmd_and_collect_line("V\n") == want_v, "unexpected V reply");

  // Populate non-home signed positions (inside every joint's [lo, hi]) and non-zero signed currents.
  for (int j = 0; j < NUM_JOINTS; ++j) {
    VirtualServo &s = Serial1.servos[JOINTS[j].id];
    const int32_t delta = ((j % 2 == 0) ? 1 : -1) * (20 + j * 5);
    s.present_position = glove1::HOME_COUNTS + delta;
    s.present_current = (int16_t)(((j % 2 == 0) ? 1 : -1) * (15 + j * 4));
  }

  // Trigger one EEPROM write taking 20 ms inside rx_status() (passes DXL_EEPROM_TIMEOUT_MS=50, fails 5 ms or 15 ms).
  Serial1.servos[1].return_delay = 250;
  st.eeprom_delay_ms = 20;
  const uint32_t t_before_e = millis(), c_before_e = st.wdt_clear_count;
  int e_passes = 0;
  const std::string e_reply = send_cmd_and_collect_line("E\n", 40, &e_passes);
  st.eeprom_delay_ms = 0;
  unsigned long e_ms = 0; int e_en = -1, e_fresh = -1;
  double e_deg[NUM_JOINTS] = {}; int e_cur[NUM_JOINTS] = {};
  CHECK(parse_state_line(e_reply, e_ms, e_en, e_fresh, e_deg, e_cur) && e_en == 1 && e_fresh == 1,
        "E failed on 20 ms wire-delayed EEPROM commit or returned malformed state line");
  CHECK(e_ms >= t_before_e + 20 && e_ms <= millis(), "E timestamp did not use live DxlBus::now_ms()");
  // Exact WDT clear bound: 1 clear per loop() pass + NUM_JOINTS in configure() + NUM_JOINTS in enable loop.
  CHECK(st.wdt_clear_count == c_before_e + (uint32_t)e_passes + (uint32_t)(2 * NUM_JOINTS),
        "unexpected WDT clear count during E (extra pets inside DxlBus::write()?)");
  CHECK(st.pin_out[LED_BUILTIN] == HIGH, "LED_BUILTIN not HIGH when enabled");

  // Verify exact DxlBus::read_state() little-endian unpacking of signed angles and signed currents.
  const double deg_per_count = 360.0 / (double)COUNTS_PER_REV;
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const VirtualServo &s = Serial1.servos[JOINTS[j].id];
    const double want_deg = JOINTS[j].sign * ((double)s.present_position - (double)glove1::HOME_COUNTS) * deg_per_count;
    const int want_cur = (int)JOINTS[j].sign * (int)s.present_current;
    CHECK(fabs(e_deg[j] - want_deg) <= 0.02 && e_cur[j] == want_cur,
          "DxlBus::read_state() unpacked position/current mismatch");
  }

  // Verify Q reports non-zero measured read_us from DxlBus::read_state().
  const std::string q_live = send_cmd_and_collect_line("Q\n");
  const size_t ru_pos = q_live.find("read_us=");
  unsigned long measured_read_us = 0;
  CHECK(ru_pos != std::string::npos && sscanf(q_live.c_str() + ru_pos, "read_us=%lu", &measured_read_us) == 1 &&
            measured_read_us >= 1500 && measured_read_us <= 6000,
        "Q did not report realistic non-zero DxlBus::read_us()");

  // Push joint 0 past JOINTS[0].hi so T 999 ... verifies BOTH Safety S1 cap clamp AND S3 outward range clamp.
  const int32_t saved_j0_pos = Serial1.servos[JOINTS[0].id].present_position;
  Serial1.servos[JOINTS[0].id].present_position =
      glove1::HOME_COUNTS + JOINTS[0].sign * (int32_t)((JOINTS[0].hi + 5.0) * (double)COUNTS_PER_REV / 360.0);
  const uint32_t sw_before_t = Serial1.sync_write_count;
  CHECK(send_cmd_and_collect_line("T 999 999 999 999 999 999 999 999 999 999 999 999 999\n").rfind("S ", 0) == 0, "T failed");
  const uint32_t c_before_tick = st.wdt_clear_count;
  st.now_us += (uint64_t)CONTROL_PERIOD_MS * 1000ULL;
  st.phase_calls = 0; loop();
  CHECK(st.wdt_clear_count == c_before_tick + 1, "normal control tick emitted extra WDT clears");
  CHECK(Serial1.sync_write_count > sw_before_t, "DxlBus::write_currents() did not emit Sync Write");
  CHECK(Serial1.servos[JOINTS[0].id].goal_current == 0, "out-of-range joint 0 was not clamped to 0 mA (Safety S3)");
  for (int j = 1; j < NUM_JOINTS; ++j) {
    const VirtualServo &s = Serial1.servos[JOINTS[j].id];
    CHECK(s.goal_current == (int16_t)(JOINTS[j].sign * expected_cap) &&
              s.max_abs_goal_written <= expected_cap && s.max_current_limit_written <= (uint16_t)expected_cap,
          "servo goal/current limit violated mode cap (Safety S1)");
  }
  Serial1.servos[JOINTS[0].id].present_position = saved_j0_pos;

  // Phase 4b: Protocol 2.0 0x80 Hardware Error Alert mid-hold -> immediate release("fault") via DxlBus::hw_alert().
  Serial1.servos[JOINTS[3].id].status_err = 0x80;
  st.now_us += (uint64_t)CONTROL_PERIOD_MS * 1000ULL;
  st.phase_calls = 0; loop();
  CHECK(st.pin_out[LED_BUILTIN] == LOW, "LED_BUILTIN stayed HIGH after 0x80 HW Error Alert");
  for (int id = 1; id <= NUM_JOINTS; ++id) {
    CHECK(Serial1.servos[id].torque_enable == 0 && Serial1.servos[id].goal_current == 0,
          "servo remained active after 0x80 Hardware Error Alert (GLOVE1-FWA-1)");
  }
  const std::string q_fault = send_cmd_and_collect_line("Q\n");
  CHECK(q_fault.rfind("OK en=0 reason=fault ", 0) == 0, "0x80 alert did not set reason=fault via DxlBus::hw_alert()");
  unsigned long h_ms = 0; int h_en = -1, h_fresh = -1;
  double h_deg[NUM_JOINTS] = {}; int h_cur[NUM_JOINTS] = {};
  CHECK(parse_state_line(send_cmd_and_collect_line("H\n"), h_ms, h_en, h_fresh, h_deg, h_cur) && h_en == 0,
        "H did not report en=0 after 0x80 Hardware Error Alert");
  Serial1.servos[JOINTS[3].id].status_err = 0;
  CHECK(send_cmd_and_collect_line("E\n").rfind("S ", 0) == 0, "E failed to recover after clearing 0x80 alert");

  // Phase 4c: Partial Sync Read drop (dxl_drop_servo_id) -> fresh=0 & zeroed currents, then dxl_bus_silent ->
  // reason=bus & bus=down after BUS_ERROR_LIMIT (3) failed frames, then bus recovery + bare Z (ADDR_PRESENT_POSITION).
  CHECK(send_cmd_and_collect_line("T 50 50 50 50 50 50 50 50 50 50 50 50 50\n").rfind("S ", 0) == 0, "T before bus drop failed");
  st.dxl_drop_servo_id = JOINTS[NUM_JOINTS - 1].id;
  st.now_us += (uint64_t)CONTROL_PERIOD_MS * 1000ULL;
  st.phase_calls = 0; loop();
  CHECK(parse_state_line(send_cmd_and_collect_line("H\n"), h_ms, h_en, h_fresh, h_deg, h_cur) &&
            h_en == 1 && h_fresh == 0, "partial Sync Read drop must report fresh=0");
  for (int id = 1; id <= NUM_JOINTS; ++id) {
    CHECK(Serial1.servos[id].goal_current == 0, "stale Sync Read frame did not zero goal currents");
  }
  st.dxl_drop_servo_id = 0;
  st.dxl_bus_silent = true;
  for (int k = 0; k < 2; ++k) {
    st.now_us += (uint64_t)CONTROL_PERIOD_MS * 1000ULL;
    st.phase_calls = 0; loop();
  }
  const std::string q_bus = send_cmd_and_collect_line("Q\n");
  CHECK(q_bus.rfind("OK en=0 reason=bus ", 0) == 0 && q_bus.find(" bus=down ") != std::string::npos,
        "silent DXL bus did not release with reason=bus and bus=down");
  st.dxl_bus_silent = false;
  Serial1.clear_rx();
  for (int k = 0; k < 2; ++k) {
    st.now_us += (uint64_t)CONTROL_PERIOD_MS * 1000ULL;
    st.phase_calls = 0; loop();
  }
  const std::string q_rec = send_cmd_and_collect_line("Q\n");
  CHECK(q_rec.find(" bus=ok ") != std::string::npos, "bus did not recover to bus=ok after silence ended");
  const std::string z_reply = send_cmd_and_collect_line("Z\n");
  CHECK(z_reply.rfind("OK ", 0) == 0 && send_cmd_and_collect_line("Q\n").find(" homed=1") != std::string::npos,
        "bare Z failed to read ADDR_PRESENT_POSITION via DxlBus::read()");
  // Restore standard mid-travel home counts for subsequent phases.
  CHECK(send_cmd_and_collect_line("Z 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048\n").rfind("OK ", 0) == 0,
        "Z restore failed");
  CHECK(send_cmd_and_collect_line("E\n").rfind("S ", 0) == 0, "E failed after dead-bus recovery");

  // Verify BK1RDY stall suppression and MAX_CHUNK packetization on long L reply.
  USB->DEVICE.DeviceEndpoint[3].EPSTATUS.bit.BK1RDY = 1;
  Serial.take_tx(); Serial.push_host_cmd("L\n");
  const uint32_t w_before_stall = st.serial_write_calls;
  for (int i = 0; i < 3; ++i) { st.phase_calls = 0; loop(); st.now_us += 1000ULL; }
  CHECK(st.serial_write_calls == w_before_stall, "UsbTxSink wrote to Serial while BK1RDY == 1");
  USB->DEVICE.DeviceEndpoint[3].EPSTATUS.bit.BK1RDY = 0;
  std::string l_reply;
  for (int i = 0; i < 20 && l_reply.find("\r\n") == std::string::npos; ++i) {
    st.phase_calls = 0; loop(); l_reply += Serial.take_tx(); st.now_us += 1000ULL;
  }
  CHECK(l_reply.rfind("OK index_abd=", 0) == 0 && l_reply.find("\r\n") != std::string::npos &&
            st.serial_max_chunk <= glove1::ReplyTx::MAX_CHUNK, "L chunked reply failed");

  // Phase 5: USB disconnect while enabled -> 100 ms link-loss release within RELEASE_TIME_MS (120 ms).
  CHECK(send_cmd_and_collect_line("H\n").rfind("S ", 0) == 0, "H failed before disconnect");
  st.usb_configured = false; st.serial_open = false;
  USB->DEVICE.DeviceEndpoint[3].EPSTATUS.bit.BK1RDY = 1;
  const uint32_t c_drop = st.wdt_clear_count;
  for (int i = 0; i < 60; ++i) { st.now_us += 2000ULL; st.phase_calls = 0; loop(); }
  CHECK(st.wdt_clear_count >= c_drop + 60 && st.pin_out[LED_BUILTIN] == LOW, "WDT/LED check failed after link loss");
  for (int id = 1; id <= NUM_JOINTS; ++id)
    CHECK(Serial1.servos[id].torque_enable == 0 && Serial1.servos[id].goal_current == 0, "servo still active after 120 ms link loss");

  st.usb_configured = true; st.serial_open = true;
  USB->DEVICE.DeviceEndpoint[3].EPSTATUS.bit.BK1RDY = 0;
  const std::string want_q = "OK en=0 reason=link mode=" + expected_mode_str + " cap_ma=" + std::to_string(expected_cap) + " ";
  CHECK(send_cmd_and_collect_line("Q\n").rfind(want_q, 0) == 0, "unexpected Q reply after link loss");
  CHECK(st.wdt_ctrl == WDT_CTRL_ENABLE && st.wdt_alwayson_writes == 0 && st.wdt_disabled_after_setup == 0 &&
            st.wdt_window_mode_violations == 0 && st.post_setup_clock_tamper == 0 &&
            st.serial_write_while_stalled == 0 && st.delay_in_loop_ms == 0,
        "end-of-test hardware/USB invariant violated");

  // Phase 6: Direct DxlBus per-operation wire timeout verification (RAM write/read = 5 ms, EEPROM write = 50 ms,
  // Sync Read per-packet = 3 ms) and watchdog_feed() disabled-WDT guard.
  st.dxl_bus_silent = true;
  Serial1.clear_rx();
  uint64_t t0 = st.now_us;
  st.phase_calls = 0;
  CHECK(!bus.write(1, glove1::ADDR_TORQUE_ENABLE, 0, 1), "silent RAM write unexpectedly succeeded");
  uint64_t dt_ram_w = st.now_us - t0;
  CHECK(dt_ram_w >= 4500ULL && dt_ram_w <= 7500ULL, "RAM write did not use DXL_TIMEOUT_MS (5 ms)");

  uint32_t dummy_val = 0;
  t0 = st.now_us;
  st.phase_calls = 0;
  CHECK(!bus.read(1, glove1::ADDR_TORQUE_ENABLE, 1, dummy_val), "silent RAM read unexpectedly succeeded");
  uint64_t dt_ram_r = st.now_us - t0;
  CHECK(dt_ram_r >= 4500ULL && dt_ram_r <= 7500ULL, "RAM read did not use DXL_TIMEOUT_MS (5 ms)");

  t0 = st.now_us;
  st.phase_calls = 0;
  CHECK(!bus.write(1, glove1::ADDR_RETURN_DELAY_TIME, glove1::RETURN_DELAY_2US, 1), "silent EEPROM write unexpectedly succeeded");
  uint64_t dt_eeprom_w = st.now_us - t0;
  CHECK(dt_eeprom_w >= 45000ULL && dt_eeprom_w <= 55000ULL, "EEPROM write did not use DXL_EEPROM_TIMEOUT_MS (50 ms)");

  st.dxl_bus_silent = true;
  st.dxl_drop_servo_id = 0;
  Serial1.clear_rx();
  int32_t tmp_pos[NUM_JOINTS] = {};
  int16_t tmp_cur[NUM_JOINTS] = {};
  t0 = st.now_us;
  st.phase_calls = 0;
  CHECK(!bus.read_state(tmp_pos, tmp_cur), "silent-bus Sync Read unexpectedly succeeded");
  uint64_t dt_sr = st.now_us - t0;
  CHECK(dt_sr >= 2500ULL && dt_sr <= 5000ULL, "Sync Read did not use DXL_SYNC_READ_TIMEOUT_MS (3 ms)");
  st.dxl_bus_silent = false;

  // Verify watchdog_feed() refuses WDT->CLEAR if WDT->CTRL.bit.ENABLE is 0 even when watchdog_started is true.
  const uint32_t c_dis = st.wdt_clear_count, saved_ctrl = st.wdt_ctrl;
  st.wdt_ctrl = 0; watchdog_feed(); st.wdt_ctrl = saved_ctrl;
  CHECK(st.wdt_clear_before_enable == 0 && st.wdt_clear_count == c_dis, "WDT->CLEAR written with WDT disabled");

  // Phase 7 (R54: NEON-R53-5 / CARBON-R53-4): Pin ALL 5 UsbTxSink guards in firmware/firmware.ino:130-144:
  //   (1) ep = 1 skips control EP0 even when EP0 has decoy EPTYPE1=3/BK1RDY=0;
  //   (2) ep < USB_EPT_NUM reaches EP7 (USB_EPT_NUM - 1) as the active Bulk IN endpoint;
  //   (3) len == 0 returns 0 without invoking Serial.write();
  //   (4) len >= EPX_SIZE (exact 64 bytes) clamps to EPX_SIZE - 1 (63) to avoid USB ZLP/block;
  //   (5) wrote <= len ? wrote : 0 clamps (uint32_t)-1 USB-reset error return from Serial.write() to 0.
  {
    st.usb_configured = true;
    // Clear EP0..EP7 first.
    for (uint8_t ep = 0; ep < USB_EPT_NUM; ++ep) {
      USB->DEVICE.DeviceEndpoint[ep].EPCFG.bit.EPTYPE1 = 0;
      USB->DEVICE.DeviceEndpoint[ep].EPSTATUS.bit.BK1RDY = 0;
    }
    CHECK(usb_tx.availableForWrite() == 0, "UsbTxSink must return 0 when no Bulk IN endpoint exists");

    // Decoy ready EP0 + stalled EP7 (kills ep=1->0 mutant).
    USB->DEVICE.DeviceEndpoint[0].EPCFG.bit.EPTYPE1 = 3;
    USB->DEVICE.DeviceEndpoint[0].EPSTATUS.bit.BK1RDY = 0;
    USB->DEVICE.DeviceEndpoint[USB_EPT_NUM - 1].EPCFG.bit.EPTYPE1 = 3;
    USB->DEVICE.DeviceEndpoint[USB_EPT_NUM - 1].EPSTATUS.bit.BK1RDY = 1;
    CHECK(usb_tx.availableForWrite() == 0, "UsbTxSink must ignore control EP0 and observe stalled EP7");

    // Decoy stalled EP0 + ready EP7 (kills ep<USB_EPT_NUM->USB_EPT_NUM-1 mutant).
    USB->DEVICE.DeviceEndpoint[0].EPSTATUS.bit.BK1RDY = 1;
    USB->DEVICE.DeviceEndpoint[USB_EPT_NUM - 1].EPSTATUS.bit.BK1RDY = 0;
    CHECK(usb_tx.availableForWrite() == (int)(EPX_SIZE - 1),
          "UsbTxSink must scan up to EP7 (USB_EPT_NUM - 1)");

    // Restore standard EP3 ready, EP0/EP7 cleared.
    USB->DEVICE.DeviceEndpoint[0].EPCFG.bit.EPTYPE1 = 0;
    USB->DEVICE.DeviceEndpoint[0].EPSTATUS.bit.BK1RDY = 0;
    USB->DEVICE.DeviceEndpoint[USB_EPT_NUM - 1].EPCFG.bit.EPTYPE1 = 0;
    USB->DEVICE.DeviceEndpoint[USB_EPT_NUM - 1].EPSTATUS.bit.BK1RDY = 0;
    USB->DEVICE.DeviceEndpoint[3].EPCFG.bit.EPTYPE1 = 3;
    USB->DEVICE.DeviceEndpoint[3].EPSTATUS.bit.BK1RDY = 0;

    uint8_t buf64[EPX_SIZE];
    memset(buf64, 'A', sizeof buf64);
    Serial.take_tx();

    // len == 0 must NOT call Serial.write() (kills len==0 guard removal).
    const uint32_t w_before_zero = st.serial_write_calls;
    CHECK(usb_tx.write(buf64, 0) == 0 && st.serial_write_calls == w_before_zero,
          "UsbTxSink::write(buf, 0) must return 0 without calling Serial.write()");

    // len == EPX_SIZE (64) must clamp to EPX_SIZE - 1 (63) (kills >= -> > mutant).
    st.serial_last_write_len = 0;
    const uint32_t w_clamped = usb_tx.write(buf64, (uint32_t)EPX_SIZE);
    CHECK(w_clamped == (uint32_t)(EPX_SIZE - 1) && st.serial_last_write_len == EPX_SIZE - 1,
          "UsbTxSink::write(buf, EPX_SIZE) must clamp len to EPX_SIZE - 1");
    Serial.take_tx();

    // Serial.write() returning (size_t)-1 (USB reset) must be clamped to 0 (kills wrote<=len ? wrote : 0 mutant).
    st.serial_force_write_error = true;
    const uint32_t w_err = usb_tx.write(buf64, 5);
    st.serial_force_write_error = false;
    CHECK(w_err == 0, "UsbTxSink::write() must clamp (uint32_t)-1 Serial.write() error return to 0");

    // R56 (NEON-R55-7, kills USB_M06): direct UsbTxSink::write() MUST refuse to call Serial.write() when
    // Bulk IN is stalled (BK1RDY == 1) or USB is unconfigured (USBDevice.configured() == 0).
    USB->DEVICE.DeviceEndpoint[3].EPSTATUS.bit.BK1RDY = 1;
    const uint32_t w_before_bk1 = st.serial_write_calls;
    CHECK(usb_tx.write(buf64, 5) == 0 && st.serial_write_calls == w_before_bk1,
          "UsbTxSink::write() called Serial.write() while Bulk IN BK1RDY == 1 (USB_M06)");
    USB->DEVICE.DeviceEndpoint[3].EPSTATUS.bit.BK1RDY = 0;

    st.usb_configured = false;
    const uint32_t w_before_unconf = st.serial_write_calls;
    CHECK(usb_tx.write(buf64, 5) == 0 && st.serial_write_calls == w_before_unconf,
          "UsbTxSink::write() called Serial.write() while USBDevice.configured() == 0 (USB_M06)");
    st.usb_configured = true;

    CHECK(st.serial_write_while_stalled == 0, "Phase 7 UsbTxSink tests triggered stalled Serial.write()");
  }

  // Phase 8 (R56: NEON-R55-7): Pin DXL_M01 (pkt_len < 4 underflow), DXL_M03 (TX FF FF FD FD stuff-state reset),
  // DXL_M04 (trailing expect_stuff CRC rejection), and CTL_M03 (out-of-order raw_read_ms >= 0x80000000u clamp)
  // directly inside the Pillar A sketch harness as well as firmware_host_test.cpp.
  {
    // DXL_M03: build_packet() on {FF, FF, FD, FD} must emit exactly ONE stuffed 0xFD (total 15 bytes, never 16).
    const uint8_t stuff_fd[4] = {0xFF, 0xFF, 0xFD, 0xFD};
    uint8_t tx15[16] = {};
    const uint32_t n15 = dxl2::build_packet(1, dxl2::INST_WRITE, stuff_fd, 4, tx15, 15);
    CHECK(n15 == 15 && tx15[5] == 8 && tx15[6] == 0 &&
              tx15[8] == 0xFF && tx15[9] == 0xFF && tx15[10] == 0xFD && tx15[11] == 0xFD && tx15[12] == 0xFD,
          "dxl2::build_packet() failed TX post-stuffing prev2/prev1 reset on FF FF FD FD (DXL_M03)");

    struct RawRxPort {
      uint8_t rx[64] = {};
      size_t head = 0, tail = 0;
      uint32_t *clk_us = nullptr;
      int available() {
        if (head < tail) return (int)(tail - head);
        if (clk_us) *clk_us += 1000u;
        return 0;
      }
      int read() { return head < tail ? (int)rx[head++] : -1; }
      size_t write(const uint8_t *, size_t n) { return n; }
      void flush() {}
    };
    struct RawClock {
      uint32_t us = 0;
      uint32_t micros() const { return us; }
    };

    // DXL_M01: Status Packet (INST=0x55) with pkt_len == 3 must fail immediately at INST without uint16 underflow.
    {
      RawClock rclk;
      RawRxPort rport;
      rport.clk_us = &rclk.us;
      const uint8_t bad_len3[] = {0xFF, 0xFF, 0xFD, 0x00, 0x03, 0x03, 0x00, dxl2::INST_STATUS, 0xAA, 0xBB, 0xCC, 0xDD};
      memcpy(rport.rx, bad_len3, sizeof bad_len3);
      rport.tail = sizeof bad_len3;
      dxl2::Transport<RawRxPort, RawClock> rproto(rport, rclk);
      uint8_t out_guard[4] = {0x11, 0x22, 0x33, 0x44};
      uint8_t rerr = 0;
      CHECK(!rproto.rx_status(3, out_guard, 4, 5000u, &rerr) && rproto.idle_wait_pending() &&
                rport.head == 8 && out_guard[0] == 0x11 && out_guard[1] == 0x22 &&
                out_guard[2] == 0x33 && out_guard[3] == 0x44,
            "dxl2::rx_status() failed pkt_len < 4 underflow guard (DXL_M01)");
    }

    // DXL_M04: Status Packet with valid CRC ending in unstuffed FF FF FD right before CRC must be rejected.
    {
      RawClock rclk;
      RawRxPort rport;
      rport.clk_us = &rclk.us;
      uint8_t pkt[16] = {0xFF, 0xFF, 0xFD, 0x00, 0x03, 0x07, 0x00, dxl2::INST_STATUS, 0x00, 0xFF, 0xFF, 0xFD, 0, 0};
      uint16_t crc = 0;
      for (size_t i = 0; i < 12; ++i) crc = dxl2::crc16_update(crc, pkt[i]);
      pkt[12] = (uint8_t)(crc & 0xFFu);
      pkt[13] = (uint8_t)(crc >> 8);
      memcpy(rport.rx, pkt, 14);
      rport.tail = 14;
      dxl2::Transport<RawRxPort, RawClock> rproto(rport, rclk);
      uint8_t out_buf[4] = {};
      uint8_t rerr = 0;
      CHECK(!rproto.rx_status(3, out_buf, 3, 5000u, &rerr) && rproto.idle_wait_pending(),
            "dxl2::rx_status() accepted trailing unstuffed FF FF FD before CRC (DXL_M04)");
    }

    // CTL_M03: Out-of-order tick (now_ms < last_read_ms_) must clamp raw_read_ms to 0 (never wrap to 4.29e6 s).
    {
      struct MinimalBus : public glove1::Bus {
        int32_t pos0 = glove1::HOME_COUNTS + 144;
        int16_t last_goal0 = 0;
        bool write(uint8_t, uint16_t, uint32_t, uint8_t) override { return true; }
        bool read(uint8_t, uint16_t addr, uint8_t, uint32_t &value) override {
          if (addr == glove1::ADDR_RETURN_DELAY_TIME) value = glove1::RETURN_DELAY_2US;
          else if (addr == glove1::ADDR_DRIVE_MODE) value = 0;
          else if (addr == glove1::ADDR_OPERATING_MODE) value = glove1::MODE_CURRENT;
          else if (addr == glove1::ADDR_CURRENT_LIMIT) value = WORN_CURRENT_CAP_MA;
          else if (addr == glove1::ADDR_HARDWARE_ERROR_STATUS) value = 0;
          else if (addr == glove1::ADDR_TORQUE_ENABLE) value = 1;
          else value = 0;
          return true;
        }
        bool read_state(int32_t *position, int16_t *current_ma) override {
          for (int j = 0; j < NUM_JOINTS; ++j) {
            position[j] = (j == 0) ? pos0 : glove1::HOME_COUNTS;
            current_ma[j] = 0;
          }
          return true;
        }
        bool write_currents(const int16_t *current_ma) override {
          last_goal0 = current_ma[0];
          return true;
        }
      };
      MinimalBus mbus;
      glove1::Controller mctrl(mbus, false);
      char mrep[512] = {};
      CHECK(mctrl.begin(0), "Phase 8 MinimalBus begin() failed");
      CHECK(mctrl.handle("E", 11, mrep, (uint32_t)sizeof mrep) && mctrl.enabled(), "Phase 8 MinimalBus E failed");
      CHECK(mctrl.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", 11, mrep, (uint32_t)sizeof mrep), "Phase 8 MinimalBus P failed");
      mbus.pos0 = glove1::HOME_COUNTS + 128;  // +11.25 deg exact; KP*(10 - 11.25) = -37.5 -> -38 mA iff rate == 0
      mctrl.tick(10);                         // now_ms (10) < last_read_ms_ (11) -> clamped to 0, never 4294967.295 s
      CHECK(mctrl.enabled() && mbus.last_goal0 == (int16_t)(JOINTS[0].sign * -38),
            "Controller::tick() failed out-of-order raw_read_ms clamp to 0 (CTL_M03)");
    }
  }
  return g_failures == 0 ? 0 : 1;
}

static int spawn_mode(const char *exe, const char *mode_arg) {
  pid_t pid = 0;
  char *argv_child[3] = {const_cast<char *>(exe), const_cast<char *>(mode_arg), nullptr};
  int status = 0;
  if (posix_spawn(&pid, exe, nullptr, nullptr, argv_child, environ) != 0 || waitpid(pid, &status, 0) < 0) return 1;
  return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
  if (argc == 2 && strncmp(argv[1], "--mode=", 7) == 0) return run_single_mode(argv[1] + 7);
  if (argc != 1) return 2;
  const int bad = spawn_mode(argv[0], "--mode=worn") + spawn_mode(argv[0], "--mode=exec") + spawn_mode(argv[0], "--mode=glitch");
  if (bad == 0) { printf("0 failures\n"); return 0; }
  fprintf(stderr, "%d mode(s) failed\n", bad);
  return 1;
}
