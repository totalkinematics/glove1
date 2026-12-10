// glove1 controller sketch for the ROBOTIS OpenRB-150 (SAMD21). docs/wiring.md has the connections.
//
// Build: arduino-cli compile -b OpenRB-150:samd:OpenRB-150 firmware
//   (board package: https://raw.githubusercontent.com/ROBOTIS-GIT/OpenRB-150/master/package_openrb_index.json)
//
// All the rules are in src/controller.cpp, and the DYNAMIXEL Protocol 2.0 transport is in src/dxl2.h;
// host tests exercise both. This file only wires USB serial, Serial1, the mode pin and the SAMD21 watchdog.
#include "config.h"
#include "src/controller.h"
#include "src/dxl2.h"
#include "src/serial_tx.hpp"

#define DXL_SERIAL Serial1
const uint32_t DXL_TIMEOUT_MS = 5;
// XL330 EEPROM writes (addr < 64) commit to flash-emulated EEPROM and can take 10-40 ms (GLOVE1-FWA-3).
const uint32_t DXL_EEPROM_TIMEOUT_MS = 50;
const uint16_t DXL_EEPROM_END_ADDR = 64;
// Sync Read: per-packet timeout. Covers the first packet even at the factory return delay (~1 ms),
// and a dead servo costs 3 ms of the tick, not 10 (tests/test_firmware.py works the numbers).
const uint32_t DXL_SYNC_READ_TIMEOUT_MS = 3;

// The SAMD21's own watchdog. A loop that stops for WATCHDOG_MS resets the controller, and setup() then switches
// every servo's torque off: a hung controller lets go by itself, not only through the servos' bus watchdog.
// Whole E takes ~2.1-2.8 s realistic worst case (40-50 ms EEPROM, fast RAM; 3.72 s sketch all-deadline upper
// bound, within the host's 4.5 s ENABLE_TIMEOUT_S) when all 13 servos rewrite 4 EEPROM registers, and survives
// via per-servo feeds in configure(), E's enable loop, and release(). Longest inter-feed gap: last configure()
// (13 RAM x 5 ms + 4 EEPROM x 50 ms = 265 ms) + Sync Read (13 x 3 ms = 39 ms) = 304 ms at the deadlines
// (~307 ms with 1 Mbps TX; ~207 ms with 50 ms EEPROM and fast RAM), vs SAM D21 OSCULP32K WDT period of
// 474-524 ms at 25 C (31.293-34.570 kHz) and 431-641 ms over -40..85 C (25.559-38.011 kHz).
const uint32_t WATCHDOG_MS = 500;
static bool watchdog_started = false;

static void watchdog_begin() {
  // GCLK2 from the 32.768 kHz ultra-low-power oscillator, divided by 2^(4+1): 1.024 kHz for the WDT.
  while (GCLK->STATUS.bit.SYNCBUSY) {
  }
  GCLK->GENDIV.reg = GCLK_GENDIV_ID(2) | GCLK_GENDIV_DIV(4);
  while (GCLK->STATUS.bit.SYNCBUSY) {
  }
  GCLK->GENCTRL.reg = GCLK_GENCTRL_ID(2) | GCLK_GENCTRL_GENEN | GCLK_GENCTRL_SRC_OSCULP32K | GCLK_GENCTRL_DIVSEL;
  while (GCLK->STATUS.bit.SYNCBUSY) {
  }
  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK2;
  while (GCLK->STATUS.bit.SYNCBUSY) {
  }
  while (WDT->STATUS.bit.SYNCBUSY) {  // wait for WDT clock domain sync before writing CONFIG (DS40001882 14.3.1.2)
  }
  WDT->CONFIG.reg = WDT_CONFIG_PER_512;  // 512 cycles of 1.024 kHz: WATCHDOG_MS
  while (WDT->STATUS.bit.SYNCBUSY) {  // CONFIG crosses into the 1 kHz domain: enable only once it has landed
  }
  WDT->CTRL.reg = WDT_CTRL_ENABLE;
  while (WDT->STATUS.bit.SYNCBUSY) {
  }
  watchdog_started = true;
}

static void watchdog_feed() {
  if (!watchdog_started || !WDT->CTRL.bit.ENABLE) return;  // never write WDT->CLEAR before GCLK_WDT and WDT are running
  if (!WDT->STATUS.bit.SYNCBUSY) WDT->CLEAR.reg = WDT_CLEAR_CLEAR_KEY;  // a clear still syncing counts already
}

// Sync-read block: Present Current (126, 2 bytes), Present Velocity (128, 4), Present Position (132, 4).
static const uint16_t STATE_BLOCK_LEN = 10;

struct ArduinoClock {
  uint32_t micros() const { return ::micros(); }
};

static ArduinoClock bus_clock;

class DxlBus : public glove1::Bus {
 public:
  DxlBus() : proto_(DXL_SERIAL, bus_clock) {
    for (int j = 0; j < NUM_JOINTS; j++) joint_ids_[j] = JOINTS[j].id;
  }

  bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t size) override {
    const uint32_t timeout = addr < DXL_EEPROM_END_ADDR ? DXL_EEPROM_TIMEOUT_MS : DXL_TIMEOUT_MS;
    return proto_.write_reg(id, addr, value, size, timeout);
  }
  bool read(uint8_t id, uint16_t addr, uint8_t size, uint32_t &value) override {
    return proto_.read_reg(id, addr, size, value, DXL_TIMEOUT_MS);
  }
  bool read_state(int32_t *position, int16_t *current_ma) override {
    const uint32_t t0 = micros();
    const bool ok = proto_.sync_read(glove1::ADDR_PRESENT_CURRENT, STATE_BLOCK_LEN, joint_ids_, NUM_JOINTS,
                                     raw_state_, DXL_SYNC_READ_TIMEOUT_MS, &hw_alert_);
    read_us_ = micros() - t0;
    if (!ok) return false;
    for (int j = 0; j < NUM_JOINTS; j++) {
      const uint8_t *b = &raw_state_[(uint32_t)j * STATE_BLOCK_LEN];
      current_ma[j] = (int16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
      position[j] = (int32_t)((uint32_t)b[6] | ((uint32_t)b[7] << 8) | ((uint32_t)b[8] << 16) |
                              ((uint32_t)b[9] << 24));
    }
    return true;
  }
  bool write_currents(const int16_t *current_ma) override {
    for (int j = 0; j < NUM_JOINTS; j++) {
      const uint16_t raw = (uint16_t)current_ma[j];
      goal_bytes_[2 * j] = (uint8_t)(raw & 0xFFu);
      goal_bytes_[2 * j + 1] = (uint8_t)(raw >> 8);
    }
    return proto_.sync_write(glove1::ADDR_GOAL_CURRENT, 2, joint_ids_, goal_bytes_, NUM_JOINTS);
  }
  bool hw_alert() const override { return hw_alert_; }
  uint32_t read_us() const override { return read_us_; }
  uint32_t now_ms(uint32_t) const override { return millis(); }

 private:
  void pet_watchdog() override { watchdog_feed(); }
  dxl2::Transport<decltype(DXL_SERIAL), ArduinoClock> proto_;
  uint8_t joint_ids_[NUM_JOINTS];
  uint8_t raw_state_[NUM_JOINTS * STATE_BLOCK_LEN];
  uint8_t goal_bytes_[NUM_JOINTS * 2];
  uint32_t read_us_ = 0;
  bool hw_alert_ = false;
};

// Non-blocking SAMD21 USB CDC Bulk IN sink (Council R6, NEON-R6-1).
// arduino:samd Serial_::availableForWrite() always returns EPX_SIZE - 1 without checking BK1RDY, and
// USBDeviceClass::send() busy-waits up to TX_TIMEOUT_MS (70 ms) per stalled packet. Inspecting the
// Bulk IN endpoint's BK1RDY flag directly guarantees loop() never blocks waiting on a hung host.
static_assert(glove1::ReplyTx::MAX_CHUNK <= EPX_SIZE - 1, "ReplyTx chunk must fit in one USB Bulk IN packet");

class UsbTxSink {
 public:
  int availableForWrite() const {
    if (!USBDevice.configured()) return 0;
    for (uint8_t ep = 1; ep < USB_EPT_NUM; ++ep) {
      if (USB->DEVICE.DeviceEndpoint[ep].EPCFG.bit.EPTYPE1 == 3) {  // Bulk IN (USBCore.cpp initEP)
        return USB->DEVICE.DeviceEndpoint[ep].EPSTATUS.bit.BK1RDY ? 0 : (EPX_SIZE - 1);
      }
    }
    return 0;
  }
  uint32_t write(const uint8_t *data, uint32_t len) {
    if (len == 0) return 0;
    if (len >= EPX_SIZE) len = EPX_SIZE - 1;
    if (availableForWrite() <= 0) return 0;
    const uint32_t wrote = (uint32_t)Serial.write(data, len);
    // CDC.cpp returns (uint32_t)-1 if USBDeviceClass::send() fails (e.g. USB reset).
    return wrote <= len ? wrote : 0;
  }
};

static DxlBus bus;
static glove1::Controller *controller;
static UsbTxSink usb_tx;
static glove1::ReplyTx reply_tx;
static char reply[512];
static uint32_t next_tick_ms;

// The mode jumper (D2 to GND) chooses the execution cap. It is sampled MODE_SAMPLES times about 1 ms apart at boot,
// and execution mode needs every sample low: a glitch, or a pull-up still rising on the first read, keeps worn.
const int MODE_SAMPLES = 5;

static bool execution_jumper() {
  for (int i = 0; i < MODE_SAMPLES; i++) {
    if (digitalRead(MODE_PIN) != LOW) return false;
    delay(1);
  }
  return true;
}

void setup() {
  pinMode(MODE_PIN, INPUT_PULLUP);
  pinMode(LED_BUILTIN, OUTPUT);
#if defined(BDPIN_DXL_PWR_EN)
  // Servos are powered externally via the U2D2 Power Hub (docs/wiring.md W3); keep the onboard FET off
  // and avoid Dynamixel2Arduino's 500 ms FET turn-on delay before controller->begin() releases servos (GLOVE1-FWA-11).
  pinMode(BDPIN_DXL_PWR_EN, OUTPUT);
  digitalWrite(BDPIN_DXL_PWR_EN, LOW);
#endif
  Serial.begin(USB_BAUD);
  DXL_SERIAL.begin(DXL_BAUD);

  // The mode jumper is read here, at boot only. Nothing the host sends can change the cap afterwards.
  static glove1::Controller the_controller(bus, execution_jumper());
  controller = &the_controller;
  controller->begin(millis());
  watchdog_begin();
  next_tick_ms = millis() + CONTROL_PERIOD_MS;
}

void loop() {
  watchdog_feed();
  // Link timeout, range check and servo update run before reading buffered commands (NEON-R6-2),
  // and run_due_tick re-anchors next_tick_ms using a post-tick millis() read (NEON-R7-1, OPUS-R8-3).
  if (glove1::run_due_tick(next_tick_ms, millis, [](uint32_t now) { controller->tick(now); })) {
    digitalWrite(LED_BUILTIN, controller->enabled() ? HIGH : LOW);
  }
  const uint32_t cmd_now = millis();
  reply_tx.pump(usb_tx, cmd_now);
  // At most one line and SERIAL_BYTES_PER_PASS bytes per pass: a host that writes faster than this reads, or streams
  // bytes with no newline, cannot keep loop() from tick() and the link timeout.
  if (controller->pump(Serial, cmd_now, reply, (uint32_t)sizeof reply)) {
    const uint32_t tx_now = millis();
    reply_tx.send_line(reply, tx_now);
    reply_tx.pump(usb_tx, tx_now);
    digitalWrite(LED_BUILTIN, controller->enabled() ? HIGH : LOW);
  }
}
