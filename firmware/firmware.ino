// glove1 controller sketch for the ROBOTIS OpenRB-150 (SAMD21). docs/wiring.md has the connections.
//
// Build: arduino-cli compile -b OpenRB-150:samd:OpenRB-150 firmware
//   (board package: https://raw.githubusercontent.com/ROBOTIS-GIT/OpenRB-150/master/package_openrb_index.json;
//    library: Dynamixel2Arduino)
//
// All the rules are in src/controller.cpp, which the host tests exercise. This file only moves bytes:
// USB lines in and out, and the servo bus through Dynamixel2Arduino.
#include <Dynamixel2Arduino.h>

#include "config.h"
#include "src/controller.h"

#define DXL_SERIAL Serial1
const int DXL_DIR_PIN = -1;  // the OpenRB-150 switches direction itself
const uint32_t DXL_TIMEOUT_MS = 5;
// Sync Read: Dynamixel2Arduino times out each status packet on its own, on millis(), so 3 ms can fire after 2. That
// covers the first packet even at the factory return delay (about 1 ms), and a dead servo costs 3 ms of the tick, not
// the library's default 10 (tests/test_firmware.py works the numbers).
const uint32_t DXL_SYNC_READ_TIMEOUT_MS = 3;

using namespace ControlTableItem;

Dynamixel2Arduino dxl(DXL_SERIAL, DXL_DIR_PIN);

// Sync-read block: Present Current (126, 2 bytes), Present Velocity (128, 4), Present Position (132, 4).
struct __attribute__((packed)) StateBlock {
  int16_t current;
  int32_t velocity;
  int32_t position;
};
static StateBlock state_block[NUM_JOINTS];
static int16_t goal_block[NUM_JOINTS];
static uint8_t packet_buf[16 + NUM_JOINTS * (sizeof(StateBlock) + 11)];
static DYNAMIXEL::InfoSyncReadInst_t sync_read;
static DYNAMIXEL::XELInfoSyncRead_t read_xels[NUM_JOINTS];
static DYNAMIXEL::InfoSyncWriteInst_t sync_write;
static DYNAMIXEL::XELInfoSyncWrite_t write_xels[NUM_JOINTS];

class DxlBus : public glove1::Bus {
 public:
  bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t size) override {
    return dxl.write(id, addr, (const uint8_t *)&value, size, DXL_TIMEOUT_MS);  // little-endian, as the bus is
  }
  bool read(uint8_t id, uint16_t addr, uint8_t size, uint32_t &value) override {
    value = 0;
    return dxl.read(id, addr, size, (uint8_t *)&value, sizeof value, DXL_TIMEOUT_MS) == size;
  }
  bool read_state(int32_t *position, int16_t *current_ma) override {
    const uint32_t t0 = micros();
    const uint8_t answered = dxl.syncRead(&sync_read, DXL_SYNC_READ_TIMEOUT_MS);
    read_us_ = micros() - t0;
    if (answered != NUM_JOINTS) return false;
    for (int j = 0; j < NUM_JOINTS; j++) {
      position[j] = state_block[j].position;
      current_ma[j] = state_block[j].current;
    }
    return true;
  }
  bool write_currents(const int16_t *current_ma) override {
    for (int j = 0; j < NUM_JOINTS; j++) goal_block[j] = current_ma[j];
    sync_write.is_info_changed = true;
    return dxl.syncWrite(&sync_write);
  }
  uint32_t read_us() const override { return read_us_; }

 private:
  uint32_t read_us_ = 0;
};

static DxlBus bus;
static glove1::Controller *controller;
static char reply[512];
static uint32_t next_tick_ms;

// The SAMD21's own watchdog. A loop that stops for WATCHDOG_MS resets the controller, and setup() then switches
// every servo's torque off: a hung controller lets go by itself, not only through the servos' bus watchdog.
const uint32_t WATCHDOG_MS = 500;  // the slowest pass, E with no servo answering, takes about 130 ms

static void watchdog_begin() {
  // GCLK2 from the 32.768 kHz ultra-low-power oscillator, divided by 2^(4+1): 1.024 kHz for the WDT.
  GCLK->GENDIV.reg = GCLK_GENDIV_ID(2) | GCLK_GENDIV_DIV(4);
  GCLK->GENCTRL.reg = GCLK_GENCTRL_ID(2) | GCLK_GENCTRL_GENEN | GCLK_GENCTRL_SRC_OSCULP32K | GCLK_GENCTRL_DIVSEL;
  while (GCLK->STATUS.bit.SYNCBUSY) {
  }
  GCLK->CLKCTRL.reg = GCLK_CLKCTRL_ID_WDT | GCLK_CLKCTRL_CLKEN | GCLK_CLKCTRL_GEN_GCLK2;
  while (GCLK->STATUS.bit.SYNCBUSY) {
  }
  WDT->CONFIG.reg = WDT_CONFIG_PER_512;  // 512 cycles of 1.024 kHz: WATCHDOG_MS
  while (WDT->STATUS.bit.SYNCBUSY) {  // CONFIG crosses into the 1 kHz domain: enable only once it has landed
  }
  WDT->CTRL.reg = WDT_CTRL_ENABLE;
  while (WDT->STATUS.bit.SYNCBUSY) {
  }
}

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

static void watchdog_feed() {
  if (!WDT->STATUS.bit.SYNCBUSY) WDT->CLEAR.reg = WDT_CLEAR_CLEAR_KEY;  // a clear still syncing counts already
}

void setup() {
  pinMode(MODE_PIN, INPUT_PULLUP);
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(USB_BAUD);
  dxl.begin(DXL_BAUD);
  dxl.setPortProtocolVersion(2.0);

  sync_read.packet.p_buf = packet_buf;
  sync_read.packet.buf_capacity = sizeof packet_buf;
  sync_read.packet.is_completed = false;
  sync_read.addr = glove1::ADDR_PRESENT_CURRENT;
  sync_read.addr_length = sizeof(StateBlock);
  sync_read.p_xels = read_xels;
  sync_read.xel_count = NUM_JOINTS;
  sync_write.packet.p_buf = nullptr;
  sync_write.packet.is_completed = false;
  sync_write.addr = glove1::ADDR_GOAL_CURRENT;
  sync_write.addr_length = sizeof(int16_t);
  sync_write.p_xels = write_xels;
  sync_write.xel_count = NUM_JOINTS;
  for (int j = 0; j < NUM_JOINTS; j++) {
    read_xels[j].id = write_xels[j].id = JOINTS[j].id;
    read_xels[j].p_recv_buf = (uint8_t *)&state_block[j];
    write_xels[j].p_data = (uint8_t *)&goal_block[j];
  }
  sync_read.is_info_changed = sync_write.is_info_changed = true;

  // The mode jumper is read here, at boot only. Nothing the host sends can change the cap afterwards.
  static glove1::Controller the_controller(bus, execution_jumper());
  controller = &the_controller;
  controller->begin(millis());
  next_tick_ms = millis() + CONTROL_PERIOD_MS;
  watchdog_begin();
}

void loop() {
  watchdog_feed();
  // At most one line and SERIAL_BYTES_PER_PASS bytes per pass: a host that writes faster than this reads, or streams
  // bytes with no newline, cannot keep loop() from tick() and the link timeout.
  if (controller->pump(Serial, millis(), reply, sizeof reply)) Serial.println(reply);
  const uint32_t now = millis();
  if ((int32_t)(now - next_tick_ms) >= 0) {
    next_tick_ms += CONTROL_PERIOD_MS;
    if ((int32_t)(now - next_tick_ms) >= 0) next_tick_ms = now + CONTROL_PERIOD_MS;  // fell behind: do not burst
    controller->tick(now);
    digitalWrite(LED_BUILTIN, controller->enabled() ? HIGH : LOW);
  }
}
