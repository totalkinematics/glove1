// glove1 controller: command protocol and safety rules (docs/decisions.md F1-F6, docs/safety.md).
// Hardware-free: the sketch passes in a Bus that talks to the servos; the host tests pass a fake.
//
// The host never talks to a servo. Every current that reaches one goes through limit() here:
//   - it is clamped to the mode's cap (WORN_CURRENT_CAP_MA or EXEC_CURRENT_CAP_MA: 0.07 or 0.10 N.m);
//   - it is zeroed if it would push a joint further past its range;
// and begin() and every E write the same cap into each servo's own Current Limit, so the servo refuses more,
// and zero its Goal Current before torque comes on. A release zeroes every goal in one frame, then switches each
// servo's torque off and retries any servo that missed it every tick, polling nobody meanwhile so that servo's
// own bus watchdog runs out. With no valid command for LINK_TIMEOUT_MS every joint is released until E.
//
// Commands, one per line; values are in joint order G01..G13:
//   V [seq]           name, version, servo, mode, cap (echoes optional alphanumeric seq tag for link resync)
//   E                 configure every servo again, then enable torque (needed after boot, X, or a release)
//   X                 release: torque off on every joint
//   H                 heartbeat
//   T <13 x mA>       joint currents (torque); all-or-nothing
//   P <13 x deg>      joint position goals, held by the PD loop here; all-or-nothing
//   Q                 enabled (en), release reason (reason), mode (mode), cap (cap_ma), ms since the last command
//                     (age_ms), servo bus ok or down (bus), us the last state read took (read_us), consecutive bus
//                     errors (bus_err), home set since boot (homed)
//   L                 joint limits
//   Z                 take the present pose as home (disabled only); Z <13 x counts> sets it; Z ? lists it
// T, P, H and E answer with the state line:  S <ms> <enabled> <fresh> <13 x deg> <13 x mA measured>
// Anything else answers "OK ..." or "ERR ...". Only an accepted command counts against the link timeout.
#pragma once

#include <stdint.h>

#include "../config.h"

namespace glove1 {

// Format a finite double with two decimals rounded half away from zero, or "nan" outside (-2e7, 2e7).
void put_fixed2(char *&p, char *end, double v);

// XL330 control table (ROBOTIS e-manual).
enum : uint16_t {
  ADDR_RETURN_DELAY_TIME = 9,
  ADDR_DRIVE_MODE = 10,
  ADDR_OPERATING_MODE = 11,
  ADDR_CURRENT_LIMIT = 38,
  ADDR_TORQUE_ENABLE = 64,
  ADDR_HARDWARE_ERROR_STATUS = 70,
  ADDR_BUS_WATCHDOG = 98,
  ADDR_GOAL_CURRENT = 102,
  ADDR_PRESENT_CURRENT = 126,
  ADDR_PRESENT_POSITION = 132,
};
const uint32_t MODE_CURRENT = 0;
// Return Delay Time (9), in 2 us units: each servo's wait before its status packet. The factory 250 (500 us) makes a
// 13-servo Sync Read plus Sync Write 10.03 ms on the wire, the whole tick; 5 (10 us) makes it 3.66 ms and still leaves
// the controller's half-duplex port time to turn round. docs/calibration.md section 4 times the real read (Q read_us).
const uint32_t RETURN_DELAY_2US = 5;
// Bytes one pass of the sketch's loop() may take from USB. A host streaming bytes with no newline would otherwise keep
// loop() reading and never reach tick(), so the link timeout could not release (Neon review 2026-12-02, M20).
const int SERIAL_BYTES_PER_PASS = 256;
const int32_t HOME_COUNTS = COUNTS_PER_REV / 2;  // horns are fitted at mid travel in the home jig

class Bus {
 public:
  virtual ~Bus() {}
  virtual bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t size) = 0;
  virtual bool read(uint8_t id, uint16_t addr, uint8_t size, uint32_t &value) = 0;
  // One frame each, every control tick, for all joints in order.
  virtual bool read_state(int32_t *position, int16_t *current_ma) = 0;
  virtual bool write_currents(const int16_t *current_ma) = 0;
  // True if any servo's status packet in the last read_state() carried Protocol 2.0 Hardware Error Alert (0x80).
  virtual bool hw_alert() const { return false; }
  // Microseconds the last read_state() took, for the bench; 0 where nothing measures it.
  virtual uint32_t read_us() const { return 0; }
  // Live millisecond clock for stamping completion of slow commands (E); returns fallback_ms on host fakes without one.
  virtual uint32_t now_ms(uint32_t fallback_ms) const { return fallback_ms; }
  // Feed the hardware watchdog during multi-servo configuration, enable, and release loops.
  virtual void pet_watchdog() {}
};

class Controller {
 public:
  Controller(Bus &bus, bool execution_mode);
  // Zero every goal in one frame, then configure() every servo. False, with a fault that refuses E until a later E
  // configures them all, if any servo does not confirm; that servo's torque-off is retried every tick, as after X.
  bool begin(uint32_t now_ms);
  // Handle one command line; write a reply without a newline. True if it was accepted.
  bool handle(const char *line, uint32_t now_ms, char *reply, uint32_t cap);
  // Take one byte from the host. True when a line has ended and `reply` holds its answer. A line too long for the
  // buffer is dropped whole, its end included: it is answered with an error and nothing in it is handled.
  bool feed(char c, uint32_t now_ms, char *reply, uint32_t cap);
  // Take bytes from `in` (anything with available() and read(), such as Serial) until a line ends or
  // SERIAL_BYTES_PER_PASS have been taken. True when `reply` holds that line's answer. Call once per loop pass.
  template <class Source>
  bool pump(Source &in, uint32_t now_ms, char *reply, uint32_t cap) {
    for (int n = 0; n < SERIAL_BYTES_PER_PASS && in.available() > 0; n++) {
      const int c = in.read();
      if (c < 0) break;
      if (feed((char)c, now_ms, reply, cap)) return true;
    }
    return false;
  }
  // Call every CONTROL_PERIOD_MS: link timeout, read, limit, write.
  void tick(uint32_t now_ms);

  bool enabled() const { return enabled_; }
  bool fault() const { return fault_; }
  bool homed() const { return homed_; }
  const char *reason() const { return reason_; }
  int cap_ma() const { return cap_ma_; }
  double angle(int j) const { return angle_[j]; }
  // The current (mA, joint sign) that may be sent to joint j when `want` is asked for at angle `deg`.
  double limit(int j, double want, double deg) const;

 private:
  bool configure(uint8_t id);
  bool read_angles(double dt);
  void check_link_timeout(uint32_t now_ms);
  void release(const char *reason);
  void state_line(uint32_t now_ms, char *reply, uint32_t cap) const;

  Bus &bus_;
  const bool execution_;
  const int cap_ma_;
  bool enabled_, fault_, position_mode_, fresh_, homed_;  // fresh_: last tick read every servo; homed_: Z succeeded since boot
  bool off_[NUM_JOINTS];                          // released, but its torque-off not yet confirmed
  const char *reason_;
  uint32_t last_cmd_ms_, last_tick_ms_, last_read_ms_;  // last_read_ms_: the last tick or E that read every servo
  int bus_errors_;
  int32_t zero_[NUM_JOINTS], pos_[NUM_JOINTS];
  double angle_[NUM_JOINTS], rate_[NUM_JOINTS];
  double want_ma_[NUM_JOINTS];              // T command
  double goal_[NUM_JOINTS], target_[NUM_JOINTS];  // P command and its slewed target
  int16_t measured_ma_[NUM_JOINTS];
  char line_[512];
  uint16_t line_len_ = 0;
  bool overlong_ = false;
  bool bad_byte_ = false;
  char scratch_ = 0;
};

}  // namespace glove1
