#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "controller.h"

#include <math.h>
#include <string.h>

namespace glove1 {

namespace {

const double DEG_PER_COUNT = 360.0 / COUNTS_PER_REV;
const int BUS_ERROR_LIMIT = 3;  // consecutive failed frames before the joints are released
const int16_t ZERO_MA[NUM_JOINTS] = {};

void put(char *&p, char *end, const char *s) {
  while (*s && p < end) *p++ = *s++;
}

void put_n(char *&p, char *end, const char *s, size_t n) {
  for (size_t i = 0; i < n && p < end; i++) *p++ = s[i];
}

void put_uint(char *&p, char *end, unsigned long v) {
  char tmp[24];  // 20 digits hold a 64-bit unsigned long on the host
  int n = 0;
  do {
    tmp[n++] = (char)('0' + v % 10);
    v /= 10;
  } while (v && n < (int)sizeof tmp);
  while (n && p < end) *p++ = tmp[--n];
}

void put_int(char *&p, char *end, long v) {
  unsigned long u = v < 0 ? 0UL - (unsigned long)v : (unsigned long)v;  // avoids UB on LONG_MIN
  if (v < 0 && p < end) *p++ = '-';
  put_uint(p, end, u);
}

// Two decimals, rounded half away from zero; the Python simulator formats the same way.
void put_fixed2(char *&p, char *end, double v) {
  if (!(v > -2.0e7 && v < 2.0e7)) {  // NaN, inf or out of 32-bit fixed-point range: avoid UB
    put(p, end, "nan");
    return;
  }
  long c = (long)(v * 100.0 + (v >= 0.0 ? 0.5 : -0.5));
  if (c < 0 && p < end) *p++ = '-';
  unsigned long u = c < 0 ? 0UL - (unsigned long)c : (unsigned long)c;
  put_uint(p, end, u / 100);
  if (p < end) *p++ = '.';
  if (p < end) *p++ = (char)('0' + (u % 100) / 10);
  if (p < end) *p++ = (char)('0' + u % 10);
}

bool blank(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ','; }

// One number: [+-]digits[.digits], ended by a blank or the end of the line, |v| < 1e6.
bool number(const char *&s, double &out) {
  while (blank(*s)) s++;
  const char *p = s;
  double sign = 1.0, v = 0.0, scale = 1.0;
  if (*p == '+' || *p == '-') sign = *p++ == '-' ? -1.0 : 1.0;
  int digits = 0;
  for (; *p >= '0' && *p <= '9'; p++, digits++) v = v * 10.0 + (*p - '0');
  if (*p == '.')
    for (p++; *p >= '0' && *p <= '9'; p++, digits++) v += (*p - '0') * (scale *= 0.1);
  if (!digits || (*p && !blank(*p)) || v >= 1.0e6) return false;
  out = sign * v;
  s = p;
  return true;
}

bool at_end(const char *s) {
  while (blank(*s)) s++;
  return !*s;
}

const size_t MAX_V_SEQ_LEN = 64;

bool is_ascii_alnum(char c) {
  const unsigned char u = (unsigned char)c;
  return (u >= '0' && u <= '9') || (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z');
}

// One ASCII alphanumeric sync tag (1..MAX_V_SEQ_LEN chars) and nothing after it (NEON-R17-1).
bool alnum_token(const char *s, const char *&start, size_t &len) {
  while (blank(*s)) s++;
  start = s;
  while (is_ascii_alnum(*s)) s++;
  len = (size_t)(s - start);
  return len > 0 && len <= MAX_V_SEQ_LEN && at_end(s);
}

// Exactly NUM_JOINTS numbers and nothing after them.
bool numbers(const char *s, double *out) {
  for (int j = 0; j < NUM_JOINTS; j++)
    if (!number(s, out[j])) return false;
  return at_end(s);
}

// One signed/unsigned ASCII integer without decimal point, ended by a blank or end of line, |v| < 1e6.
bool integer(const char *&s, int32_t &out) {
  while (blank(*s)) s++;
  const char *p = s;
  int32_t sign = 1;
  if (*p == '+' || *p == '-') sign = *p++ == '-' ? -1 : 1;
  int digits = 0;
  int32_t v = 0;
  for (; *p >= '0' && *p <= '9'; p++, digits++) {
    if (v < 1000000) v = v * 10 + (*p - '0');
  }
  if (!digits || (*p && !blank(*p)) || v >= 1000000) return false;
  out = sign * v;
  s = p;
  return true;
}

// Exactly NUM_JOINTS integer counts and nothing after them.
bool integers(const char *s, int32_t *out) {
  for (int j = 0; j < NUM_JOINTS; j++)
    if (!integer(s, out[j])) return false;
  return at_end(s);
}

double clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

}  // namespace

Controller::Controller(Bus &bus, bool execution_mode)
    : bus_(bus),
      execution_(execution_mode),
      cap_ma_(execution_mode ? EXEC_CURRENT_CAP_MA : WORN_CURRENT_CAP_MA),
      enabled_(false),
      fault_(false),
      position_mode_(false),
      fresh_(false),
      homed_(false),
      reason_("boot"),
      last_cmd_ms_(0),
      last_tick_ms_(0),
      last_read_ms_(0),
      bus_errors_(0) {
  for (int j = 0; j < NUM_JOINTS; j++) {
    zero_[j] = pos_[j] = HOME_COUNTS;
    angle_[j] = rate_[j] = want_ma_[j] = goal_[j] = target_[j] = 0.0;
    measured_ma_[j] = 0;
    off_[j] = false;
  }
}

// One servo: torque off, its bus watchdog cleared, Return Delay Time RETURN_DELAY_2US, Drive Mode 0, current mode with Current Limit = cap, Goal Current
// 0, all read back. A tripped watchdog makes Goal Current read-only, so it is cleared first. Drive Mode 0 counts up
// anticlockwise facing the horn, as the joint signs assume, and does not let a goal write switch torque on. The
// limit goes before the mode, because a change of mode sets Goal Current to the Current Limit (e-manual, Operating
// Mode(11)). The EEPROM registers are written only when they read wrong, so that enabling does not wear them.
bool Controller::configure(uint8_t id) {
  bus_.pet_watchdog();
  uint32_t delay = 0xFF, drive = 99, mode = 99, limit = 0xFFFF, goal = 0xFFFF;
  auto read_back = [&]() {
    return bus_.read(id, ADDR_RETURN_DELAY_TIME, 1, delay) && bus_.read(id, ADDR_DRIVE_MODE, 1, drive) &&
           bus_.read(id, ADDR_OPERATING_MODE, 1, mode) && bus_.read(id, ADDR_CURRENT_LIMIT, 2, limit);
  };
  auto right = [&]() {
    return delay == RETURN_DELAY_2US && drive == 0 && mode == MODE_CURRENT && limit == (uint32_t)cap_ma_;
  };
  bool ok = bus_.write(id, ADDR_TORQUE_ENABLE, 0, 1) && bus_.write(id, ADDR_BUS_WATCHDOG, 0, 1) && read_back();
  if (ok && !right()) {
    // Write only EEPROM registers that actually differ, keeping CURRENT_LIMIT before OPERATING_MODE (GLOVE1-FWA-3).
    if (delay != RETURN_DELAY_2US) ok = ok && bus_.write(id, ADDR_RETURN_DELAY_TIME, RETURN_DELAY_2US, 1);
    if (drive != 0) ok = ok && bus_.write(id, ADDR_DRIVE_MODE, 0, 1);
    if (limit != (uint32_t)cap_ma_) ok = ok && bus_.write(id, ADDR_CURRENT_LIMIT, (uint32_t)cap_ma_, 2);
    if (mode != MODE_CURRENT) ok = ok && bus_.write(id, ADDR_OPERATING_MODE, MODE_CURRENT, 1);
    ok = ok && read_back();
  }
  // A servo latched in shutdown (overload, overheat, voltage) acknowledges Torque Enable 1 and stays limp: refuse it.
  uint32_t hw = 0xFF;
  ok = ok && bus_.write(id, ADDR_GOAL_CURRENT, 0, 2) && bus_.read(id, ADDR_GOAL_CURRENT, 2, goal) &&
       bus_.read(id, ADDR_HARDWARE_ERROR_STATUS, 1, hw);
  return ok && right() && goal == 0 && hw == 0;
}

// After a reset the hub may still be on, with servos enabled and holding their last goal. Every goal goes to zero in
// one frame first, and a servo whose configure() fails stays marked off, as after a release: tick() asks it for
// torque-off again and polls nobody until it confirms, so a servo that cannot hear is stopped by its own bus watchdog.
bool Controller::begin(uint32_t now_ms) {
  enabled_ = false;
  fault_ = false;
  position_mode_ = false;
  fresh_ = false;
  homed_ = false;
  bus_errors_ = 0;
  line_len_ = 0;
  overlong_ = false;
  bad_byte_ = false;
  for (int j = 0; j < NUM_JOINTS; j++) {
    zero_[j] = pos_[j] = HOME_COUNTS;
    angle_[j] = rate_[j] = want_ma_[j] = goal_[j] = target_[j] = 0.0;
    measured_ma_[j] = 0;
    off_[j] = false;
  }
  bus_.write_currents(ZERO_MA);
  for (int j = 0; j < NUM_JOINTS; j++) {
    off_[j] = !configure(JOINTS[j].id);
    if (off_[j]) fault_ = true;
  }
  reason_ = fault_ ? "fault" : "boot";
  now_ms = bus_.now_ms(now_ms);
  last_cmd_ms_ = last_tick_ms_ = last_read_ms_ = now_ms;
  tick(now_ms);  // read the angles once, so the first state line is a reading
  return !fault_;
}

double Controller::limit(int j, double want, double deg) const {
  if (j < 0 || j >= NUM_JOINTS || !(want == want) || !(deg == deg)) return 0.0;  // OOB index or NaN
  double ma = clamp(want, -(double)cap_ma_, (double)cap_ma_);
  if ((deg >= JOINTS[j].hi && ma > 0.0) || (deg <= JOINTS[j].lo && ma < 0.0)) ma = 0.0;  // never push further out
  return ma;
}

void Controller::check_link_timeout(uint32_t now_ms) {
  if (enabled_ && (int32_t)(now_ms - last_cmd_ms_) > LINK_TIMEOUT_MS) release("link");
}

void Controller::release(const char *reason) {
  bus_.pet_watchdog();
  bus_.write_currents(ZERO_MA);  // one frame, no reply: every goal to zero whatever becomes of the writes below
  bool pending = false;
  for (int j = 0; j < NUM_JOINTS; j++) {
    off_[j] = !bus_.write(JOINTS[j].id, ADDR_TORQUE_ENABLE, 0, 1);  // tick() retries
    pending = pending || off_[j];
  }
  if (pending) fresh_ = false;
  enabled_ = false;
  reason_ = reason;
  for (int j = 0; j < NUM_JOINTS; j++) want_ma_[j] = 0.0;
}

// One Sync Read of every servo: angles, rates over dt (0 when dt is 0), measured currents. False if any servo failed.
bool Controller::read_angles(double dt) {
  int32_t position[NUM_JOINTS];
  if (!bus_.read_state(position, measured_ma_)) {
    fresh_ = false;
    return false;
  }
  fresh_ = true;
  for (int j = 0; j < NUM_JOINTS; j++) {
    pos_[j] = position[j];
    const double deg = JOINTS[j].sign * ((double)position[j] - (double)zero_[j]) * DEG_PER_COUNT;
    rate_[j] = dt > 0.0 ? (deg - angle_[j]) / dt : 0.0;
    angle_[j] = deg;
  }
  return true;
}

void Controller::tick(uint32_t now_ms) {
  int32_t raw_dt_ms = (int32_t)(now_ms - last_tick_ms_);
  if (raw_dt_ms < 0) raw_dt_ms = 0;
  const double dt = (raw_dt_ms > 50 ? 50 : raw_dt_ms) / 1000.0;  // cap slew dt after a slow command (GLOVE1-FWA-12)
  last_tick_ms_ = now_ms;
  check_link_timeout(now_ms);

  // A servo that missed its torque-off is asked again every tick, and nobody is polled until it confirms: the
  // Sync Read would reset its bus watchdog, and with the bus quiet the watchdog stops it if the retries cannot.
  bool pending = false;
  for (int j = 0; j < NUM_JOINTS; j++) {
    if (off_[j]) off_[j] = !bus_.write(JOINTS[j].id, ADDR_TORQUE_ENABLE, 0, 1);
    pending = pending || off_[j];
  }
  fresh_ = false;
  if (pending) {
    if (bus_errors_ < BUS_ERROR_LIMIT) bus_errors_++;
    return;
  }

  // The rate is taken over the time since the last good read, so a read lost in between is no derivative kick.
  int32_t raw_read_ms = (int32_t)(now_ms - last_read_ms_);
  if (raw_read_ms < 0) raw_read_ms = 0;
  if (read_angles(raw_read_ms / 1000.0)) {
    last_read_ms_ = now_ms;
    if (bus_.hw_alert() && enabled_) {  // Protocol 2.0 Hardware Error Alert (0x80): release immediately (GLOVE1-FWA-1)
      fault_ = true;
      release("fault");
    }
  } else if (bus_.hw_alert() && enabled_) {  // Upstream servo set 0x80 before a downstream servo timed out
    fault_ = true;
    release("fault");
  } else {
    if (bus_errors_ < BUS_ERROR_LIMIT) bus_errors_++;
    if (bus_errors_ >= BUS_ERROR_LIMIT && enabled_) {
      release("bus");
    }
  }
  if (!enabled_) {
    if (fresh_) bus_errors_ = 0;
    return;
  }
  if (!fresh_) {  // nothing is driven from an angle this tick did not read: the range rule needs the real pose
    bus_.write_currents(ZERO_MA);
    return;
  }

  int16_t out[NUM_JOINTS];
  for (int j = 0; j < NUM_JOINTS; j++) {
    double want = want_ma_[j];
    if (position_mode_) {
      const double step = SLEW_DEG_PER_S * dt;
      target_[j] += clamp(goal_[j] - target_[j], -step, step);
      want = POSITION_KP_MA_PER_DEG * (target_[j] - angle_[j]) - POSITION_KD_MA_PER_DEG_S * rate_[j];
    }
    const double ma = limit(j, want, angle_[j]);
    out[j] = (int16_t)(JOINTS[j].sign * (long)(ma + (ma >= 0.0 ? 0.5 : -0.5)));
  }
  if (bus_.write_currents(out))
    bus_errors_ = 0;
  else {
    if (bus_errors_ < BUS_ERROR_LIMIT) bus_errors_++;
    if (bus_errors_ >= BUS_ERROR_LIMIT) release("bus");
  }
}

void Controller::state_line(uint32_t now_ms, char *reply, size_t cap) const {
  if (!reply || cap == 0) return;
  char *p = reply, *end = reply + cap - 1;
  put(p, end, "S ");
  put_uint(p, end, (unsigned long)now_ms);
  put(p, end, enabled_ ? " 1" : " 0");
  put(p, end, fresh_ ? " 1" : " 0");
  for (int j = 0; j < NUM_JOINTS; j++) {
    put(p, end, " ");
    put_fixed2(p, end, angle_[j]);
  }
  for (int j = 0; j < NUM_JOINTS; j++) {
    put(p, end, " ");
    put_int(p, end, JOINTS[j].sign * measured_ma_[j]);
  }
  *p = 0;
}

bool Controller::feed(char c, uint32_t now_ms, char *reply, size_t cap) {
  if (c != '\n') {
    if (c == '\0') {
      bad_byte_ = true;  // a NUL would truncate the line and run its prefix (GLOVE1-FWA-4)
    } else if (line_len_ + 1 < sizeof line_) {
      line_[line_len_++] = c;
    } else {
      overlong_ = true;
    }
    return false;
  }
  line_[line_len_] = 0;
  const bool overlong = overlong_;
  const bool bad_byte = bad_byte_;
  line_len_ = 0;
  overlong_ = false;
  bad_byte_ = false;
  char scratch[1];
  if (!reply || cap == 0) {
    reply = scratch;
    cap = 1;
  }
  if (overlong) {
    check_link_timeout(bus_.now_ms(now_ms));
    char *p = reply;
    put(p, reply + cap - 1, "ERR line too long");
    *p = 0;
  } else if (bad_byte) {
    check_link_timeout(bus_.now_ms(now_ms));
    char *p = reply;
    put(p, reply + cap - 1, "ERR bad byte in line");
    *p = 0;
  } else {
    handle(line_, now_ms, reply, cap);
  }
  return true;
}

bool Controller::handle(const char *line, uint32_t now_ms, char *reply, size_t cap) {
  // Sample live clock ONCE at entry so a 1 ms millis() tick mid-handle() cannot emit inconsistent
  // `en=1 age_ms=101` or stamp last_cmd_ms_ past LINK_TIMEOUT_MS without releasing (DEEP-G1-M02, safety S2).
  const uint32_t entry_ms = bus_.now_ms(now_ms);
  check_link_timeout(entry_ms);
  char scratch[1];
  if (!reply || cap == 0) {
    reply = scratch;
    cap = 1;
  }
  if (!line) line = "";
  char *p = reply, *end = reply + cap - 1;
  size_t line_len = 0;
  while (line_len < sizeof line_ && line[line_len] != '\0') line_len++;
  if (line_len >= sizeof line_) {
    put(p, end, "ERR line too long");
    *p = 0;
    return false;
  }
  while (blank(*line)) line++;
  const char cmd = *line;
  const char *args = cmd ? line + 1 : line;
  bool ok = true, state = false;
  double v[NUM_JOINTS];

  if (cmd && !blank(*args) && *args) {
    ok = false;
    put(p, end, "ERR unknown command");
  } else if (cmd == 'V') {
    const char *seq = nullptr;
    size_t seq_len = 0;
    if (at_end(args)) {
      put(p, end, "OK " GLOVE1_NAME " " GLOVE1_VERSION " " GLOVE1_SERVO);
      put(p, end, execution_ ? " execution cap_ma=" : " worn cap_ma=");
      put_int(p, end, cap_ma_);
    } else if (alnum_token(args, seq, seq_len)) {
      put(p, end, "OK " GLOVE1_NAME " " GLOVE1_VERSION " " GLOVE1_SERVO);
      put(p, end, execution_ ? " execution cap_ma=" : " worn cap_ma=");
      put_int(p, end, cap_ma_);
      put(p, end, " ");
      put_n(p, end, seq, seq_len);
    } else {
      ok = false;
      put(p, end, "ERR unknown command");
    }
  } else if (cmd == 'H' && at_end(args)) {
    state = true;
  } else if (cmd == 'X' && at_end(args)) {
    release("stop");
    put(p, end, "OK");
  } else if (cmd == 'E' && at_end(args)) {
    // Every servo again: its power may have come up after the controller's, or a servo been swapped.
    // Zero all Goal Currents in one broadcast frame first so a re-entrant E while enabled never leaves later servos driving.
    enabled_ = false;
    fault_ = false;
    bus_.write_currents(ZERO_MA);
    for (int j = 0; j < NUM_JOINTS; j++) {
      if (configure(JOINTS[j].id))
        off_[j] = false;
      else
        fault_ = true;
    }
    if (fault_) {
      release("fault");
      ok = false;
      put(p, end, "ERR fault: a servo did not confirm its setup or reports a hardware error");
    } else if (!read_angles(0.0)) {  // the pose the goals start from, and the one E answers with, is read now
      if (bus_.hw_alert()) {
        fault_ = true;
        release("fault");
        ok = false;
        put(p, end, "ERR fault: a servo reports a hardware error");
      } else {
        release("bus");
        ok = false;
        put(p, end, "ERR bus: the servos' angles could not be read");
      }
    } else if (bus_.hw_alert()) {
      fault_ = true;
      release("fault");
      ok = false;
      put(p, end, "ERR fault: a servo reports a hardware error");
    } else {
      last_read_ms_ = bus_.now_ms(entry_ms);
      bool on = true;
      for (int j = 0; j < NUM_JOINTS; j++) {  // Goal Current reads 0 on every servo before any torque comes on
        bus_.pet_watchdog();
        want_ma_[j] = 0.0;
        goal_[j] = target_[j] = angle_[j];
        const uint8_t id = JOINTS[j].id;
        on = on && bus_.write(id, ADDR_BUS_WATCHDOG, SERVO_BUS_WATCHDOG_MS / 20, 1);
        on = on && bus_.write(id, ADDR_TORQUE_ENABLE, 1, 1);
        uint32_t torque = 0;
        on = on && bus_.read(id, ADDR_TORQUE_ENABLE, 1, torque) && torque == 1;  // acknowledged is not switched on
      }
      position_mode_ = false;
      if (on) {
        enabled_ = true;
        bus_errors_ = 0;
        reason_ = "none";
        state = true;
      } else {
        release("bus");
        ok = false;
        put(p, end, "ERR bus: a servo did not take the enable");
      }
    }
  } else if (cmd == 'T' || cmd == 'P') {
    if (!numbers(args, v)) {
      ok = false;
      put(p, end, "ERR need 13 numbers");
    } else if (!enabled_) {
      ok = false;
      put(p, end, "ERR disabled: ");
      put(p, end, reason_);
    } else {
      for (int j = 0; j < NUM_JOINTS; j++) {
        if (cmd == 'T') {
          want_ma_[j] = v[j];
        } else {
          goal_[j] = clamp(v[j], JOINTS[j].lo, JOINTS[j].hi);
          if (!position_mode_) target_[j] = angle_[j];
        }
      }
      position_mode_ = cmd == 'P';
      state = true;
    }
  } else if (cmd == 'Q' && at_end(args)) {
    put(p, end, enabled_ ? "OK en=1 reason=" : "OK en=0 reason=");
    put(p, end, reason_);
    put(p, end, execution_ ? " mode=execution cap_ma=" : " mode=worn cap_ma=");
    put_int(p, end, cap_ma_);
    put(p, end, " age_ms=");
    put_uint(p, end, (unsigned long)(uint32_t)(entry_ms - last_cmd_ms_));
    put(p, end, fresh_ ? " bus=ok" : " bus=down");
    put(p, end, " read_us=");
    put_uint(p, end, (unsigned long)bus_.read_us());
    put(p, end, " bus_err=");
    put_int(p, end, bus_errors_);
    put(p, end, homed_ ? " homed=1" : " homed=0");
  } else if (cmd == 'L' && at_end(args)) {
    put(p, end, "OK");
    for (int j = 0; j < NUM_JOINTS; j++) {
      put(p, end, " ");
      put(p, end, JOINTS[j].name);
      put(p, end, "=");
      put_fixed2(p, end, JOINTS[j].lo);
      put(p, end, ":");
      put_fixed2(p, end, JOINTS[j].hi);
    }
  } else if (cmd == 'Z') {
    const char *q = args;
    while (blank(*q)) q++;
    const bool list = *q == '?' && at_end(q + 1);
    if (!list && enabled_) {
      ok = false;
      put(p, end, "ERR release the joints first (X)");
    } else if (!list) {
      int32_t zero[NUM_JOINTS];
      uint32_t raw = 0;
      const bool given = !at_end(args);
      bool bus_down = false;
      ok = given ? integers(args, zero) : true;
      if (!given) {
        // Safety S2 / Decision F3 (CARBON-R9-1): while any servo has an unconfirmed torque-off
        // pending, keep the bus silent so bare Z neither resets the XL330 Bus Watchdog nor
        // captures home on a still-driving joint while Q reports bus=down.
        for (int j = 0; j < NUM_JOINTS; j++) {
          if (off_[j]) {
            bus_down = true;
            ok = false;
            break;
          }
        }
      }
      for (int j = 0; ok && j < NUM_JOINTS; j++) {
        if (!given) {
          if (!bus_.read(JOINTS[j].id, ADDR_PRESENT_POSITION, 4, raw)) {
            bus_down = true;
            ok = false;
            break;
          }
          zero[j] = (int32_t)raw;
        }
        ok = ok && zero[j] >= HOME_COUNTS - ZERO_TRIM_LIMIT_COUNTS && zero[j] <= HOME_COUNTS + ZERO_TRIM_LIMIT_COUNTS;
      }
      if (ok) {
        homed_ = true;
        for (int j = 0; j < NUM_JOINTS; j++) {
          zero_[j] = zero[j];
          if (given) {
            if (fresh_) angle_[j] = JOINTS[j].sign * ((double)pos_[j] - (double)zero_[j]) * DEG_PER_COUNT;
          } else {
            pos_[j] = zero[j];
            angle_[j] = 0.0;
          }
          rate_[j] = 0.0;
        }
      } else if (bus_down) {
        fresh_ = false;
        put(p, end, "ERR home: servo bus down");
      } else {
        put(p, end, "ERR home must be 13 counts within the trim limit of mid travel");
      }
    }
    if (ok) {
      put(p, end, "OK");
      for (int j = 0; j < NUM_JOINTS; j++) {
        put(p, end, " ");
        put_int(p, end, zero_[j]);
      }
    }
  } else {
    ok = false;
    put(p, end, "ERR unknown command");
  }
  *p = 0;
  // Only E performs multi-millisecond blocking servo EEPROM/enable setup and refreshes done_ms after completion;
  // every other command uses the single entry_ms snapshot validated by check_link_timeout() (DEEP-G1-M02).
  const uint32_t done_ms = (cmd == 'E' && ok) ? bus_.now_ms(entry_ms) : entry_ms;
  if (ok) last_cmd_ms_ = done_ms;
  if (ok && state) state_line(done_ms, reply, cap);
  return ok;
}

}  // namespace glove1
