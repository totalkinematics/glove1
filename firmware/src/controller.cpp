#include "controller.h"

#include <math.h>
#include <string.h>

namespace glove1 {

namespace {

const double DEG_PER_COUNT = 360.0 / COUNTS_PER_REV;
const int BUS_ERROR_LIMIT = 3;  // consecutive failed frames before the joints are released

void put(char *&p, char *end, const char *s) {
  while (*s && p < end) *p++ = *s++;
}

void put_int(char *&p, char *end, long v) {
  char tmp[12];
  int n = 0;
  unsigned long u = v < 0 ? (unsigned long)(-v) : (unsigned long)v;
  do {
    tmp[n++] = (char)('0' + u % 10);
    u /= 10;
  } while (u);
  if (v < 0 && p < end) *p++ = '-';
  while (n && p < end) *p++ = tmp[--n];
}

// Two decimals, rounded half away from zero; the Python simulator formats the same way.
void put_fixed2(char *&p, char *end, double v) {
  long c = (long)(v * 100.0 + (v >= 0.0 ? 0.5 : -0.5));
  if (c < 0 && p < end) *p++ = '-';
  unsigned long u = c < 0 ? (unsigned long)(-c) : (unsigned long)c;
  put_int(p, end, (long)(u / 100));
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

// Exactly NUM_JOINTS numbers and nothing after them.
bool numbers(const char *s, double *out) {
  for (int j = 0; j < NUM_JOINTS; j++)
    if (!number(s, out[j])) return false;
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
      reason_("boot"),
      last_cmd_ms_(0),
      last_tick_ms_(0),
      bus_errors_(0) {
  for (int j = 0; j < NUM_JOINTS; j++) {
    zero_[j] = HOME_COUNTS;
    angle_[j] = rate_[j] = want_ma_[j] = goal_[j] = target_[j] = 0.0;
    measured_ma_[j] = 0;
  }
}

bool Controller::begin(uint32_t now_ms) {
  last_cmd_ms_ = last_tick_ms_ = now_ms;
  enabled_ = false;
  reason_ = "boot";
  fault_ = false;
  for (int j = 0; j < NUM_JOINTS; j++) {
    const uint8_t id = JOINTS[j].id;
    uint32_t mode = 99, limit = 0xFFFF;
    bool ok = bus_.write(id, ADDR_TORQUE_ENABLE, 0, 1);  // the two writes below need torque off
    ok = ok && bus_.write(id, ADDR_OPERATING_MODE, MODE_CURRENT, 1);
    ok = ok && bus_.write(id, ADDR_CURRENT_LIMIT, (uint32_t)cap_ma_, 2);
    ok = ok && bus_.read(id, ADDR_OPERATING_MODE, 1, mode) && bus_.read(id, ADDR_CURRENT_LIMIT, 2, limit);
    if (!ok || mode != MODE_CURRENT || limit != (uint32_t)cap_ma_) fault_ = true;
  }
  if (fault_) reason_ = "fault";
  return !fault_;
}

double Controller::limit(int j, double want, double deg) const {
  if (!(want == want)) return 0.0;  // NaN
  double ma = clamp(want, -(double)cap_ma_, (double)cap_ma_);
  if ((deg >= JOINTS[j].hi && ma > 0.0) || (deg <= JOINTS[j].lo && ma < 0.0)) ma = 0.0;  // never push further out
  return ma;
}

void Controller::release(const char *reason) {
  for (int j = 0; j < NUM_JOINTS; j++) bus_.write(JOINTS[j].id, ADDR_TORQUE_ENABLE, 0, 1);  // try every joint
  enabled_ = false;
  reason_ = reason;
  for (int j = 0; j < NUM_JOINTS; j++) want_ma_[j] = 0.0;
}

void Controller::tick(uint32_t now_ms) {
  const double dt = (now_ms - last_tick_ms_) / 1000.0;
  last_tick_ms_ = now_ms;
  if (enabled_ && now_ms - last_cmd_ms_ > LINK_TIMEOUT_MS) release("link");

  int32_t position[NUM_JOINTS];
  if (bus_.read_state(position, measured_ma_)) {
    bus_errors_ = 0;
    for (int j = 0; j < NUM_JOINTS; j++) {
      const double deg = JOINTS[j].sign * (position[j] - zero_[j]) * DEG_PER_COUNT;
      rate_[j] = dt > 0.0 ? (deg - angle_[j]) / dt : 0.0;
      angle_[j] = deg;
    }
  } else if (++bus_errors_ >= BUS_ERROR_LIMIT && enabled_) {
    release("bus");
  }
  if (!enabled_) return;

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
  if (!bus_.write_currents(out) && ++bus_errors_ >= BUS_ERROR_LIMIT) release("bus");
}

void Controller::state_line(uint32_t now_ms, char *reply, size_t cap) const {
  char *p = reply, *end = reply + cap - 1;
  put(p, end, "S ");
  put_int(p, end, (long)now_ms);
  put(p, end, enabled_ ? " 1" : " 0");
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

bool Controller::handle(const char *line, uint32_t now_ms, char *reply, size_t cap) {
  char *p = reply, *end = reply + cap - 1;
  while (blank(*line)) line++;
  const char cmd = *line;
  const char *args = cmd ? line + 1 : line;
  bool ok = true, state = false;
  double v[NUM_JOINTS];

  if (cmd && !blank(*args) && *args) {
    ok = false;
    put(p, end, "ERR unknown command");
  } else if (cmd == 'V' && at_end(args)) {
    put(p, end, "OK " GLOVE1_NAME " " GLOVE1_VERSION " " GLOVE1_SERVO);
    put(p, end, execution_ ? " execution cap_ma=" : " worn cap_ma=");
    put_int(p, end, cap_ma_);
  } else if (cmd == 'H' && at_end(args)) {
    state = true;
  } else if (cmd == 'X' && at_end(args)) {
    release("stop");
    put(p, end, "OK");
  } else if (cmd == 'E' && at_end(args)) {
    if (fault_) {
      ok = false;
      put(p, end, "ERR fault: a servo did not confirm its current limit");
    } else {
      bool on = true;
      for (int j = 0; j < NUM_JOINTS; j++) {
        want_ma_[j] = 0.0;
        goal_[j] = target_[j] = angle_[j];
        const uint8_t id = JOINTS[j].id;
        on = on && bus_.write(id, ADDR_BUS_WATCHDOG, 0, 1);  // clear a tripped watchdog, then arm it
        on = on && bus_.write(id, ADDR_BUS_WATCHDOG, SERVO_BUS_WATCHDOG_MS / 20, 1);
        on = on && bus_.write(id, ADDR_TORQUE_ENABLE, 1, 1);
      }
      position_mode_ = false;
      if (on) {
        enabled_ = true;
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
    put_int(p, end, (long)(now_ms - last_cmd_ms_));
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
      ok = given ? numbers(args, v) : true;
      for (int j = 0; ok && j < NUM_JOINTS; j++) {
        if (given) {
          zero[j] = (int32_t)v[j];
        } else {
          ok = bus_.read(JOINTS[j].id, ADDR_PRESENT_POSITION, 4, raw);
          zero[j] = (int32_t)raw;
        }
        ok = ok && zero[j] >= HOME_COUNTS - ZERO_TRIM_LIMIT_COUNTS && zero[j] <= HOME_COUNTS + ZERO_TRIM_LIMIT_COUNTS;
      }
      if (ok)
        for (int j = 0; j < NUM_JOINTS; j++) zero_[j] = zero[j];
      else
        put(p, end, "ERR home must be 13 counts within the trim limit of mid travel");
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
  if (ok) last_cmd_ms_ = now_ms;
  if (ok && state) state_line(now_ms, reply, cap);
  return ok;
}

}  // namespace glove1
