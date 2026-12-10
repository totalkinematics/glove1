// Host tests for the controller core (docs/safety.md S1, S2; decisions F1-F6). Build: see tests/test_firmware.py.
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../firmware/src/dxl2.h"
#include "../firmware/src/serial_tx.hpp"
#include "fake_bus.hpp"

using glove1::Controller;

static int failures = 0;
#define CHECK(cond) \
  do { \
    if (!(cond)) { \
      failures++; \
      printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); \
    } \
  } while (0)

static char reply[512];

struct Rig {
  FakeBus bus;
  Controller c;
  uint32_t now = 1000;
  explicit Rig(bool execution = false) : c(bus, execution) {}
  bool cmd(const char *line) { return c.handle(line, now, reply, sizeof reply); }
  void run(uint32_t ms) {  // tick every control period
    for (uint32_t t = 0; t < ms; t += CONTROL_PERIOD_MS) {
      now += CONTROL_PERIOD_MS;
      bus.advance(CONTROL_PERIOD_MS);
      c.tick(now);
    }
  }
  int torque_on() const {
    int n = 0;
    for (auto &s : bus.servo) n += s.torque ? 1 : 0;
    return n;
  }
  void all(const char *head, double value, char *out) const {
    int n = snprintf(out, 256, "%s", head);
    for (int j = 0; j < NUM_JOINTS; j++) n += snprintf(out + n, 256 - n, " %.1f", value);
  }
};

static void test_begin_configures_every_servo() {
  Rig r;
  CHECK(r.c.begin(r.now) && !r.c.fault() && !r.c.enabled());
  for (auto &s : r.bus.servo) CHECK(s.mode == glove1::MODE_CURRENT && s.current_limit == WORN_CURRENT_CAP_MA && !s.torque);
  for (auto &s : r.bus.servo) CHECK(s.return_delay == glove1::RETURN_DELAY_2US);  // Neon review 2026-12-02, C1
  char want[64];
  snprintf(want, sizeof want, "worn cap_ma=%d", WORN_CURRENT_CAP_MA);
  CHECK(r.cmd("V") && strstr(reply, want));
  Rig e(true);
  CHECK(e.c.begin(e.now));
  for (auto &s : e.bus.servo) CHECK(s.current_limit == EXEC_CURRENT_CAP_MA);
  CHECK(WORN_CURRENT_CAP_MA < EXEC_CURRENT_CAP_MA && EXEC_CURRENT_CAP_MA < 1470);  // under the stall current
}

static void test_a_servo_that_does_not_confirm_blocks_enable() {
  Rig r;
  r.bus.dead = 4;
  CHECK(!r.c.begin(r.now) && r.c.fault());
  CHECK(!r.cmd("E") && strstr(reply, "ERR fault"));
  r.run(200);
  CHECK(r.torque_on() == 0 && !r.c.enabled());
}

static void test_torque_never_comes_on_before_a_zero_goal() {  // review 2026-12-01, G1-05
  Rig r;  // factory servos: a mode change sets Goal Current to the Current Limit
  CHECK(r.c.begin(r.now));
  for (auto &s : r.bus.servo) CHECK(s.goal == 0 && s.current_limit == WORN_CURRENT_CAP_MA);
  for (auto &s : r.bus.servo) s.goal = WORN_CURRENT_CAP_MA;  // whatever a servo last held
  CHECK(r.cmd("E"));
  for (auto &s : r.bus.servo) CHECK(s.driving() && s.goal == 0);  // before the first tick writes anything
  char line[256];
  r.all("T", 100.0, line);
  CHECK(r.cmd(line));
  r.run(20);
  CHECK(r.cmd("X") && r.cmd("E"));  // after a release too
  for (auto &s : r.bus.servo) CHECK(s.driving() && s.goal == 0);
  const int eeprom = r.bus.eeprom_writes;
  for (int i = 0; i < 5; i++) CHECK(r.cmd("X") && r.cmd("E"));
  CHECK(r.bus.eeprom_writes == eeprom);  // enabling rewrites the EEPROM only when it reads wrong
}

static void test_a_lost_torque_off_is_retried_until_it_lands() {  // review 2026-12-01, G1-04
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  char line[256];
  r.all("T", 100.0, line);
  CHECK(r.cmd(line));
  r.run(20);
  r.bus.deaf = 5;
  r.bus.deaf_writes = 1;
  CHECK(r.cmd("X") && !r.c.enabled());
  CHECK(r.torque_on() == 1 && r.bus.servo[5].goal == 0);  // its torque-off was lost; the zero frame was not
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.torque_on() == 0);
}

static void test_a_servo_deaf_to_its_release_stops_by_its_own_watchdog() {  // review 2026-12-01, G1-04
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  char line[256];
  r.all("T", 100.0, line);
  CHECK(r.cmd(line));
  r.run(20);
  r.bus.deaf = 5;
  r.bus.deaf_writes = 100000;
  r.bus.fail_frames = 1;  // the zero frame is lost too
  CHECK(r.cmd("X"));
  CHECK(r.bus.servo[5].driving() && r.bus.servo[5].goal == 100);
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("Q") && strstr(reply, "bus=down"));  // not polled: the angles are stale and say so
  // CARBON-R9-1: bare Z while torque-off is unconfirmed must refuse without polling the bus
  // (otherwise INST_READ would reset servo 5's Bus Watchdog and capture home on a driving joint).
  CHECK(r.cmd("Z ?"));
  char zeros_before[256];
  snprintf(zeros_before, sizeof zeros_before, "%s", reply);
  r.bus.servo[5].position = glove1::HOME_COUNTS + 40;
  for (int i = 0; i < 3; i++) {
    CHECK(!r.cmd("Z") && strstr(reply, "ERR home: servo bus down"));
    CHECK(r.cmd("Z ?") && strcmp(reply, zeros_before) == 0);
    r.run(40);
  }
  CHECK(!r.bus.servo[5].driving());  // watchdog still tripped despite repeated bare Z attempts
  r.bus.deaf_writes = 0;
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("Q") && strstr(reply, "bus=ok") && r.torque_on() == 0);
}

static void test_servo_power_may_come_up_after_the_controller() {  // review 2026-12-01, G1-06, G1-12
  Rig r;
  r.bus.power = false;  // hub switched off when the controller boots
  CHECK(!r.c.begin(r.now) && r.c.fault());
  r.run(30);
  CHECK(r.cmd("Q") && strstr(reply, "bus=down"));
  CHECK(!r.cmd("E") && strstr(reply, "ERR fault"));
  r.bus.power = true;
  CHECK(r.cmd("E") && r.c.enabled() && !r.c.fault() && r.torque_on() == NUM_JOINTS);
  for (auto &s : r.bus.servo) CHECK(s.mode == glove1::MODE_CURRENT && s.current_limit == WORN_CURRENT_CAP_MA && s.goal == 0);
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("Q") && strstr(reply, "bus=ok"));
  CHECK(r.cmd("X"));
  r.bus.servo[6] = FakeServo();  // a servo swapped in while the controller ran: position mode, limit 1750
  r.bus.servo[7].drive = 9;      // one set up elsewhere: reverse, and torque on by a goal write
  CHECK(r.cmd("E"));
  CHECK(r.bus.servo[6].mode == glove1::MODE_CURRENT && r.bus.servo[6].current_limit == WORN_CURRENT_CAP_MA);
  CHECK(r.bus.servo[6].return_delay == glove1::RETURN_DELAY_2US);
  CHECK(r.bus.servo[7].drive == 0);
}

static void test_torque_cap(bool execution) {
  Rig r(execution);
  const int cap = execution ? EXEC_CURRENT_CAP_MA : WORN_CURRENT_CAP_MA;
  CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
  char line[256];
  unsigned seed = 7;
  for (int i = 0; i < 2000; i++) {  // anything the host can say, in either command
    int n = snprintf(line, sizeof line, i % 3 ? "T" : "P");
    for (int j = 0; j < NUM_JOINTS; j++) {
      seed = seed * 1103515245u + 12345u;
      const double big = ((int)(seed >> 8) % 2000000 - 1000000) / 10.0;  // +-100000
      n += snprintf(line + n, sizeof line - n, " %.1f", i % 7 ? big : (big > 0 ? 99999.0 : -99999.0));
    }
    CHECK(r.cmd(line));
    for (auto &s : r.bus.servo) s.position = glove1::HOME_COUNTS + (int)(seed % 400) - 200;  // moving joints too
    r.run(CONTROL_PERIOD_MS);
  }
  CHECK(r.bus.max_goal == cap);  // reached, never passed
  CHECK(r.bus.refused == 0);     // the servos' own limit never had to act
  for (auto &s : r.bus.servo) CHECK(s.current_limit == (uint32_t)cap);
  for (int j = 0; j < NUM_JOINTS; j++) CHECK(r.c.limit(j, 1e9, 0.0) == cap && r.c.limit(j, -1e9, 0.0) == -cap);
}

static void test_never_pushes_a_joint_past_its_range() {
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  const int j = 1;
  r.bus.servo[j].position = glove1::HOME_COUNTS + (int)((JOINTS[j].hi + 2.0) * COUNTS_PER_REV / 360.0);
  char line[256];
  r.all("T", 100.0, line);
  CHECK(r.cmd(line));
  r.run(20);
  CHECK(r.bus.servo[j].goal == 0 && r.bus.servo[0].goal == 100);  // outward push dropped, others unaffected
  r.all("T", -100.0, line);
  CHECK(r.cmd(line));
  r.run(20);
  CHECK(r.bus.servo[j].goal == -100);  // back towards the range is allowed
}

static void test_link_loss_releases_every_joint() {
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  char line[256];
  r.all("T", 200.0, line);
  CHECK(r.cmd(line));
  r.run(LINK_TIMEOUT_MS);
  CHECK(r.c.enabled() && r.torque_on() == NUM_JOINTS);  // still inside the timeout
  r.run(RELEASE_TIME_MS - LINK_TIMEOUT_MS);
  CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));  // within the stated time
  for (auto &s : r.bus.servo) CHECK(s.goal == 0);
  CHECK(!r.cmd(line) && strstr(reply, "ERR disabled: link"));
  r.run(500);
  CHECK(r.torque_on() == 0);  // stays released
  CHECK(r.cmd("E") && r.c.enabled() && r.torque_on() == NUM_JOINTS);  // until the host asks again
}

static void test_garbage_does_not_keep_the_link_alive() {
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  for (int i = 0; i < 30; i++) {
    CHECK(!r.cmd(i % 2 ? "T 1 2 3" : "hello"));
    r.run(CONTROL_PERIOD_MS);
  }
  CHECK(!r.c.enabled() && r.torque_on() == 0);
  Rig alive;
  CHECK(alive.c.begin(alive.now) && alive.cmd("E"));
  for (int i = 0; i < 30; i++) {
    CHECK(alive.cmd("H"));
    alive.run(CONTROL_PERIOD_MS);
  }
  CHECK(alive.c.enabled() && alive.torque_on() == NUM_JOINTS);
}

static void test_an_overlong_line_is_dropped_whole() {  // review 2026-12-01, G1-14; Council R5 CARBON-R5-3
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  // Exact boundary: 511 non-NUL bytes (" " * 510 + "H") fits in line_[512] and succeeds; 512 bytes is overlong.
  bool answered = false;
  for (int i = 0; i < 510; i++) answered |= r.c.feed(' ', r.now, reply, sizeof reply);
  answered |= r.c.feed('H', r.now, reply, sizeof reply);
  CHECK(!answered);
  answered = r.c.feed('\n', r.now, reply, sizeof reply);
  CHECK(answered && !strncmp(reply, "S ", 2));
  // 512 non-NUL bytes + embedded NUL: overlong takes precedence over bad_byte ("ERR line too long").
  for (int i = 0; i < 512; i++) r.c.feed('x', r.now, reply, sizeof reply);
  r.c.feed('\0', r.now, reply, sizeof reply);
  CHECK(r.c.feed('\n', r.now, reply, sizeof reply) && !strcmp(reply, "ERR line too long"));
  // 511 non-NUL bytes + embedded NUL: not overlong -> "ERR bad byte in line".
  for (int i = 0; i < 511; i++) r.c.feed('x', r.now, reply, sizeof reply);
  r.c.feed('\0', r.now, reply, sizeof reply);
  CHECK(r.c.feed('\n', r.now, reply, sizeof reply) && !strcmp(reply, "ERR bad byte in line"));

  r.run(90);
  answered = false;
  for (int i = 0; i < 600; i++) answered |= r.c.feed('x', r.now, reply, sizeof reply);
  for (const char *p = "H\n"; *p; p++) answered = r.c.feed(*p, r.now, reply, sizeof reply);
  CHECK(answered && !strcmp(reply, "ERR line too long"));
  r.run(20);  // the H at its end was not a heartbeat: 110 ms without a command lets go
  CHECK(!r.c.enabled() && r.torque_on() == 0);
  for (const char *p = "E\n"; *p; p++) answered = r.c.feed(*p, r.now, reply, sizeof reply);
  CHECK(answered && r.c.enabled());  // the next line is read as itself
}

static void test_stop_and_bus_failure_release() {
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E") && r.cmd("X"));
  CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "stop"));
  CHECK(r.cmd("E"));
  r.bus.fail_frames = 100;
  for (int i = 0; i < 5; i++) {
    CHECK(r.cmd("H"));
    r.run(CONTROL_PERIOD_MS);
  }
  CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "bus"));
}

static void test_servos_stop_alone_if_the_controller_dies() {
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  char line[256];
  r.all("T", 200.0, line);
  CHECK(r.cmd(line));
  r.run(30);
  for (int j = 0; j < NUM_JOINTS; j++) {
    const FakeServo &s = r.bus.servo[j];
    CHECK(s.watchdog * 20 == SERVO_BUS_WATCHDOG_MS && s.driving() && s.goal == JOINTS[j].sign * WORN_CURRENT_CAP_MA);
  }
  r.bus.advance(SERVO_BUS_WATCHDOG_MS + CONTROL_PERIOD_MS);  // no ticks: the controller has hung or lost power
  for (auto &s : r.bus.servo) CHECK(!s.driving());
  // Reconnecting / rebooting under the tripped hub must clear each servo's bus watchdog and torque-off cleanly (OPUS-R21-1).
  r.now += 5000;
  CHECK(r.c.begin(r.now) && !strcmp(r.c.reason(), "boot") && r.torque_on() == 0);
  CHECK(r.cmd("E") && r.c.enabled());
}

static void test_position_goals_are_clamped_slewed_and_capped() {
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  char line[256];
  r.all("P", 500.0, line);  // far outside every range
  CHECK(r.cmd(line));
  r.run(CONTROL_PERIOD_MS);
  // one tick of slew is 3.6 deg: the PD asks for 108 mA, nowhere near a 500 deg step
  CHECK(r.bus.servo[0].goal > 0 && r.bus.servo[0].goal <= (int)(POSITION_KP_MA_PER_DEG * SLEW_DEG_PER_S * 0.01) + 1);
  for (int i = 0; i < 50; i++) {
    CHECK(r.cmd("H"));
    r.run(CONTROL_PERIOD_MS);
  }
  for (int j = 0; j < NUM_JOINTS; j++) {  // the target stops at the joint's limit; the PD output stops at the cap
    const int pd = (int)(POSITION_KP_MA_PER_DEG * JOINTS[j].hi + 0.5);
    CHECK(r.bus.servo[j].goal == JOINTS[j].sign * (pd < WORN_CURRENT_CAP_MA ? pd : WORN_CURRENT_CAP_MA));
  }
  CHECK(r.bus.max_goal == WORN_CURRENT_CAP_MA);
  // NEON-R25-4: verify goal_[] was actually clamped to JOINTS[j].hi (not left at 500 deg with target_ at 183.6 deg).
  // Placing every servo at hi - 1.0 deg for two ticks (rate_ == 0) yields pure Kp * 1 deg ~= 30 mA, never 155 mA.
  for (int j = 0; j < NUM_JOINTS; j++) {
    r.bus.servo[j].position =
        glove1::HOME_COUNTS + (int)lround(JOINTS[j].sign * (JOINTS[j].hi - 1.0) * COUNTS_PER_REV / 360.0);
  }
  CHECK(r.cmd("H"));
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("H"));
  r.run(CONTROL_PERIOD_MS);
  for (int j = 0; j < NUM_JOINTS; j++) {
    const int signed_goal = JOINTS[j].sign * r.bus.servo[j].goal;
    CHECK(signed_goal >= 25 && signed_goal <= 35);
  }
  // Returning from clamped hi (max 73 deg) to 0 deg finishes within ceil(73 / 3.6) = 21 ticks (unclamped takes >50).
  for (int j = 0; j < NUM_JOINTS; j++) r.bus.servo[j].position = glove1::HOME_COUNTS;
  r.all("P", 0.0, line);
  CHECK(r.cmd(line));
  for (int i = 0; i < 22; i++) {
    CHECK(r.cmd("H"));
    r.run(CONTROL_PERIOD_MS);
  }
  for (int j = 0; j < NUM_JOINTS; j++) CHECK(r.bus.servo[j].goal == 0);
  // Symmetrically verify lower-limit clamping (P -500.0 clamped to JOINTS[j].lo, not left at -500 deg).
  r.all("P", -500.0, line);
  CHECK(r.cmd(line));
  for (int i = 0; i < 50; i++) {
    CHECK(r.cmd("H"));
    r.run(CONTROL_PERIOD_MS);
  }
  for (int j = 0; j < NUM_JOINTS; j++) {
    r.bus.servo[j].position =
        glove1::HOME_COUNTS + (int)lround(JOINTS[j].sign * (JOINTS[j].lo + 1.0) * COUNTS_PER_REV / 360.0);
  }
  CHECK(r.cmd("H"));
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("H"));
  r.run(CONTROL_PERIOD_MS);
  for (int j = 0; j < NUM_JOINTS; j++) {
    const int signed_goal = JOINTS[j].sign * r.bus.servo[j].goal;
    CHECK(signed_goal <= -25 && signed_goal >= -35);
  }
  for (int j = 0; j < NUM_JOINTS; j++) r.bus.servo[j].position = glove1::HOME_COUNTS;
  r.all("P", 0.0, line);
  CHECK(r.cmd(line));
  for (int i = 0; i < 18; i++) {
    CHECK(r.cmd("H"));
    r.run(CONTROL_PERIOD_MS);
  }
  for (int j = 0; j < NUM_JOINTS; j++) CHECK(r.bus.servo[j].goal == 0);
}

static void test_home_capture_and_parsing() {
  Rig r;
  CHECK(r.c.begin(r.now));
  r.bus.servo[2].position = glove1::HOME_COUNTS + 100;
  CHECK(r.cmd("Z") && strstr(reply, "OK 2048 2048 2148"));
  CHECK(r.c.angle(2) == 0.0);  // immediate refresh before next tick (GLOVE1-FWA-5, FWA-10)
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.c.angle(2) == 0.0);
  r.bus.servo[3].position = glove1::HOME_COUNTS + ZERO_TRIM_LIMIT_COUNTS + 1;
  CHECK(!r.cmd("Z") && strstr(reply, "ERR home"));
  CHECK(r.cmd("Z ?") && strstr(reply, "OK 2048 2048 2148 2048"));  // a refused capture changes nothing
  CHECK(r.cmd("E") && !r.cmd("Z") && strstr(reply, "ERR release"));
  CHECK(!r.cmd("T 1 2 3") && !r.cmd("T 1 2 3 4 5 6 7 8 9 10 11 12 nan") && !r.cmd("T 1 2 3 4 5 6 7 8 9 10 11 12 13 14"));
  CHECK(!r.cmd("") && !r.cmd("TT") && !r.cmd("E now"));
  CHECK(r.cmd("T 1 2 3 4 5 6 7 8 9 10 11 12 13") && !strncmp(reply, "S ", 2));
  char want[64];
  snprintf(want, sizeof want, "en=1 reason=none mode=worn cap_ma=%d", WORN_CURRENT_CAP_MA);
  CHECK(r.cmd("Q") && strstr(reply, want));
  CHECK(r.cmd("L") && strstr(reply, "index_abd=-16.00:19.00"));
}

static void test_a_reset_lets_go_of_a_servo_that_missed_its_torque_off() {  // Neon review 2026-12-02, C2
  // The controller resets (brownout, its own watchdog, USB) while the hub stays on: every servo is still enabled
  // and holding its last goal. One misses begin()'s torque-off: once, or for good with the zero frame lost too.
  const int losts[] = {1, 100000};
  for (int lost : losts) {
    Rig r;
    for (auto &s : r.bus.servo) {
      s.mode = glove1::MODE_CURRENT;
      s.current_limit = WORN_CURRENT_CAP_MA;
      s.return_delay = glove1::RETURN_DELAY_2US;  // configured by the boot before the reset (OPUS-R21-1)
      s.torque = 1;
      s.watchdog = SERVO_BUS_WATCHDOG_MS / 20;
      s.goal = 100;
    }
    r.bus.deaf = 5;
    r.bus.deaf_writes = lost;
    if (lost > 1) r.bus.fail_frames = 1;
    CHECK(!r.c.begin(r.now) && r.c.fault());
    if (lost == 1) {
      CHECK(r.bus.servo[5].goal == 0);  // the zero frame reached the servo that missed its own writes
      CHECK(r.torque_on() == 0);        // and begin's tick asked it again
      CHECK(r.cmd("E") && r.c.enabled());
    } else {
      CHECK(r.bus.servo[5].goal == 100);
      r.run(SERVO_BUS_WATCHDOG_MS + CONTROL_PERIOD_MS);  // nobody is polled, so its own watchdog stops it
      CHECK(!r.bus.servo[5].driving());
      CHECK(r.cmd("Q") && strstr(reply, "bus=down"));
    }
  }
}

struct Flood {  // a host that streams bytes and never sends a newline
  long taken = 0;
  int available() const { return 1; }
  int read() {
    taken++;
    return 'x';
  }
};

static void test_a_byte_flood_cannot_starve_the_tick() {  // Neon review 2026-12-02, M20
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  char line[256];
  r.all("T", 100.0, line);
  CHECK(r.cmd(line));
  Flood flood;
  CHECK(!r.c.pump(flood, r.now, reply, sizeof reply));
  CHECK(flood.taken == glove1::SERIAL_BYTES_PER_PASS);  // one pass takes a bounded number of bytes, then returns
  for (int i = 0; i < RELEASE_TIME_MS / CONTROL_PERIOD_MS; i++) {  // so loop() still reaches tick() every pass
    CHECK(!r.c.pump(flood, r.now, reply, sizeof reply));
    r.run(CONTROL_PERIOD_MS);
  }
  CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));  // the flood is not a command
}

static void test_enable_reads_the_pose_before_torque_comes_on() {  // Neon review 2026-12-02, M20
  // Servo power comes up after the controller: every angle it holds is a stale zero. E must read the real pose
  // before torque comes on and answer with it, because the host poses hand1 from E's state line.
  Rig r;
  r.bus.power = false;
  CHECK(!r.c.begin(r.now));
  r.run(30);
  for (auto &s : r.bus.servo) s.position = glove1::HOME_COUNTS + 100;
  r.bus.power = true;
  CHECK(r.cmd("E") && r.c.enabled());
  const double deg = 100 * 360.0 / COUNTS_PER_REV;  // 8.79
  for (int j = 0; j < NUM_JOINTS; j++) CHECK(fabs(r.c.angle(j) - JOINTS[j].sign * deg) < 1e-9);
  CHECK(!strncmp(reply, "S ", 2) && strstr(reply, " 1 1 8.79 "));
  CHECK(r.cmd("X"));
  r.bus.fail_reads = 1;  // the read fails: no torque, and the host is told
  CHECK(!r.cmd("E") && strstr(reply, "ERR bus") && !r.c.enabled() && r.torque_on() == 0);
}

static void test_a_missed_read_writes_no_stale_current_and_no_derivative_kick() {  // Neon review 2026-12-02, M20
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  char line[256];
  r.all("P", 0.0, line);  // hold the pose E read: every target 0
  CHECK(r.cmd(line));
  auto step = [&](int reads_lost) {
    r.bus.fail_reads = reads_lost;
    r.bus.servo[0].position += 2;  // joint 0 keeps moving, 2 counts a tick (17.6 deg/s)
    r.run(CONTROL_PERIOD_MS);
  };
  for (int i = 0; i < 3; i++) step(0);
  CHECK(r.bus.servo[0].goal < 0);  // the PD pushes back
  for (int i = 0; i < 2; i++) {
    step(1);
    CHECK(r.bus.servo[0].goal == 0);  // nothing is driven from an angle the tick did not read
  }
  step(0);
  CHECK(r.c.enabled());
  // The rate is the 6 counts moved over the 30 ms since the last good read, not over the 10 ms tick (3x).
  const double deg = 12 * 360.0 / COUNTS_PER_REV, rate = 6 * 360.0 / COUNTS_PER_REV / 0.030;
  const long want = lround(-POSITION_KP_MA_PER_DEG * deg - POSITION_KD_MA_PER_DEG_S * rate);  // -42
  CHECK(fabs(r.c.angle(0) - deg) < 1e-9);
  CHECK(labs(r.bus.servo[0].goal - want) <= 1);
}

static void test_a_servo_in_hardware_shutdown_blocks_enable() {  // Neon review 2026-12-02, glove1 minor
  Rig r;
  CHECK(r.c.begin(r.now));
  r.bus.servo[3].hw_error = 0x20;  // overload shutdown, latched: it takes Torque Enable 1 and stays limp
  CHECK(!r.cmd("E") && !strncmp(reply, "ERR", 3) && !r.c.enabled() && r.torque_on() == 0);
  r.bus.servo[3].hw_error = 0;  // power-cycled
  CHECK(r.cmd("E") && r.c.enabled() && r.torque_on() == NUM_JOINTS);
}

static void test_mid_run_hardware_error_alert_releases_immediately() {  // Audit 2026-12-07, GLOVE1-FWA-1
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
  char line[256];
  r.all("T", 100.0, line);
  CHECK(r.cmd(line));
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.c.enabled() && r.torque_on() == NUM_JOINTS && r.bus.servo[3].goal == 100);
  r.bus.servo[3].hw_error = 0x20;  // overload / thermal / undervoltage alert mid-run
  r.run(CONTROL_PERIOD_MS);        // ONE tick: must release immediately, not wait 3 ticks
  CHECK(!r.c.enabled() && r.c.fault() && !strcmp(r.c.reason(), "fault") && r.torque_on() == 0);
  for (auto &s : r.bus.servo) CHECK(s.goal == 0);
}

// --- Protocol 2.0 transport tests (Audit 2026-12-07, GLOVE1-FWA-1) -------------------------------------
struct FakeClock {
  uint32_t us = 0;
  uint32_t step_us = 10;
  uint32_t micros() {
    us += step_us;
    return us;
  }
};

struct FakeUart {
  uint8_t rx[1024];
  size_t rx_head = 0, rx_tail = 0;
  uint8_t tx[256];
  size_t tx_len = 0;
  uint32_t tx_at_us = 0;
  FakeClock *clk = nullptr;
  // Optional delayed bytes delivered only once clk->us >= deliver_at_us.
  uint8_t delayed[128];
  size_t delayed_len = 0;
  uint32_t deliver_at_us = 0;
  // Optional reply armed to arrive after the next write() completes.
  uint8_t on_tx[128];
  size_t on_tx_len = 0;
  uint32_t on_tx_delay_us = 50;
  // Half-duplex TX->RX echo simulation (OPUS-R5-3).
  bool echo = false;

  void push_rx(const uint8_t *data, size_t n) {
    for (size_t i = 0; i < n && rx_tail < sizeof rx; i++) rx[rx_tail++] = data[i];
  }
  void clear_rx() { rx_head = rx_tail = 0; }
  void arm_reply(const uint8_t *data, size_t n, uint32_t delay_us = 50) {
    on_tx_len = n < sizeof on_tx ? n : sizeof on_tx;
    memcpy(on_tx, data, on_tx_len);
    on_tx_delay_us = delay_us;
  }
  void pump_delayed() {
    if (delayed_len && clk && clk->us >= deliver_at_us) {
      push_rx(delayed, delayed_len);
      delayed_len = 0;
    }
  }
  int available() {
    pump_delayed();
    return (int)(rx_tail - rx_head);
  }
  int read() {
    pump_delayed();
    return rx_head < rx_tail ? rx[rx_head++] : -1;
  }
  size_t write(const uint8_t *data, size_t n) {
    tx_len = n < sizeof tx ? n : sizeof tx;
    memcpy(tx, data, tx_len);
    if (echo) push_rx(data, n);
    if (clk) tx_at_us = clk->us;
    if (on_tx_len && clk) {
      memcpy(delayed, on_tx, on_tx_len);
      delayed_len = on_tx_len;
      deliver_at_us = clk->us + on_tx_delay_us;
      on_tx_len = 0;
    }
    return n;
  }
  void flush() {}
};

static size_t make_status_packet(uint8_t id, uint8_t err, const uint8_t *params, size_t param_len, uint8_t *out,
                                 size_t cap) {
  // Build status packet: FF FF FD 00 ID LEN_L LEN_H 0x55 ERR [stuffed params] CRC_L CRC_H.
  if (cap < 11) return 0;
  out[0] = 0xFF;
  out[1] = 0xFF;
  out[2] = 0xFD;
  out[3] = 0x00;
  out[4] = id;
  out[7] = dxl2::INST_STATUS;
  out[8] = err;
  size_t n = 9;
  uint8_t prev2 = dxl2::INST_STATUS, prev1 = err;
  for (size_t i = 0; i < param_len; i++) {
    out[n++] = params[i];
    if (prev2 == 0xFF && prev1 == 0xFF && params[i] == 0xFD) {
      out[n++] = 0xFD;
      prev2 = 0xFD;
      prev1 = 0xFD;
    } else {
      prev2 = prev1;
      prev1 = params[i];
    }
  }
  const uint16_t field_len = (uint16_t)((n - 7) + 2);
  out[5] = (uint8_t)(field_len & 0xFFu);
  out[6] = (uint8_t)(field_len >> 8);
  uint16_t crc = 0;
  for (size_t i = 0; i < n; i++) crc = dxl2::crc16_update(crc, out[i]);
  out[n++] = (uint8_t)(crc & 0xFFu);
  out[n++] = (uint8_t)(crc >> 8);
  return n;
}

static void test_dxl2_transport_hardening() {  // Audit 2026-12-07, GLOVE1-FWA-1
  // 1. Reference CRC-16 check against ROBOTIS Protocol 2.0 PING example (ID=1 -> CRC 0x19 0x4E).
  const uint8_t ping_pkt[] = {0xFF, 0xFF, 0xFD, 0x00, 0x01, 0x03, 0x00, 0x01};
  uint16_t crc = 0;
  for (uint8_t b : ping_pkt) crc = dxl2::crc16_update(crc, b);
  CHECK(crc == 0x4E19u);

  // 2. Stale RX bytes are drained before every transaction (even same-ID when !idle_wait_pending),
  //    and late wrong-ID replies arriving after TX are rejected (OPUS-R5-1, M12).
  FakeClock clk;
  FakeUart uart;
  uart.clk = &clk;
  dxl2::Transport<FakeUart, FakeClock> proto(uart, clk);

  uint8_t stale[32], stale_same[32], reply_ok[32];
  // S1: Queue a valid SAME-ID stale ack (servo 6, err=0, 0 params) BEFORE writing servo 6 while idle_wait_pending()
  // is false and servo 6 is silent. Only prepare_bus()'s pre-TX drain can reject this (deleting it accepts the stale ack!).
  const size_t stale_same_n = make_status_packet(6, 0x00, nullptr, 0, stale_same, sizeof stale_same);
  CHECK(!proto.idle_wait_pending());
  uart.clear_rx();
  uart.push_rx(stale_same, stale_same_n);
  CHECK(!proto.write_reg(6, glove1::ADDR_TORQUE_ENABLE, 0, 1, 5));

  const size_t stale_n = make_status_packet(5, 0x00, nullptr, 0, stale, sizeof stale);
  // Queue a stale reply from servo 5 BEFORE writing to servo 6 -> prepare_bus() drains it, write times out (rejected).
  uart.clear_rx();
  uart.push_rx(stale, stale_n);
  CHECK(!proto.write_reg(6, glove1::ADDR_TORQUE_ENABLE, 0, 1, 5));

  // Late wrong-ID packet arriving AFTER transmit (from servo 5 while writing servo 6) -> rejected!
  uart.clear_rx();
  uart.arm_reply(stale, stale_n);
  CHECK(!proto.write_reg(6, glove1::ADDR_TORQUE_ENABLE, 0, 1, 5));
  CHECK(proto.idle_wait_pending());

  // 3. Mid-packet timeout leaves zero retained parser state; subsequent write(TORQUE_ENABLE=0) still succeeds.
  uart.clear_rx();
  const uint8_t truncated[] = {0xFF, 0xFF, 0xFD, 0x00, 0x06, 0x0E, 0x00, 0x55, 0x00, 0xAA, 0xBB};
  memcpy(uart.delayed, truncated, sizeof truncated);
  uart.delayed_len = sizeof truncated;
  uart.deliver_at_us = clk.us + 50;
  uint8_t dummy[10];
  uint8_t err = 0;
  CHECK(!proto.rx_status(6, dummy, sizeof dummy, 500, &err));
  const size_t ok_n = make_status_packet(6, 0x80, nullptr, 0, reply_ok, sizeof reply_ok);  // 0x80 HW alert still acks torque-off
  uart.clear_rx();
  uart.arm_reply(reply_ok, ok_n);
  CHECK(proto.write_reg(6, glove1::ADDR_TORQUE_ENABLE, 0, 1, 5));

  // 4. Byte stuffing/unstuffing round-trip on payload containing FF FF FD FD.
  const uint8_t tricky[4] = {0xFF, 0xFF, 0xFD, 0xFD};
  uint8_t stuffed_pkt[32];
  const size_t sn = make_status_packet(3, 0x00, tricky, sizeof tricky, stuffed_pkt, sizeof stuffed_pkt);
  CHECK(sn == 11 + 4 + 1);  // 1 stuffed 0xFD byte added
  uart.clear_rx();
  uart.arm_reply(stuffed_pkt, sn);
  uint32_t read_val = 0;
  CHECK(proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, read_val, 5));
  CHECK(read_val == 0xFDFDFFFFu);

  // 5. Aborted Sync Read triggers half-duplex turnaround idle wait before next sync_write(ZERO_MA).
  //    Arm BOTH servo 1 (corrupted CRC) and servo 2 (valid) so ONLY the CRC check rejects (OPUS-R5-1, M15).
  const uint8_t ids[2] = {1, 2};
  uint8_t bad_crc[32], late_id2[32], bad_and_good[64], blk[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const size_t b1 = make_status_packet(1, 0x00, blk, 10, bad_crc, sizeof bad_crc);
  bad_crc[b1 - 1] ^= 0xFF;  // corrupt CRC on servo 1
  const size_t b2 = make_status_packet(2, 0x00, blk, 10, late_id2, sizeof late_id2);
  memcpy(bad_and_good, bad_crc, b1);
  memcpy(bad_and_good + b1, late_id2, b2);
  uart.clear_rx();
  uart.arm_reply(bad_and_good, b1 + b2);
  uint8_t out_buf[20];
  bool alert = false;
  CHECK(!proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 10, ids, 2, out_buf, 3, &alert));
  CHECK(proto.idle_wait_pending());
  // Servo 2's in-flight reply arrives 100 us later; sync_write must wait until bus is idle >= BUS_IDLE_US before TX!
  const uint32_t before_tx = clk.us;
  memcpy(uart.delayed, late_id2, b2);
  uart.delayed_len = b2;
  uart.deliver_at_us = before_tx + 100;
  const uint8_t zeros[4] = {};
  CHECK(proto.sync_write(glove1::ADDR_GOAL_CURRENT, 2, ids, zeros, 2));
  CHECK(uart.tx_at_us >= before_tx + 100 + dxl2::BUS_IDLE_US);
  CHECK(uart.available() == 0);  // late_id2 was drained before TX

  // S3: Single read_reg with bit-flipped payload (2048 -> 3072) and stale original CRC -> rejected (OPUS-R5-1, M15).
  {
    const uint8_t pos2048[4] = {0x00, 0x08, 0x00, 0x00};
    uint8_t flipped[32];
    const size_t fn = make_status_packet(3, 0x00, pos2048, sizeof pos2048, flipped, sizeof flipped);
    flipped[10] ^= 0x04;  // flip bit in payload byte 1 (2048 -> 3072) without updating CRC
    uart.clear_rx();
    uart.arm_reply(flipped, fn);
    read_val = 0;
    CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, read_val, 5));
    CHECK(proto.idle_wait_pending());
  }

  // 6. Sync Read flags Hardware Error Alert (0x80) and rejects protocol errors (0x01..0x7F).
  uint8_t p1[32], p2[32], both[64];
  const size_t n1 = make_status_packet(1, 0x00, blk, 10, p1, sizeof p1);
  const size_t n2 = make_status_packet(2, 0x80, blk, 10, p2, sizeof p2);  // HW error alert on servo 2
  memcpy(both, p1, n1);
  memcpy(both + n1, p2, n2);
  uart.clear_rx();
  uart.arm_reply(both, n1 + n2);
  alert = false;
  CHECK(proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 10, ids, 2, out_buf, 3, &alert));
  CHECK(alert);

  // Protocol error (e.g., 0x04 Data Range) with FULL 10-byte payload + valid servo 2 reply must fail sync_read
  // purely via (rx_err & ERR_PROTO_MASK) != 0 (OPUS-R5-1, M14).
  const size_t n_err_full = make_status_packet(1, 0x04, blk, 10, p1, sizeof p1);
  const size_t n2_clean = make_status_packet(2, 0x00, blk, 10, p2, sizeof p2);
  memcpy(both, p1, n_err_full);
  memcpy(both + n_err_full, p2, n2_clean);
  uart.clear_rx();
  uart.arm_reply(both, n_err_full + n2_clean);
  CHECK(!proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 10, ids, 2, out_buf, 3, &alert));

  // S2: Single write_reg answered with err=0x07 (Access Error) and 0 params (exact expected_len=0) -> rejected (OPUS-R5-1, M14).
  {
    uint8_t err07[32];
    const size_t en = make_status_packet(6, 0x07, nullptr, 0, err07, sizeof err07);
    uart.clear_rx();
    uart.arm_reply(err07, en);
    CHECK(!proto.write_reg(6, glove1::ADDR_OPERATING_MODE, 0, 1, 5));
    CHECK(proto.idle_wait_pending());
  }

  // S4: Over-long status packet (expected_len + 2 = 6 params for a 4-byte read) must be rejected without
  // overflowing the 4-byte stack buffer (caught by ASan on read_reg AND by canary check on rx_status) (OPUS-R5-1, M21).
  {
    const uint8_t overlong_payload[6] = {0x11, 0x22, 0x33, 0x44, 0xDE, 0xAD};
    uint8_t overlong_pkt[32];
    const size_t on = make_status_packet(3, 0x00, overlong_payload, sizeof overlong_payload, overlong_pkt, sizeof overlong_pkt);
    uart.clear_rx();
    uart.arm_reply(overlong_pkt, on);
    read_val = 0;
    CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, read_val, 5));
    CHECK(proto.idle_wait_pending());

    uint8_t guarded[8] = {0, 0, 0, 0, 0xA5, 0x5A, 0xC3, 0x3C};
    uart.clear_rx();
    uart.push_rx(overlong_pkt, on);
    CHECK(!proto.rx_status(3, guarded, 4, 5000, &err));
    CHECK(guarded[4] == 0xA5 && guarded[5] == 0x5A && guarded[6] == 0xC3 && guarded[7] == 0x3C);
  }

  // 7. H0 timeout (0 RX bytes) must still set need_idle_wait_ so a late status packet cannot collide (NEON-5).
  uart.clear_rx();
  CHECK(proto.sync_write(glove1::ADDR_GOAL_CURRENT, 2, ids, zeros, 2));  // clears idle_wait_pending()
  CHECK(!proto.idle_wait_pending());
  CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, read_val, 3));  // times out in H0
  CHECK(proto.idle_wait_pending());

  // 8. Illegal unstuffed FF FF FD <non-0xFD> or trailing FF FF FD must be rejected even with valid CRC (CARBON-3).
  auto make_raw_status = [](uint8_t id, uint8_t err, const uint8_t *raw_params, size_t raw_len, uint8_t *out) {
    out[0] = 0xFF;
    out[1] = 0xFF;
    out[2] = 0xFD;
    out[3] = 0x00;
    out[4] = id;
    const uint16_t field_len = (uint16_t)(raw_len + 4);  // inst(1) + err(1) + raw_params + crc(2)
    out[5] = (uint8_t)(field_len & 0xFFu);
    out[6] = (uint8_t)(field_len >> 8);
    out[7] = dxl2::INST_STATUS;
    out[8] = err;
    for (size_t i = 0; i < raw_len; i++) out[9 + i] = raw_params[i];
    size_t n = 9 + raw_len;
    uint16_t crc = 0;
    for (size_t i = 0; i < n; i++) crc = dxl2::crc16_update(crc, out[i]);
    out[n++] = (uint8_t)(crc & 0xFFu);
    out[n++] = (uint8_t)(crc >> 8);
    return n;
  };
  {
    uint8_t raw_pkt[32];
    const uint8_t illegal_mid[4] = {0xFF, 0xFF, 0xFD, 0x07};
    const size_t rn1 = make_raw_status(3, 0x00, illegal_mid, sizeof illegal_mid, raw_pkt);
    uart.clear_rx();
    uart.arm_reply(raw_pkt, rn1);
    CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, read_val, 5));
    CHECK(proto.idle_wait_pending());

    const uint8_t illegal_end[3] = {0xFF, 0xFF, 0xFD};
    const size_t rn2 = make_raw_status(3, 0x00, illegal_end, sizeof illegal_end, raw_pkt);
    uart.clear_rx();
    uart.push_rx(raw_pkt, rn2);
    CHECK(!proto.rx_status(3, dummy, 3, 5000, &err));
    CHECK(proto.idle_wait_pending());

    // Control: properly stuffed FF FF FD FD (3-byte payload FF FF FD) is accepted.
    const size_t rn3 = make_status_packet(3, 0x00, illegal_end, sizeof illegal_end, raw_pkt, sizeof raw_pkt);
    uart.clear_rx();
    uart.push_rx(raw_pkt, rn3);
    CHECK(proto.rx_status(3, dummy, 3, 5000, &err));
    CHECK(dummy[0] == 0xFF && dummy[1] == 0xFF && dummy[2] == 0xFD);

    // Length-neutral illegal stuffing check (OPUS-R23-2, kills stuff_byte_any):
    // 4 raw bytes {FF FF FD 07} against expected_len = 3 would yield out_len == 3 if 07 were consumed as stuffing,
    // so ONLY the `b != 0xFD` check can reject it.
    const size_t rn1_again = make_raw_status(3, 0x00, illegal_mid, sizeof illegal_mid, raw_pkt);
    uart.clear_rx();
    uart.push_rx(raw_pkt, rn1_again);
    CHECK(!proto.rx_status(3, dummy, 3, 5000, &err));
    CHECK(proto.idle_wait_pending());
  }

  // 8b. Short-payload status packets must be rejected by out_len != expected_len (OPUS-R23-2, kills len_check_off).
  {
    uint8_t short0[32];
    const size_t s0 = make_status_packet(7, 0x00, nullptr, 0, short0, sizeof short0);
    uart.clear_rx();
    uart.arm_reply(short0, s0);
    read_val = 99;
    CHECK(!proto.read_reg(7, glove1::ADDR_OPERATING_MODE, 1, read_val, 5));
    CHECK(proto.idle_wait_pending());

    // 0-param status packet with 0x80 HW alert answering a 1-byte read: rejected, idle wait set, alert preserved.
    uint8_t short0_alert[32];
    const size_t s0a = make_status_packet(7, 0x80, nullptr, 0, short0_alert, sizeof short0_alert);
    uart.clear_rx();
    uart.push_rx(short0_alert, s0a);
    err = 0;
    CHECK(!proto.rx_status(7, dummy, 1, 5000, &err));
    CHECK(err == 0x80 && proto.idle_wait_pending());

    // 2-param status packet answering a 4-byte read must also be rejected.
    const uint8_t two_bytes[2] = {0x34, 0x12};
    uint8_t short2[32];
    const size_t s2 = make_status_packet(3, 0x00, two_bytes, sizeof two_bytes, short2, sizeof short2);
    uart.clear_rx();
    uart.arm_reply(short2, s2);
    read_val = 99;
    CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, read_val, 5));
    CHECK(proto.idle_wait_pending());
  }

  // 8c. Header resync sequences (FF FF FF FD 00 and FF FF FD FF FF FD 00) and pkt_len bounds (<3, >256)
  //     (OPUS-R23-2, kills h2_no_resync, h3_no_resync, pktlen_no_min, pktlen_no_max).
  {
    const uint8_t pos2048[4] = {0x00, 0x08, 0x00, 0x00};
    uint8_t valid_pos[32];
    const size_t vp_n = make_status_packet(3, 0x00, pos2048, sizeof pos2048, valid_pos, sizeof valid_pos);

    // H2 resync: extra leading 0xFF immediately before FF FF FD 00.
    uint8_t h2_stream[64];
    h2_stream[0] = 0xFF;
    memcpy(h2_stream + 1, valid_pos, vp_n);
    uart.clear_rx();
    uart.arm_reply(h2_stream, 1 + vp_n);
    read_val = 0;
    CHECK(proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, read_val, 5));
    CHECK(read_val == 2048u);

    // H3 resync: FF FF FD immediately followed by valid FF FF FD 00.
    uint8_t h3_stream[64];
    h3_stream[0] = 0xFF;
    h3_stream[1] = 0xFF;
    h3_stream[2] = 0xFD;
    memcpy(h3_stream + 3, valid_pos, vp_n);
    uart.clear_rx();
    uart.arm_reply(h3_stream, 3 + vp_n);
    read_val = 0;
    CHECK(proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, read_val, 5));
    CHECK(read_val == 2048u);

    // OPUS-R24-2 (dxl2.h:153, kills d_h3_to_h2): FF FF FD FF FD 00 noise must reset H3->H1 (not H2) on single FF
    // so FF FD 00 is NOT accepted as a false header eating the real status packet right behind it.
    uint8_t h3_single_ff[64];
    const uint8_t noise_h3[] = {0xFF, 0xFF, 0xFD, 0xFF, 0xFD, 0x00};
    memcpy(h3_single_ff, noise_h3, sizeof noise_h3);
    memcpy(h3_single_ff + sizeof noise_h3, valid_pos, vp_n);
    uart.clear_rx();
    uart.arm_reply(h3_single_ff, sizeof noise_h3 + vp_n);
    read_val = 0;
    CHECK(proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, read_val, 5));
    CHECK(read_val == 2048u);

    // NEON-R24-2 (dxl2.h:185-188, kills M4 pkt_len < 4 on Status Packet):
    // corrupt INST=0x55 with pkt_len==3 must reject immediately at INST (byte 8) without uint16 underflow or writing out_buf.
    {
      const uint8_t bad_status_len3[] = {0xFF, 0xFF, 0xFD, 0x00, 0x03, 0x03, 0x00, dxl2::INST_STATUS,
                                         0xAA, 0xBB, 0xCC, 0xDD};
      uint8_t out_guard[4] = {0x11, 0x22, 0x33, 0x44};
      uart.clear_rx();
      uart.push_rx(bad_status_len3, sizeof bad_status_len3);
      CHECK(!proto.rx_status(3, out_guard, 4, 5000, &err));
      CHECK(proto.idle_wait_pending());
      CHECK(uart.rx_head == 8);
      CHECK(out_guard[0] == 0x11 && out_guard[1] == 0x22 && out_guard[2] == 0x33 && out_guard[3] == 0x44);
    }

    // pkt_len == 2 (< 3) non-status frame followed by valid status: must reject immediately at LEN_H.
    uint8_t min_stream[64];
    const uint8_t bad_len2[] = {0xFF, 0xFF, 0xFD, 0x00, 0x01, 0x02, 0x00, 0x01, 0x00};
    memcpy(min_stream, bad_len2, sizeof bad_len2);
    memcpy(min_stream + sizeof bad_len2, valid_pos, vp_n);
    uart.clear_rx();
    uart.push_rx(min_stream, sizeof bad_len2 + vp_n);
    CHECK(!proto.rx_status(3, dummy, 4, 5000, &err));
    CHECK(proto.idle_wait_pending());

    // pkt_len == 256 (exact max allowed) non-status frame followed by valid status: must skip cleanly (CARBON-R51-4, kills DXL_04).
    {
      uint8_t ok256_stream[320] = {};
      const uint8_t ok_len256_hdr[] = {0xFF, 0xFF, 0xFD, 0x00, 0x01, 0x00, 0x01, 0x03};
      memcpy(ok256_stream, ok_len256_hdr, sizeof ok_len256_hdr);
      memcpy(ok256_stream + sizeof ok_len256_hdr + 255, valid_pos, vp_n);
      uint8_t out256[4] = {};
      uart.clear_rx();
      uart.push_rx(ok256_stream, sizeof ok_len256_hdr + 255 + vp_n);
      CHECK(proto.rx_status(3, out256, 4, 5000, &err));
      CHECK(out256[0] == 0x00 && out256[1] == 0x08 && out256[2] == 0x00 && out256[3] == 0x00);
    }

    // pkt_len == 257 (> 256) non-status frame followed by valid status: must reject immediately at LEN_H.
    uint8_t max_stream[320] = {};
    const uint8_t bad_len257_hdr[] = {0xFF, 0xFF, 0xFD, 0x00, 0x01, 0x01, 0x01, 0x03};
    memcpy(max_stream, bad_len257_hdr, sizeof bad_len257_hdr);
    memcpy(max_stream + sizeof bad_len257_hdr + 256, valid_pos, vp_n);
    uart.clear_rx();
    uart.push_rx(max_stream, sizeof bad_len257_hdr + 256 + vp_n);
    CHECK(!proto.rx_status(3, dummy, 4, 5000, &err));
    CHECK(proto.idle_wait_pending());
  }

  // 8d. Golden TX wire-byte assertions matching ROBOTIS Protocol 2.0 e-manual + TX stuffing + LE value + sync_write cap
  //     (OPUS-R23-2, kills tx_len_off, tx_no_stuff, write_value_be, sync_write_cap_off).
  {
    auto check_tx = [&](const uint8_t *want, size_t want_n) {
      CHECK(uart.tx_len == want_n && memcmp(uart.tx, want, want_n) == 0);
    };

    // (1) e-manual Ping ID 1.
    uint8_t built[32];
    const uint8_t golden_ping[] = {0xFF, 0xFF, 0xFD, 0x00, 0x01, 0x03, 0x00, 0x01, 0x19, 0x4E};
    const size_t built_n = dxl2::build_packet(1, 0x01, nullptr, 0, built, sizeof built);
    CHECK(built_n == sizeof golden_ping && memcmp(built, golden_ping, sizeof golden_ping) == 0);

    // (2) e-manual Read ID 1, Present Position (132), 4 bytes.
    const uint8_t golden_read[] = {0xFF, 0xFF, 0xFD, 0x00, 0x01, 0x07, 0x00, 0x02, 0x84, 0x00, 0x04, 0x00, 0x1D, 0x15};
    uart.clear_rx();
    (void)proto.read_reg(1, 132, 4, read_val, 1);
    check_tx(golden_read, sizeof golden_read);

    // (3) e-manual Write ID 1, Goal Position (116) = 512 (4 bytes LE: 00 02 00 00).
    const uint8_t golden_write[] = {0xFF, 0xFF, 0xFD, 0x00, 0x01, 0x09, 0x00, 0x03,
                                    0x74, 0x00, 0x00, 0x02, 0x00, 0x00, 0xCA, 0x89};
    uart.clear_rx();
    (void)proto.write_reg(1, 116, 512, 4, 1);
    check_tx(golden_write, sizeof golden_write);

    // (4) e-manual Sync Read IDs {1, 2}, addr 132, len 4.
    const uint8_t golden_sync_read[] = {0xFF, 0xFF, 0xFD, 0x00, 0xFE, 0x09, 0x00, 0x82,
                                        0x84, 0x00, 0x04, 0x00, 0x01, 0x02, 0xCE, 0xFA};
    uint8_t sr_buf[8] = {};
    uart.clear_rx();
    (void)proto.sync_read(132, 4, ids, 2, sr_buf, 1, &alert);
    check_tx(golden_sync_read, sizeof golden_sync_read);

    // (5) e-manual Sync Write IDs {1, 2}, addr 116, len 4, data {150, 170}.
    const uint8_t sw_data[8] = {0x96, 0x00, 0x00, 0x00, 0xAA, 0x00, 0x00, 0x00};
    const uint8_t golden_sync_write[] = {0xFF, 0xFF, 0xFD, 0x00, 0xFE, 0x11, 0x00, 0x83, 0x74, 0x00, 0x04, 0x00,
                                         0x01, 0x96, 0x00, 0x00, 0x00, 0x02, 0xAA, 0x00, 0x00, 0x00, 0x82, 0x87};
    uart.clear_rx();
    CHECK(proto.sync_write(116, 4, ids, sw_data, 2));
    check_tx(golden_sync_write, sizeof golden_sync_write);

    // (6) 2-byte Current Limit write of 155 mA (WORN_CURRENT_CAP_MA -> LE bytes 9B 00, not BE 00 9B).
    uart.clear_rx();
    (void)proto.write_reg(11, glove1::ADDR_CURRENT_LIMIT, 155, 2, 1);
    uint8_t want_cap[14] = {0xFF, 0xFF, 0xFD, 0x00, 11, 0x07, 0x00, dxl2::INST_WRITE,
                            0x26, 0x00, 0x9B, 0x00, 0x00, 0x00};
    uint16_t cap_crc = 0;
    for (size_t i = 0; i < 12; i++) cap_crc = dxl2::crc16_update(cap_crc, want_cap[i]);
    want_cap[12] = (uint8_t)(cap_crc & 0xFFu);
    want_cap[13] = (uint8_t)(cap_crc >> 8);
    check_tx(want_cap, sizeof want_cap);

    // (7) TX byte stuffing: writing 0x01FDFFFF (bytes FF FF FD 01) must emit stuffed FF FF FD FD 01 with LENGTH=10.
    uart.clear_rx();
    (void)proto.write_reg(6, glove1::ADDR_PRESENT_POSITION, 0x01FDFFFFu, 4, 1);
    uint8_t want_stuff[17] = {0xFF, 0xFF, 0xFD, 0x00, 6, 0x0A, 0x00, dxl2::INST_WRITE,
                              0x84, 0x00, 0xFF, 0xFF, 0xFD, 0xFD, 0x01, 0x00, 0x00};
    uint16_t stuff_crc = 0;
    for (size_t i = 0; i < 15; i++) stuff_crc = dxl2::crc16_update(stuff_crc, want_stuff[i]);
    want_stuff[15] = (uint8_t)(stuff_crc & 0xFFu);
    want_stuff[16] = (uint8_t)(stuff_crc >> 8);
    check_tx(want_stuff, sizeof want_stuff);

    // (8) Oversize sync_write (>128 payload bytes) must return false without transmitting; 126-byte boundary succeeds.
    uint8_t many_ids[43] = {};
    uint8_t many_data2[43 * 2] = {};
    uint8_t many_data4[26 * 4] = {};
    for (uint8_t i = 0; i < 43; i++) many_ids[i] = (uint8_t)(i + 1);
    CHECK(!proto.sync_write(glove1::ADDR_GOAL_CURRENT, 2, many_ids, many_data2, 43));   // 43 * 3 = 129 > 128
    CHECK(!proto.sync_write(glove1::ADDR_PRESENT_POSITION, 4, many_ids, many_data4, 26));  // 26 * 5 = 130 > 128
    CHECK(proto.sync_write(glove1::ADDR_GOAL_CURRENT, 2, many_ids, many_data2, 42));    // 42 * 3 = 126 <= 128

    // (9) OPUS-R24-2 buffer/size guards (dxl2.h:58 build_packet cap, :254 write_reg/read_reg size==0/>4, :299 sync_read count>32).
    {
      const uint8_t p4[4] = {0x10, 0x20, 0x30, 0x40};
      uint8_t *small_cap = new uint8_t[13];  // 8 header + 4 params + 2 CRC = 14 > 13 (ASan traps any OOB write)
      CHECK(dxl2::build_packet(1, dxl2::INST_WRITE, p4, 4, small_cap, 13) == 0);
      delete[] small_cap;
      uint8_t exact_cap[14] = {};
      CHECK(dxl2::build_packet(1, dxl2::INST_WRITE, p4, 4, exact_cap, 14) == 14);

      uart.tx_len = 0;
      CHECK(!proto.write_reg(1, glove1::ADDR_TORQUE_ENABLE, 0, 0, 5));
      CHECK(uart.tx_len == 0);
      CHECK(!proto.write_reg(1, glove1::ADDR_TORQUE_ENABLE, 0, 5, 5));
      CHECK(uart.tx_len == 0);
      CHECK(!proto.read_reg(1, glove1::ADDR_TORQUE_ENABLE, 0, read_val, 5));
      CHECK(uart.tx_len == 0);
      CHECK(!proto.read_reg(1, glove1::ADDR_TORQUE_ENABLE, 5, read_val, 5));
      CHECK(uart.tx_len == 0);

      uint8_t ids33[33] = {};
      for (uint8_t i = 0; i < 33; i++) ids33[i] = (uint8_t)(i + 1);
      uint8_t sr33[33 * 4] = {};
      uart.tx_len = 0;
      CHECK(!proto.sync_read(glove1::ADDR_PRESENT_POSITION, 4, ids33, 33, sr33, 1, &alert));
      CHECK(uart.tx_len == 0);
      CHECK(!proto.sync_read(glove1::ADDR_PRESENT_POSITION, 4, ids33, 0, sr33, 1, &alert));
      CHECK(uart.tx_len == 0);
    }
  }

  // 9. Partial sync_read preserves upstream servo's 0x80 HW alert when downstream servo times out (NEON-5, CARBON-3).
  {
    const size_t n_alert = make_status_packet(1, 0x80, blk, 10, p1, sizeof p1);  // servo 1 sets 0x80; servo 2 silent
    uart.clear_rx();
    uart.arm_reply(p1, n_alert);
    alert = false;
    CHECK(!proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 10, ids, 2, out_buf, 3, &alert));
    CHECK(alert);
    CHECK(proto.idle_wait_pending());
  }
}

static void test_dxl2_skips_echoed_and_non_status_frames() {  // Council R5, OPUS-R5-3
  FakeClock clk;
  FakeUart uart;
  uart.clk = &clk;
  uart.echo = true;
  dxl2::Transport<FakeUart, FakeClock> proto(uart, clk);

  // 1. Echoed TX frame followed by valid Status Packet: write_reg (including stuffed TX bytes), read_reg, sync_read.
  uint8_t reply_ok[32];
  const size_t ok_n = make_status_packet(6, 0x00, nullptr, 0, reply_ok, sizeof reply_ok);
  uart.clear_rx();
  uart.arm_reply(reply_ok, ok_n);
  CHECK(proto.write_reg(6, glove1::ADDR_TORQUE_ENABLE, 0, 1, 5));

  // Stuffed echoed TX payload (0xFDFDFFFF produces FF FF FD FD in TX) followed by valid Status Packet.
  uart.clear_rx();
  uart.arm_reply(reply_ok, ok_n);
  CHECK(proto.write_reg(6, glove1::ADDR_PRESENT_POSITION, 0xFDFDFFFFu, 4, 5));

  const uint8_t pos_bytes[4] = {0x00, 0x08, 0x00, 0x00};  // 2048
  uint8_t pos_pkt[32];
  const size_t pos_n = make_status_packet(3, 0x00, pos_bytes, sizeof pos_bytes, pos_pkt, sizeof pos_pkt);
  uart.clear_rx();
  uart.arm_reply(pos_pkt, pos_n);
  uint32_t val = 0;
  CHECK(proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, val, 5));
  CHECK(val == 2048u);

  const uint8_t ids[2] = {1, 2};
  const uint8_t blk1[10] = {10, 0, 0, 0, 0, 0, 0x00, 0x08, 0x00, 0x00};
  const uint8_t blk2[10] = {20, 0, 0, 0, 0, 0, 0x01, 0x08, 0x00, 0x00};
  uint8_t p1[32], p2[32], both[64];
  const size_t n1 = make_status_packet(1, 0x00, blk1, sizeof blk1, p1, sizeof p1);
  const size_t n2 = make_status_packet(2, 0x00, blk2, sizeof blk2, p2, sizeof p2);
  memcpy(both, p1, n1);
  memcpy(both + n1, p2, n2);
  uart.clear_rx();
  uart.arm_reply(both, n1 + n2);
  uint8_t out_buf[20] = {};
  bool alert = false;
  CHECK(proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 10, ids, 2, out_buf, 5, &alert));
  CHECK(!alert && out_buf[0] == 10 && out_buf[10] == 20);

  // 2. Echoed TX frame ONLY (servo silent) -> times out and sets idle_wait_pending().
  uart.clear_rx();
  CHECK(!proto.write_reg(6, glove1::ADDR_TORQUE_ENABLE, 0, 1, 5));
  CHECK(proto.idle_wait_pending());

  // 3. Foreign non-status frames (3-byte PING + body containing false FF FF FD 00) + leading garbage + valid status.
  uart.echo = false;
  uint8_t stream[128];
  size_t sn = 0;
  // Leading noise including partial header sequences
  const uint8_t noise[] = {0xAA, 0xFF, 0xFF, 0x01, 0xFF, 0xFF, 0xFD, 0x01, 0xFF, 0xFF, 0xFD, 0xFF, 0x55};
  memcpy(stream + sn, noise, sizeof noise);
  sn += sizeof noise;
  // 3-byte-length PING instruction packet (pkt_len == 3: INST(0x01) + CRC(2))
  const uint8_t ping[] = {0xFF, 0xFF, 0xFD, 0x00, 0x01, 0x03, 0x00, 0x01, 0x19, 0x4E};
  memcpy(stream + sn, ping, sizeof ping);
  sn += sizeof ping;
  // Synthetic non-status frame (INST=0x03) whose payload+CRC embeds literal FF FF FD 00 (must be skipped by length, not H0!)
  const uint8_t false_hdr_non_status[] = {0xFF, 0xFF, 0xFD, 0x00, 0x02, 0x07, 0x00, 0x03,
                                          0xFF, 0xFF, 0xFD, 0x00, 0x12, 0x34};
  memcpy(stream + sn, false_hdr_non_status, sizeof false_hdr_non_status);
  sn += sizeof false_hdr_non_status;
  // Followed immediately by valid status for servo 3
  memcpy(stream + sn, pos_pkt, pos_n);
  sn += pos_n;

  uart.clear_rx();
  uart.arm_reply(stream, sn);
  val = 0;
  CHECK(proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, val, 5));
  CHECK(val == 2048u);

  // 4. Bounded byte scan: continuous garbage stream (and repeating non-status frames) terminates cleanly even with a
  // frozen clock (step_us = 0) instead of looping forever.
  struct FloodUart {
    size_t reads = 0;
    const uint8_t *pattern = nullptr;
    size_t pat_len = 0;
    int available() { return 1; }
    int read() {
      const uint8_t b = pattern ? pattern[reads % pat_len] : 0xAA;
      reads++;
      return b;
    }
    size_t write(const uint8_t *, size_t n) { return n; }
    void flush() {}
  };
  {
    FakeClock frozen_clk;
    frozen_clk.step_us = 0;
    FloodUart flood;
    dxl2::Transport<FloodUart, FakeClock> flood_proto(flood, frozen_clk);
    uint8_t dummy[4] = {};
    uint8_t err = 0;
    CHECK(!flood_proto.rx_status(3, dummy, 4, 5000, &err));
    CHECK(flood_proto.idle_wait_pending());
    CHECK(flood.reads == dxl2::MAX_RX_SCAN_BYTES + 1);
  }
  {
    FakeClock frozen_clk;
    frozen_clk.step_us = 0;
    FloodUart flood;
    flood.pattern = ping;
    flood.pat_len = sizeof ping;
    dxl2::Transport<FloodUart, FakeClock> flood_proto(flood, frozen_clk);
    uint8_t dummy[4] = {};
    uint8_t err = 0;
    CHECK(!flood_proto.rx_status(3, dummy, 4, 5000, &err));
    CHECK(flood_proto.idle_wait_pending());
    CHECK(flood.reads == dxl2::MAX_RX_SCAN_BYTES + 1);
  }
  // Exact MAX_RX_SCAN_BYTES (1024) acceptance vs 1025-byte abort (CARBON-R51-4 / OPUS-R51, kills DXL_03 / D11).
  {
    struct ExactBufUart {
      uint8_t buf[dxl2::MAX_RX_SCAN_BYTES + 32] = {};
      size_t head = 0, tail = 0;
      int available() const { return (int)(tail - head); }
      int read() { return head < tail ? buf[head++] : -1; }
      size_t write(const uint8_t *, size_t n) { return n; }
      void flush() {}
    };
    FakeClock exact_clk;
    exact_clk.step_us = 0;
    ExactBufUart u_ok;
    const size_t pad_ok = dxl2::MAX_RX_SCAN_BYTES - pos_n;
    memset(u_ok.buf, 0xAA, pad_ok);
    memcpy(u_ok.buf + pad_ok, pos_pkt, pos_n);
    u_ok.tail = dxl2::MAX_RX_SCAN_BYTES;
    dxl2::Transport<ExactBufUart, FakeClock> p_ok(u_ok, exact_clk);
    uint8_t out_ok[4] = {};
    uint8_t err_ok = 0;
    CHECK(p_ok.rx_status(3, out_ok, 4, 5000, &err_ok));
    CHECK(!p_ok.idle_wait_pending() && u_ok.head == dxl2::MAX_RX_SCAN_BYTES && !memcmp(out_ok, pos_bytes, 4));

    ExactBufUart u_over;
    const size_t pad_over = pad_ok + 1;
    memset(u_over.buf, 0xAA, pad_over);
    memcpy(u_over.buf + pad_over, pos_pkt, pos_n);
    u_over.tail = dxl2::MAX_RX_SCAN_BYTES + 1;
    dxl2::Transport<ExactBufUart, FakeClock> p_over(u_over, exact_clk);
    uint8_t out_over[4] = {};
    CHECK(!p_over.rx_status(3, out_over, 4, 5000, &err_ok));
    CHECK(p_over.idle_wait_pending() && u_over.head == dxl2::MAX_RX_SCAN_BYTES + 1);
  }
}

static void test_dxl2_preserves_hw_alert_with_protocol_error() {  // Council R5, OPUS-R5-4
  FakeClock clk;
  FakeUart uart;
  uart.clk = &clk;
  dxl2::Transport<FakeUart, FakeClock> proto(uart, clk);

  const uint8_t ids[2] = {1, 2};
  const uint8_t pos_bytes[4] = {0x00, 0x08, 0x00, 0x00};
  const uint8_t blk[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  uint8_t pkt[32], p1[32], p2[32], both[64];
  uint8_t out_buf[20] = {};

  // Test every protocol error code combined with Hardware Error Alert (0x81..0x87).
  for (uint8_t code = 1; code <= 7; code++) {
    const uint8_t err_code = (uint8_t)(dxl2::ERR_ALERT_BIT | code);

    // 1. Single write_reg with err = 0x81..0x87 (0 params): fails AND propagates err_out with 0x80 set.
    const size_t wn = make_status_packet(6, err_code, nullptr, 0, pkt, sizeof pkt);
    uart.clear_rx();
    uart.arm_reply(pkt, wn);
    uint8_t got_err = 0;
    CHECK(!proto.write_reg(6, glove1::ADDR_OPERATING_MODE, 0, 1, 5, &got_err));
    CHECK(got_err == err_code && (got_err & dxl2::ERR_ALERT_BIT) != 0);
    CHECK(proto.idle_wait_pending());

    // 2a. Single read_reg with err = 0x81..0x87 and 0 params (typical DXL error status): fails AND sets 0x80.
    const size_t rn0 = make_status_packet(3, err_code, nullptr, 0, pkt, sizeof pkt);
    uart.clear_rx();
    uart.arm_reply(pkt, rn0);
    uint32_t val = 99;
    got_err = 0;
    CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, val, 5, &got_err));
    CHECK(got_err == err_code && (got_err & dxl2::ERR_ALERT_BIT) != 0);

    // 2b. Single read_reg with err = 0x81..0x87 and full 4-byte payload: fails AND sets 0x80.
    const size_t rn4 = make_status_packet(3, err_code, pos_bytes, sizeof pos_bytes, pkt, sizeof pkt);
    uart.clear_rx();
    uart.arm_reply(pkt, rn4);
    got_err = 0;
    CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, val, 5, &got_err));
    CHECK(got_err == err_code && (got_err & dxl2::ERR_ALERT_BIT) != 0);

    // 3a. Sync Read: servo 1 replies with err = 0x81..0x87 (0 params): fails AND sets any_hw_alert = true.
    const size_t sn0 = make_status_packet(1, err_code, nullptr, 0, p1, sizeof p1);
    const size_t sn2 = make_status_packet(2, 0x00, blk, sizeof blk, p2, sizeof p2);
    memcpy(both, p1, sn0);
    memcpy(both + sn0, p2, sn2);
    uart.clear_rx();
    uart.arm_reply(both, sn0 + sn2);
    bool alert = false;
    CHECK(!proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 10, ids, 2, out_buf, 5, &alert));
    CHECK(alert);
    CHECK(proto.idle_wait_pending());

    // 3b. Sync Read: servo 1 ok, servo 2 replies with err = 0x81..0x87 (10 params): fails AND sets any_hw_alert = true.
    const size_t sn1_ok = make_status_packet(1, 0x00, blk, sizeof blk, p1, sizeof p1);
    const size_t sn2_err = make_status_packet(2, err_code, blk, sizeof blk, p2, sizeof p2);
    memcpy(both, p1, sn1_ok);
    memcpy(both + sn1_ok, p2, sn2_err);
    uart.clear_rx();
    uart.arm_reply(both, sn1_ok + sn2_err);
    alert = false;
    CHECK(!proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 10, ids, 2, out_buf, 5, &alert));
    CHECK(alert);
    CHECK(proto.idle_wait_pending());
  }

  // 4. Negative controls: bad CRC or wrong ID with err = 0x87 must NOT report alert or trust rx_err.
  {
    const size_t bad_n = make_status_packet(3, 0x87, nullptr, 0, pkt, sizeof pkt);
    pkt[bad_n - 1] ^= 0xFF;  // corrupt CRC
    uart.clear_rx();
    uart.arm_reply(pkt, bad_n);
    uint32_t val = 0;
    uint8_t got_err = 0xFF;
    CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, val, 5, &got_err));
    CHECK(got_err == 0);

    const size_t wrong_id_n = make_status_packet(5, 0x87, nullptr, 0, pkt, sizeof pkt);
    uart.clear_rx();
    uart.arm_reply(pkt, wrong_id_n);
    got_err = 0xFF;
    CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, val, 5, &got_err));
    CHECK(got_err == 0);
  }

  // 5. End-to-end Controller + dxl2::Transport: status err = 0x87 in tick() Sync Read trips "fault" on tick 1!
  {
    struct DxlSyncReadBus : FakeBus {
      FakeClock clk;
      FakeUart uart;
      dxl2::Transport<FakeUart, FakeClock> proto;
      bool inject_err87 = false;
      bool wire_alert = false;
      DxlSyncReadBus() : proto(uart, clk) { uart.clk = &clk; }
      bool read_state(int32_t *position, int16_t *current_ma) override {
        if (!inject_err87) {
          wire_alert = false;
          return FakeBus::read_state(position, current_ma);
        }
        uint8_t ids_all[NUM_JOINTS];
        for (int j = 0; j < NUM_JOINTS; j++) ids_all[j] = JOINTS[j].id;
        uint8_t pkt_err[32];
        const size_t en = make_status_packet(JOINTS[0].id, 0x87, nullptr, 0, pkt_err, sizeof pkt_err);
        uart.clear_rx();
        uart.arm_reply(pkt_err, en);
        uint8_t raw[NUM_JOINTS * 10] = {};
        const bool ok = proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 10, ids_all, NUM_JOINTS, raw, 3, &wire_alert);
        CHECK(!ok);
        return false;
      }
      bool hw_alert() const override { return wire_alert || FakeBus::hw_alert(); }
    };
    DxlSyncReadBus bus;
    glove1::Controller c(bus, false);
    uint32_t now = 1000;
    CHECK(c.begin(now) && c.handle("E", now, reply, sizeof reply) && c.enabled());
    bus.inject_err87 = true;
    now += CONTROL_PERIOD_MS;
    bus.advance(CONTROL_PERIOD_MS);
    c.tick(now);  // First tick only! Must release immediately with reason="fault" (not wait 3 ticks for "bus").
    CHECK(!c.enabled() && c.fault() && !strcmp(c.reason(), "fault"));
    for (auto &s : bus.servo) CHECK(s.torque == 0 && s.goal == 0);
  }
}

static void test_embedded_nul_bytes_are_rejected() {  // Audit 2026-12-07, GLOVE1-FWA-4
  Rig r;
  CHECK(r.c.begin(r.now));
  auto feed_buf = [&](const char *buf, size_t n) {
    bool done = false;
    for (size_t i = 0; i < n; i++) done = r.c.feed(buf[i], r.now, reply, sizeof reply);
    return done;
  };
  const char bad_e[] = {'E', '\0', 'g', 'a', 'r', 'b', 'a', 'g', 'e', '\n'};
  CHECK(feed_buf(bad_e, sizeof bad_e) && !strncmp(reply, "ERR", 3) && !r.c.enabled());
  CHECK(r.cmd("E") && r.c.enabled());
  r.run(90);
  const char bad_h[] = {'H', '\0', 'g', 'a', 'r', 'b', 'a', 'g', 'e', '\n'};
  CHECK(feed_buf(bad_h, sizeof bad_h) && !strncmp(reply, "ERR", 3));
  r.run(20);  // 110 ms since E: rejected NUL line did not refresh link timer
  CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
}

static void test_selective_eeprom_writes_on_mode_change() {  // Audit 2026-12-07, GLOVE1-FWA-3
  Rig r;
  CHECK(r.c.begin(r.now));
  for (auto &s : r.bus.servo) s.current_limit = EXEC_CURRENT_CAP_MA;  // only CURRENT_LIMIT differs
  r.bus.eeprom_writes = 0;
  r.bus.watchdog_pets = 0;
  CHECK(r.cmd("E") && r.c.enabled());
  CHECK(r.bus.eeprom_writes == NUM_JOINTS);  // 13 writes, not 52
  CHECK(r.bus.watchdog_pets >= NUM_JOINTS);  // watchdog fed per servo during E
}

static void test_slow_enable_does_not_self_timeout() {  // Audit 2026-12-07, GLOVE1-FWA-2
  Rig r;
  CHECK(r.c.begin(r.now));
  r.bus.live_clock_ms = &r.now;
  r.bus.write_delay_ms = 2;  // 13 * (~5 writes) * 2 ms = ~130 ms > LINK_TIMEOUT_MS!
  const uint32_t t_start = r.now;
  CHECK(r.c.handle("E", t_start, reply, sizeof reply));
  CHECK(r.now - t_start > LINK_TIMEOUT_MS);  // E genuinely took > 100 ms
  r.bus.write_delay_ms = 0;
  // Immediate tick right after slow E must NOT release with reason=link!
  char prefix[32];
  snprintf(prefix, sizeof prefix, "S %lu 1 ", (unsigned long)r.now);
  CHECK(!strncmp(reply, prefix, strlen(prefix)));
  r.now += 5;
  r.c.tick(r.now);
  CHECK(r.c.enabled() && r.torque_on() == NUM_JOINTS);
  // Full LINK_TIMEOUT_MS budget still runs from completion of E.
  r.run(LINK_TIMEOUT_MS - 10);
  CHECK(r.c.enabled());
  r.run(30);
  CHECK(!r.c.enabled() && !strcmp(r.c.reason(), "link"));
}

static void test_32bit_unsigned_timestamps_and_bounds() {  // Audit 2026-12-07, GLOVE1-FWA-12
  Rig r;
  r.now = 0x80000005u;  // 24.85 days uptime: MSB set in uint32_t
  CHECK(r.c.begin(r.now) && r.cmd("H"));
  CHECK(!strncmp(reply, "S 2147483653 ", 13));  // must not print negative on 32-bit or 64-bit
  // Out-of-range multi-turn encoder position (> 2e7 deg) must format as "nan", not overflow long UB.
  r.bus.servo[0].position = 250000000;
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("H") && strstr(reply, " nan "));
  // Large tick dt (200 ms between ticks while heartbeats stay within LINK_TIMEOUT_MS) must clamp slew dt to <= 50 ms.
  Rig dt_rig;
  CHECK(dt_rig.c.begin(dt_rig.now) && dt_rig.cmd("E"));
  char line[256];
  dt_rig.all("P", 30.0, line);
  CHECK(dt_rig.cmd(line));
  dt_rig.now += 80;
  CHECK(dt_rig.cmd("H"));
  dt_rig.now += 80;
  CHECK(dt_rig.cmd("H"));
  dt_rig.now += 40;
  CHECK(dt_rig.cmd("H"));     // 200 ms elapsed since last_tick_ms_, each H <= 80 ms <= LINK_TIMEOUT_MS
  dt_rig.c.tick(dt_rig.now);  // clamped dt=50 ms -> target = 18.0 deg (unclamped would be 30.0 deg)
  dt_rig.all("P", 0.0, line);
  CHECK(dt_rig.cmd(line));
  dt_rig.run(50);  // 5 * 3.6 deg = 18.0 deg back to 0.0 -> goal current returns to 0 (unclamped would still be > 0)
  CHECK(dt_rig.c.enabled() && dt_rig.bus.servo[0].goal == 0);
}

static void test_z_updates_angles_immediately_without_tick() {  // Audit 2026-12-07, GLOVE1-FWA-5
  Rig r;
  CHECK(r.c.begin(r.now));
  r.bus.servo[0].position = glove1::HOME_COUNTS + 100;
  r.run(CONTROL_PERIOD_MS);
  CHECK(fabs(r.c.angle(0) - 100.0 * 360.0 / COUNTS_PER_REV) < 1e-6);
  // Bare Z must update angle_[j] immediately (zero ticks elapsed before H).
  CHECK(r.cmd("Z") && r.c.angle(0) == 0.0);
  CHECK(r.cmd("H") && strstr(reply, " 0 1 0.00 "));
  // Z <counts> shifting zero back to 2048 must also refresh angle_[j] immediately without a tick.
  CHECK(r.cmd("Z 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048"));
  CHECK(fabs(r.c.angle(0) - 100.0 * 360.0 / COUNTS_PER_REV) < 1e-6);
  CHECK(r.cmd("H") && strstr(reply, " 0 1 8.79 "));
  // Bare Z when hub is off (bus down) must fail and preserve zero_[].
  r.bus.power = false;
  CHECK(!r.cmd("Z") && !strncmp(reply, "ERR", 3));
  CHECK(r.cmd("Z ?") && strstr(reply, "OK 2048 2048"));
}

static void test_range_rule_both_limits_negative_sign_position_mode_and_nan() {  // Audit 2026-12-07, GLOVE1-FWA-10
  // Verify upper (hi) AND lower (lo) range enforcement across +1 and all four sign==-1 joints (G05, G08, G09, G13),
  // in BOTH torque (T) and position (P) modes, plus limit(j, NAN, 0.0) == 0.0.
  const int joints[] = {1, 4, 7, 8, 12};
  char line[256];
  for (int j : joints) {
    CHECK(JOINTS[j].sign == (j == 1 ? 1 : -1));
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    CHECK(r.c.limit(j, NAN, 0.0) == 0.0);

    // 1. Beyond upper limit (hi + 2 deg): positive torque blocked (goal==0), negative torque allowed.
    const int32_t hi_pos = glove1::HOME_COUNTS + JOINTS[j].sign * (int)((JOINTS[j].hi + 2.0) * COUNTS_PER_REV / 360.0);
    r.bus.servo[j].position = hi_pos;
    r.all("T", 100.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.bus.servo[j].goal == 0);
    r.all("T", -100.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.bus.servo[j].goal == JOINTS[j].sign * -100);

    // 2. Beyond lower limit (lo - 2 deg): negative torque blocked (goal==0), positive torque allowed.
    const int32_t lo_pos = glove1::HOME_COUNTS + JOINTS[j].sign * (int)((JOINTS[j].lo - 2.0) * COUNTS_PER_REV / 360.0);
    r.bus.servo[j].position = lo_pos;
    r.all("T", -100.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.bus.servo[j].goal == 0);
    r.all("T", 100.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.bus.servo[j].goal == JOINTS[j].sign * 100);

    // 3. Position mode (P) past lo: target = lo - 6.4 < angle = lo - 1, rate > 0 -> outward want < 0 -> blocked to 0.
    r.bus.servo[j].position = glove1::HOME_COUNTS + JOINTS[j].sign * (int)((JOINTS[j].lo - 10.0) * COUNTS_PER_REV / 360.0);
    r.run(CONTROL_PERIOD_MS);
    r.all("T", 0.0, line);  // drop to T then back to P so target_ snaps to lo - 10
    CHECK(r.cmd(line));
    r.all("P", JOINTS[j].lo, line);
    CHECK(r.cmd(line));
    r.bus.servo[j].position = glove1::HOME_COUNTS + JOINTS[j].sign * (int)((JOINTS[j].lo - 1.0) * COUNTS_PER_REV / 360.0);
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.c.angle(j) <= JOINTS[j].lo && r.bus.servo[j].goal == 0);

    // 4. Position mode (P) past hi: target = hi + 6.4 > angle = hi + 1, rate < 0 -> outward want > 0 -> blocked to 0.
    r.bus.servo[j].position = glove1::HOME_COUNTS + JOINTS[j].sign * (int)((JOINTS[j].hi + 10.0) * COUNTS_PER_REV / 360.0);
    r.run(CONTROL_PERIOD_MS);
    r.all("T", 0.0, line);  // drop to T then back to P so target_ snaps to hi + 10
    CHECK(r.cmd(line));
    r.all("P", JOINTS[j].hi, line);
    CHECK(r.cmd(line));
    r.bus.servo[j].position = glove1::HOME_COUNTS + JOINTS[j].sign * (int)((JOINTS[j].hi + 1.0) * COUNTS_PER_REV / 360.0);
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.c.angle(j) >= JOINTS[j].hi && r.bus.servo[j].goal == 0);
  }
}

static void test_partial_enable_write_failures_mode_switch_and_wraparound() {  // Audit 2026-12-07, GLOVE1-FWA-10
  // 1. Partial enable failure: servos 0..5 enable, servo 6 fails TORQUE_ENABLE=1 -> releases ALL 13!
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    r.bus.fail_enable_at = 6;
    CHECK(!r.cmd("E") && strstr(reply, "ERR bus") && !r.c.enabled() && r.torque_on() == 0);
    r.bus.fail_enable_at = -1;
    CHECK(r.cmd("E") && r.c.enabled() && r.torque_on() == NUM_JOINTS);
  }

  // 2. write_currents() consecutive failures count towards BUS_ERROR_LIMIT release even when read_state() succeeds.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    r.bus.fail_writes = 10;
    for (int i = 0; i < 3; i++) {
      CHECK(r.cmd("H"));
      r.run(CONTROL_PERIOD_MS);
    }
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "bus"));
  }

  // 3. T <-> P mode transitions while enabled: T->P snaps target_ to current angle_; P->T stops PD immediately.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    // Move joint 0 to +10 deg in T mode.
    const double deg10 = 10.0;
    r.bus.servo[0].position = glove1::HOME_COUNTS + (int)(deg10 * COUNTS_PER_REV / 360.0 + 0.5);
    char line[256];
    r.all("T", 0.0, line);
    CHECK(r.cmd(line));
    r.run(20);  // angle_[0] = ~10 deg, rate_[0] = 0
    // Switch T -> P asking for current angle (10 deg): target_ must snap to ~10 deg so PD asks ~0 mA (not -300 mA!).
    r.all("P", r.c.angle(0), line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(abs(r.bus.servo[0].goal) <= 2);
    // Now command P to +15 deg -> PD drives positive; switch P -> T 0.0 -> PD stops immediately (goal == 0)!
    r.all("P", 15.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.bus.servo[0].goal > 0);
    r.all("T", 0.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.bus.servo[0].goal == 0);
  }

  // 4. 32-bit millis() wraparound across 0xFFFFFFFF -> 0x00000000: link timeout still releases within RELEASE_TIME_MS.
  {
    Rig r;
    r.now = 0xFFFFFFC0u;  // 64 ms before wraparound
    CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
    r.run(LINK_TIMEOUT_MS);  // wraps past 0 to 0x00000024u -> still enabled at 100 ms
    CHECK(r.c.enabled() && r.torque_on() == NUM_JOINTS);
    r.run(RELEASE_TIME_MS - LINK_TIMEOUT_MS);  // 120 ms -> released with reason=link
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
  }
}

static void test_reentrant_enable_zeroes_all_currents_before_configure() {  // Audit 2026-12-07, NEON-3
  struct SpyBus : FakeBus {
    bool saw_first_cfg = false;
    int16_t servo12_goal_at_cfg0 = 999;
    bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t size) override {
      if (!saw_first_cfg && id == JOINTS[0].id && addr == glove1::ADDR_TORQUE_ENABLE && value == 0) {
        saw_first_cfg = true;
        servo12_goal_at_cfg0 = servo[NUM_JOINTS - 1].goal;
      }
      return FakeBus::write(id, addr, value, size);
    }
  };
  SpyBus bus;
  glove1::Controller c(bus, false);
  uint32_t now = 1000;
  CHECK(c.begin(now));
  CHECK(c.handle("E", now, reply, sizeof reply) && c.enabled());
  char line[256] = "T";
  for (int j = 0; j < NUM_JOINTS; j++) strcat(line, " 155.0");
  CHECK(c.handle(line, now, reply, sizeof reply));
  now += CONTROL_PERIOD_MS;
  bus.advance(CONTROL_PERIOD_MS);
  c.tick(now);
  CHECK(bus.servo[NUM_JOINTS - 1].driving() && abs(bus.servo[NUM_JOINTS - 1].goal) == WORN_CURRENT_CAP_MA);
  // Re-entrant E while enabled: all 13 servos must be zeroed via Sync Write BEFORE configure() touches Servo 0!
  bus.saw_first_cfg = false;
  bus.servo12_goal_at_cfg0 = 999;
  bus.dead = 0;  // Servo 0 unresponsive during re-entrant E
  CHECK(!c.handle("E", now, reply, sizeof reply) && !c.enabled());
  CHECK(bus.saw_first_cfg && bus.servo12_goal_at_cfg0 == 0);
}

static void test_partial_sync_read_upstream_hw_alert_releases_on_tick_1() {  // Audit 2026-12-07, NEON-5, CARBON-3
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
  char line[256];
  r.all("T", 100.0, line);
  CHECK(r.cmd(line));
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.c.enabled() && r.torque_on() == NUM_JOINTS);
  // Upstream servo 11 flags hardware error (0x80) while end-of-chain servo 12 browns out in the same Sync Read:
  // controller must release immediately on tick 1 with reason="fault" (not wait 3 ticks for reason="bus").
  r.bus.servo[NUM_JOINTS - 2].hw_error = 0x01;
  r.bus.dead = NUM_JOINTS - 1;
  r.run(CONTROL_PERIOD_MS);  // ONLY 1 tick!
  CHECK(!r.c.enabled() && r.c.fault() && !strcmp(r.c.reason(), "fault"));
  for (int j = 0; j < NUM_JOINTS - 1; j++) CHECK(r.bus.servo[j].torque == 0 && r.bus.servo[j].goal == 0);
}

static void test_enable_pose_read_upstream_hw_alert_reports_fault() {  // Audit 2026-12-07, OPUS-1
  struct SpyBus : FakeBus {
    bool armed = false;
    bool read_state(int32_t *position, int16_t *current_ma) override {
      if (armed) {
        armed = false;
        servo[NUM_JOINTS - 2].hw_error = 0x01;
        dead = NUM_JOINTS - 1;
      }
      return FakeBus::read_state(position, current_ma);
    }
  };
  SpyBus bus;
  glove1::Controller c(bus, false);
  uint32_t now = 1000;
  CHECK(c.begin(now) && !c.fault() && !c.enabled());
  bus.armed = true;
  CHECK(!c.handle("E", now, reply, sizeof reply));
  CHECK(!bus.armed);
  CHECK(!c.enabled());
  CHECK(c.fault());
  CHECK(!strcmp(c.reason(), "fault"));
  CHECK(!strcmp(reply, "ERR fault: a servo reports a hardware error"));
  for (int j = 0; j < NUM_JOINTS; j++) CHECK(bus.servo[j].torque == 0);

  // Subcase 2 (NEON-R23-2 M24 / OPUS-R23-1): successful read_angles(0.0) in E carrying 0x80 HW alert
  // must ALSO latch fault, release, and reply "ERR fault: ..." (even if servos would still accept torque).
  {
    struct SuccessAlertSpyBus : FakeBus {
      bool armed = false;
      bool set_hw_err = false;
      bool read_state(int32_t *position, int16_t *current_ma) override {
        const bool ok = FakeBus::read_state(position, current_ma);
        if (armed) {
          armed = false;
          if (set_hw_err) servo[4].hw_error = 0x01;
          hw_alert_ = true;
        }
        return ok;
      }
    };
    for (int mode = 0; mode < 2; mode++) {
      SuccessAlertSpyBus sbus;
      sbus.set_hw_err = (mode == 1);
      glove1::Controller sc(sbus, false);
      uint32_t t = 1000;
      CHECK(sc.begin(t) && !sc.fault() && !sc.enabled());
      sbus.armed = true;
      CHECK(!sc.handle("E", t, reply, sizeof reply));
      CHECK(!sbus.armed);
      CHECK(!sc.enabled());
      CHECK(sc.fault());
      CHECK(!strcmp(sc.reason(), "fault"));
      CHECK(!strcmp(reply, "ERR fault: a servo reports a hardware error"));
      for (int j = 0; j < NUM_JOINTS; j++) CHECK(sbus.servo[j].torque == 0);
    }
  }
}

static void test_failed_read_and_unconfirmed_release_clear_fresh_immediately() {  // Council R5, CARBON-R5-2
  // 1. Failed E pose read (fail_reads=1) must immediately mark bus=down (zero ticks elapsed).
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    CHECK(r.cmd("Q") && strstr(reply, "bus=ok"));
    r.bus.fail_reads = 1;
    CHECK(!r.cmd("E") && strstr(reply, "ERR bus") && !r.c.enabled());
    CHECK(r.cmd("Q") && strstr(reply, "bus=down"));
  }
  // 2. Failed E on a dead hub (power=false -> configure fails -> release("fault") fails torque-off) -> immediate bus=down.
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    CHECK(r.cmd("Q") && strstr(reply, "bus=ok"));
    r.bus.power = false;
    CHECK(!r.cmd("E") && strstr(reply, "ERR fault") && !r.c.enabled());
    CHECK(r.cmd("Q") && strstr(reply, "bus=down"));
  }
  // 3. Unconfirmed TORQUE_ENABLE=0 on X (deaf servo, off_[5]=true) must immediately mark bus=down (zero ticks elapsed).
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    CHECK(r.cmd("Q") && strstr(reply, "bus=ok"));
    r.bus.deaf = 5;
    r.bus.deaf_writes = 10;
    CHECK(r.cmd("X") && !r.c.enabled());
    CHECK(r.bus.servo[5].driving());
    CHECK(r.cmd("Q") && strstr(reply, "bus=down"));
  }
  // 4. Control: X on a healthy bus where all 13 servos confirm TORQUE_ENABLE=0 keeps bus=ok immediately.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    CHECK(r.cmd("X") && !r.c.enabled() && r.torque_on() == 0);
    CHECK(r.cmd("Q") && strstr(reply, "bus=ok"));
  }
  // 5. Bare Z on a dead bus must also immediately clear bus=ok so Q reports bus=down with zero ticks elapsed.
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    CHECK(r.cmd("Q") && strstr(reply, "bus=ok"));
    r.bus.power = false;
    CHECK(!r.cmd("Z") && strstr(reply, "ERR home: servo bus down"));
    CHECK(r.cmd("Q") && strstr(reply, "bus=down"));
  }
}

static void test_nonblocking_reply_tx_never_stalls_tick_or_corrupts_framing() {  // Council R6, NEON-R6-1
  // SAMD21-like single-bank Bulk IN USB sink: write() sets bank_busy=true (BK1RDY=1) until host_drain() clears it.
  // Any attempt to call write() while bank_busy==true or with len > 63 would block 70 ms on SAMD21 and fails CHECK.
  struct FakeUsbSink {
    char wire[8192] = {};
    size_t wire_len = 0;
    bool bank_busy = false;
    bool return_bogus_minus1 = false;
    int max_chunk_seen = 0;
    int write_calls = 0;
    int blocked_violations = 0;
    int max_avail = 63;
    size_t max_write_return = 63;
    bool return_zero = false;

    int availableForWrite() const { return bank_busy ? 0 : max_avail; }
    size_t write(const uint8_t *data, size_t len) {
      write_calls++;
      if (bank_busy || len > 63) blocked_violations++;
      if ((int)len > max_chunk_seen) max_chunk_seen = (int)len;
      if (return_zero) return 0;
      if (return_bogus_minus1) return (size_t)-1;  // simulates arduino:samd CDC.cpp returning (uint32_t)-1 on reset
      const size_t n = len < max_write_return ? len : max_write_return;
      for (size_t i = 0; i < n && wire_len + 1 < sizeof wire; ++i) wire[wire_len++] = (char)data[i];
      wire[wire_len] = 0;
      bank_busy = true;
      return n;
    }
    void host_drain() { bank_busy = false; }
    void clear_wire() {
      wire_len = 0;
      wire[0] = 0;
    }
  };

  // 1. Multi-packet streaming of full S and L replies in <=63 B chunks, including ring-buffer wraparound.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    glove1::ReplyTx tx;
    FakeUsbSink sink;

    CHECK(r.cmd("L"));
    char expected_l[520];
    snprintf(expected_l, sizeof expected_l, "%s\r\n", reply);
    CHECK(strlen(expected_l) > 200);
    tx.send_line(reply, r.now);

    // Pump repeatedly across multiple host drains to wrap past CAPACITY (2048 B) as well.
    for (int rep = 0; rep < 10; ++rep) {
      if (rep > 0) tx.send_line(reply, r.now);
      sink.clear_wire();
      int guard = 0;
      while ((tx.pending() || tx.sep_pending() > 0) && guard++ < 64) {
        tx.pump(sink, r.now);
        sink.host_drain();
      }
      CHECK(!tx.pending() && tx.sep_pending() == 0);
      CHECK(!strcmp(sink.wire, expected_l));
    }
    CHECK(sink.blocked_violations == 0);
    CHECK(sink.max_chunk_seen == 63);
    CHECK(tx.dropped() == 0);
  }

  // 2. Hung host near link timeout: stalled USB TX NEVER blocks loop() / tick(); joints release within RELEASE_TIME_MS.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    char line[256];
    r.all("T", 155.0, line);
    CHECK(r.cmd(line));
    r.run(90);  // t = now + 90 ms; servos still holding 155 mA
    CHECK(r.c.enabled() && r.torque_on() == NUM_JOINTS);

    glove1::ReplyTx tx;
    FakeUsbSink sink;
    // Host sends rejected line at t = +95 ms and hangs without draining USB Bulk IN.
    r.now += 5;
    CHECK(!r.cmd("bogus"));
    tx.send_line(reply, r.now);
    tx.pump(sink, r.now);
    CHECK(sink.bank_busy);  // Bank 1 occupied and host is NOT draining it!

    // Queue another big state reply while stalled; loop ticks keep running every 10 ms without blocking!
    char big_s[256];
    memset(big_s, 'A', 180);
    big_s[180] = 0;
    tx.send_line(big_s, r.now);
    const int writes_before = sink.write_calls;

    // Advance 25 ms (total 120 ms = RELEASE_TIME_MS since last accepted T): tick() runs cleanly and releases!
    for (int step = 0; step < 3; ++step) {
      tx.pump(sink, r.now);
      r.now += CONTROL_PERIOD_MS;
      r.bus.advance(CONTROL_PERIOD_MS);
      r.c.tick(r.now);
    }
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
    CHECK(sink.write_calls == writes_before);  // zero writes attempted while BK1RDY == 1
    CHECK(sink.blocked_violations == 0);

    // Advance past STALL_TIMEOUT_MS (60 ms): stalled queued reply drops cleanly!
    r.now += glove1::ReplyTx::STALL_TIMEOUT_MS;
    tx.pump(sink, r.now);
    CHECK(!tx.pending() && tx.dropped() >= 1);
  }

  // 3. Partial-line stall drop emits poisoned "\0\r\n" recovery separator before the next reply ("OK") on recovery.
  {
    glove1::ReplyTx tx;
    FakeUsbSink sink;
    char long_reply[200];
    memset(long_reply, 'S', 180);
    long_reply[180] = 0;
    tx.send_line(long_reply, 1000);
    tx.pump(sink, 1000);  // first 63 bytes enter Bank 1 -> mid_line_ == true
    CHECK(sink.wire_len == 63 && sink.bank_busy && tx.pending());

    // Host hangs for STALL_TIMEOUT_MS -> remainder of long_reply drops and sep_pending_ latches to 3 ("\0\r\n").
    tx.pump(sink, 1000 + glove1::ReplyTx::STALL_TIMEOUT_MS);
    CHECK(!tx.pending() && tx.dropped() == 1 && tx.sep_pending() == 3);

    // Host recovers and sends X -> "OK" queued; wire receives "\0\r\n" FIRST (poisoning the 63 B prefix), then "OK\r\n"!
    tx.send_line("OK", 1070);
    sink.host_drain();
    tx.pump(sink, 1070);  // sends "\0\r\n" (one USB packet)
    CHECK(tx.sep_pending() == 0 && tx.pending() && sink.bank_busy);
    sink.host_drain();
    tx.pump(sink, 1071);  // sends "OK\r\n"
    CHECK(!tx.pending() && tx.sep_pending() == 0);
    CHECK(sink.wire_len == 63 + 3 + 4);
    CHECK(!memcmp(sink.wire + 63, "\0\r\nOK\r\n", 7));
    CHECK(sink.blocked_violations == 0);

    // NEON-R24-2 / OPUS-R24-2 (serial_tx.hpp:118, kills M5 / s_sep_midline_keep):
    // After a mid-line drop's "\0\r\n" drains, mid_line_ MUST be cleared so dropping a subsequent *unstarted*
    // whole line on stall does NOT emit a spurious extra "\0\r\n" poison separator.
    {
      glove1::ReplyTx tx2;
      FakeUsbSink sink2;
      tx2.send_line(long_reply, 1000);
      tx2.pump(sink2, 1000);  // 63 bytes enter Bank 1 -> mid_line_ == true
      tx2.pump(sink2, 1000 + glove1::ReplyTx::STALL_TIMEOUT_MS);  // mid-line drop -> sep_pending_ == 3
      CHECK(!tx2.pending() && tx2.sep_pending() == 3);
      sink2.host_drain();
      tx2.pump(sink2, 1070);  // drains "\0\r\n" -> sep_pending_ == 0 and MUST clear mid_line_ = false!
      CHECK(tx2.sep_pending() == 0 && !tx2.pending() && sink2.bank_busy);
      // Keep Bank 1 stalled while queuing a new unstarted whole line, then stall-drop it.
      tx2.send_line("UNSTARTED", 1075);
      tx2.pump(sink2, 1075 + glove1::ReplyTx::STALL_TIMEOUT_MS);
      CHECK(!tx2.pending() && tx2.sep_pending() == 0);
    }

    // OPUS-R24-2 (serial_tx.hpp:79 s_trunc_len & :90 s_crlf_scrub):
    // Overlong lines (600 B and 2100 B > CAPACITY) truncate cleanly to MAX_REPLY_LEN (511) + "\r\n",
    // and embedded CR/LF inside a reply are scrubbed to spaces so one reply never splits into two lines.
    {
      const size_t lens[] = {600, 2100};
      for (size_t L : lens) {
        glove1::ReplyTx tx3;
        FakeUsbSink sink3;
        char huge[2105];
        memset(huge, 'A', L);
        huge[L] = 0;
        tx3.send_line(huge, 1000);
        int guard = 0;
        while (tx3.pending() && guard++ < 64) {
          tx3.pump(sink3, 1000);
          sink3.host_drain();
        }
        CHECK(!tx3.pending() && tx3.dropped() == 0);
        CHECK(sink3.wire_len == glove1::ReplyTx::MAX_REPLY_LEN + 2);
        CHECK(!memcmp(sink3.wire + glove1::ReplyTx::MAX_REPLY_LEN, "\r\n", 2));
        bool all_a = true;
        for (size_t i = 0; i < glove1::ReplyTx::MAX_REPLY_LEN; ++i) all_a = all_a && (sink3.wire[i] == 'A');
        CHECK(all_a);
      }
      glove1::ReplyTx tx4;
      FakeUsbSink sink4;
      tx4.send_line("L1\rL2\nL3", 2000);
      tx4.pump(sink4, 2000);
      CHECK(!tx4.pending() && !strcmp(sink4.wire, "L1 L2 L3\r\n"));
    }
  }

  // 4. Hardware Bulk IN drain across a slow 120 ms command (E) makes progress and refreshes last_progress_ms_ with 0 drops,
  //    bogus (size_t)-1 write return does not corrupt ring indices, and 32-bit wraparound works cleanly.
  {
    glove1::ReplyTx tx;
    FakeUsbSink sink;
    char long_first[80];
    memset(long_first, 'F', 70);
    long_first[70] = 0;
    tx.send_line(long_first, 1000);
    sink.bank_busy = true;
    // While CPU is busy inside a 120 ms E, SAMD21 USB hardware clears BK1RDY when the healthy host drains Bank 1.
    sink.host_drain();
    tx.pump(sink, 1120);  // avail > 0 -> writes 63 B and refreshes last_progress_ms_ to 1120, 0 drops!
    CHECK(tx.pending() && tx.dropped() == 0 && sink.bank_busy && sink.wire_len == 63);
    // Explicitly assert last_progress_ms_ was refreshed to 1120 (not still 1000): still pending at 1120 + STALL_TIMEOUT_MS - 1.
    tx.pump(sink, 1120 + glove1::ReplyTx::STALL_TIMEOUT_MS - 1);
    CHECK(tx.pending() && tx.dropped() == 0);
    sink.host_drain();
    tx.pump(sink, 1120 + glove1::ReplyTx::STALL_TIMEOUT_MS - 1);  // drains remaining 9 B cleanly
    CHECK(!tx.pending() && tx.dropped() == 0 && sink.wire_len == 72);

    // Bogus (size_t)-1 return (arduino:samd CDC.cpp reset quirk) leaves ring intact (ASan+UBSan safe).
    tx.send_line("THIRD", 1185);
    sink.host_drain();
    sink.return_bogus_minus1 = true;
    tx.pump(sink, 1190);
    CHECK(tx.pending() && tx.dropped() == 0);
    sink.return_bogus_minus1 = false;
    sink.clear_wire();
    for (int i = 0; i < 4; ++i) {
      tx.pump(sink, 1195 + (uint32_t)i);
      sink.host_drain();
    }
    CHECK(!tx.pending() && !strcmp(sink.wire, "THIRD\r\n"));

    // 32-bit millis() rollover across 0xFFFFFFFF -> 0x00000000 still triggers stall drop cleanly.
    tx.send_line("WRAP", 0xFFFFFFE0u);
    sink.bank_busy = true;
    tx.pump(sink, 0x00000010u);  // elapsed = 48 ms < 60 ms -> still pending
    CHECK(tx.pending());
    tx.pump(sink, 0x0000001Cu);  // elapsed = 60 ms >= STALL_TIMEOUT_MS -> dropped
    CHECK(!tx.pending() && tx.dropped() == 1);
  }

  // 5. Ring overflow drops oldest whole lines first while preserving newest reply and poisoned NUL+CR/LF separator
  //    (OPUS-R48-2: verify exact single-line AND multi-line eviction FIFO suffixes, killing while->if & drop-all).
  {
    // 5a. Single mid-line eviction: exact dropped() == 1 and exact preserved 4 x 501 B + "OK\r\n" suffix (2011 B).
    glove1::ReplyTx tx;
    FakeUsbSink sink;
    char big[500];
    memset(big, 'B', 499);
    big[499] = 0;
    tx.send_line(big, 2000);
    tx.pump(sink, 2000);  // 63 bytes of line 0 sent -> mid_line_ = true
    CHECK(sink.bank_busy);
    // Queue 4 more 501-byte lines + OK -> 438 + 2004 + 4 = 2446 > CAPACITY (2048 B), forcing oldest mid-line drop + sep_pending_ = 3.
    tx.send_line(big, 2001);
    tx.send_line(big, 2002);
    tx.send_line(big, 2003);
    tx.send_line(big, 2004);
    tx.send_line("OK", 2005);
    CHECK(tx.dropped() == 1 && tx.sep_pending() == 3);
    sink.clear_wire();
    sink.host_drain();
    int guard = 0;
    while ((tx.pending() || tx.sep_pending() > 0) && guard++ < 64) {
      tx.pump(sink, 2005);
      sink.host_drain();
    }
    CHECK(!tx.pending() && tx.sep_pending() == 0);
    CHECK(sink.wire_len == 3 + 4 * 501 + 4);
    CHECK(!memcmp(sink.wire, "\0\r\n", 3));
    for (int k = 0; k < 4; ++k) {
      const char *line_ptr = sink.wire + 3 + (size_t)k * 501;
      CHECK(!memcmp(line_ptr, big, 499) && !memcmp(line_ptr + 499, "\r\n", 2));
    }
    CHECK(!memcmp(sink.wire + sink.wire_len - 4, "OK\r\n", 4));
    CHECK(sink.blocked_violations == 0);

    // 5b. Multi-line eviction with mid-line poison: 300 x "Lnnn\r\n" (1800 B), pump one 63 B chunk (leaves L010
    //     partially sent -> mid_line_ = true, 1737 B queued, 311 B free), then enqueue one 511-char 'Q' line
    //     (need = 513 B). Requires dropping 35 lines (L010 remainder 3 B + L011..L044 = 204 B -> 207 B freed),
    //     preserving exact FIFO suffix L045..L299 + Q (2109 B total on wire) with zero spliced fragments.
    {
      glove1::ReplyTx txm;
      FakeUsbSink sinkm;
      char tag[8];
      for (int i = 0; i < 300; ++i) {
        snprintf(tag, sizeof tag, "L%03d", i);
        txm.send_line(tag, 3000 + (uint32_t)i);
      }
      txm.pump(sinkm, 3300);  // sends 63 B: L000\r\n..L009\r\n (60 B) + "L01" (3 B)
      CHECK(sinkm.wire_len == 63 && sinkm.bank_busy && txm.dropped() == 0);

      char big_q[glove1::ReplyTx::MAX_REPLY_LEN + 1];
      memset(big_q, 'Q', glove1::ReplyTx::MAX_REPLY_LEN);
      big_q[glove1::ReplyTx::MAX_REPLY_LEN] = 0;
      txm.send_line(big_q, 3301);
      CHECK(txm.dropped() == 35 && txm.sep_pending() == 3 && txm.pending());

      sinkm.host_drain();
      int mguard = 0;
      while ((txm.pending() || txm.sep_pending() > 0) && mguard++ < 128) {
        txm.pump(sinkm, 3302);
        sinkm.host_drain();
      }
      CHECK(!txm.pending() && txm.sep_pending() == 0 && txm.dropped() == 35);
      CHECK(sinkm.blocked_violations == 0);

      char expected[2200];
      size_t exp_len = 0;
      for (int i = 0; i < 10; ++i) {
        exp_len += (size_t)snprintf(expected + exp_len, sizeof expected - exp_len, "L%03d\r\n", i);
      }
      memcpy(expected + exp_len, "L01", 3);
      exp_len += 3;
      CHECK(exp_len == 63);
      memcpy(expected + exp_len, "\0\r\n", 3);
      exp_len += 3;
      for (int i = 45; i < 300; ++i) {
        exp_len += (size_t)snprintf(expected + exp_len, sizeof expected - exp_len, "L%03d\r\n", i);
      }
      memcpy(expected + exp_len, big_q, glove1::ReplyTx::MAX_REPLY_LEN);
      exp_len += glove1::ReplyTx::MAX_REPLY_LEN;
      memcpy(expected + exp_len, "\r\n", 2);
      exp_len += 2;
      CHECK(exp_len == 2109);
      CHECK(sinkm.wire_len == exp_len && !memcmp(sinkm.wire, expected, exp_len));
    }

    // 5c. Multi-line eviction WITHOUT mid-line poison: 300 x "Mnnn\r\n" (1800 B, unpumped -> mid_line_ = false,
    //     248 B free), then enqueue 511-char 'R' (need = 513 B). Evicts 45 complete lines M000..M044 (270 B)
    //     with sep_pending() == 0 and preserves exact FIFO suffix M045..M299 + R (2043 B, zero NUL bytes).
    {
      glove1::ReplyTx txu;
      FakeUsbSink sinku;
      char tag[8];
      for (int i = 0; i < 300; ++i) {
        snprintf(tag, sizeof tag, "M%03d", i);
        txu.send_line(tag, 4000 + (uint32_t)i);
      }
      char big_r[glove1::ReplyTx::MAX_REPLY_LEN + 1];
      memset(big_r, 'R', glove1::ReplyTx::MAX_REPLY_LEN);
      big_r[glove1::ReplyTx::MAX_REPLY_LEN] = 0;
      txu.send_line(big_r, 4301);
      CHECK(txu.dropped() == 45 && txu.sep_pending() == 0 && txu.pending());

      int uguard = 0;
      while ((txu.pending() || txu.sep_pending() > 0) && uguard++ < 128) {
        txu.pump(sinku, 4302);
        sinku.host_drain();
      }
      CHECK(!txu.pending() && txu.sep_pending() == 0 && txu.dropped() == 45);
      CHECK(sinku.blocked_violations == 0);

      char expected[2200];
      size_t exp_len = 0;
      for (int i = 45; i < 300; ++i) {
        exp_len += (size_t)snprintf(expected + exp_len, sizeof expected - exp_len, "M%03d\r\n", i);
      }
      memcpy(expected + exp_len, big_r, glove1::ReplyTx::MAX_REPLY_LEN);
      exp_len += glove1::ReplyTx::MAX_REPLY_LEN;
      memcpy(expected + exp_len, "\r\n", 2);
      exp_len += 2;
      CHECK(exp_len == 2043);
      CHECK(sinku.wire_len == exp_len && !memcmp(sinku.wire, expected, exp_len));
      CHECK(memchr(sinku.wire, '\0', sinku.wire_len) == nullptr);
    }
  }

  // 6. OPUS-R49-2: Pin ReplyTx stall-timer and mid-line bookkeeping contracts (killing T18, T23, T24, T25).
  {
    // 6a. Slow-but-healthy host draining one 63-byte packet per 10 ms for a maximal 511-char reply (9 packets,
    //     80 ms total > STALL_TIMEOUT_MS = 60 ms) while loop() pumps every 1 ms: must deliver all 513 bytes
    //     with dropped() == 0 and 0 NUL bytes (kills T25, serial_tx.hpp:132).
    {
      glove1::ReplyTx tx;
      FakeUsbSink sink;
      char full_reply[glove1::ReplyTx::MAX_REPLY_LEN + 1];
      memset(full_reply, 'P', glove1::ReplyTx::MAX_REPLY_LEN);
      full_reply[glove1::ReplyTx::MAX_REPLY_LEN] = 0;
      tx.send_line(full_reply, 1000);
      for (uint32_t dt = 0; dt <= 100 && (tx.pending() || tx.sep_pending() > 0); ++dt) {
        if (dt > 0 && (dt % 10u) == 0) sink.host_drain();
        tx.pump(sink, 1000 + dt);
      }
      CHECK(!tx.pending() && tx.sep_pending() == 0 && tx.dropped() == 0);
      CHECK(sink.wire_len == glove1::ReplyTx::MAX_REPLY_LEN + 2);
      CHECK(memchr(sink.wire, '\0', sink.wire_len) == nullptr);
      CHECK(!memcmp(sink.wire, full_reply, glove1::ReplyTx::MAX_REPLY_LEN));
      CHECK(!memcmp(sink.wire + glove1::ReplyTx::MAX_REPLY_LEN, "\r\n", 2));
      CHECK(sink.blocked_violations == 0);
    }

    // 6b. Stalled host with send_line() every 10 ms for 1 s (total queued << CAPACITY so drops must come from
    //     STALL_TIMEOUT_MS, not ring overflow): on recovery, dropped() > 0 and oldest delivered reply age is
    //     <= STALL_TIMEOUT_MS (kills T18, serial_tx.hpp:85-87).
    {
      glove1::ReplyTx tx;
      FakeUsbSink sink;
      sink.bank_busy = true;
      char tag[16];
      for (uint32_t t = 0; t <= 1000; t += 10) {
        snprintf(tag, sizeof tag, "T%04u", (unsigned)t);
        tx.send_line(tag, t);
        tx.pump(sink, t);
      }
      CHECK(tx.dropped() > 0 && tx.pending());
      sink.host_drain();
      int guard = 0;
      while ((tx.pending() || tx.sep_pending() > 0) && guard++ < 64) {
        tx.pump(sink, 1000);
        sink.host_drain();
      }
      CHECK(!tx.pending() && tx.sep_pending() == 0);
      unsigned oldest_ts = 0;
      CHECK(sscanf(sink.wire, "T%u", &oldest_ts) == 1);
      CHECK(oldest_ts <= 1000u && (1000u - oldest_ts) <= glove1::ReplyTx::STALL_TIMEOUT_MS);
      CHECK(sink.blocked_violations == 0);
    }

    // 6c. Chunk boundary landing EXACTLY at '\r' (62-char payload + '\r' = 63 bytes written, '\n' still queued),
    //     followed by a stall: must still latch mid_line_ = true and emit "\0\r\n" so wire contains "\r\0\r\nOK\r\n"
    //     instead of splicing "\rOK\r\n" (kills T23, serial_tx.hpp:129).
    {
      glove1::ReplyTx tx;
      FakeUsbSink sink;
      char msg62[63];
      memset(msg62, 'A', 62);
      msg62[62] = 0;
      tx.send_line(msg62, 1000);
      tx.pump(sink, 1000);  // writes 63 bytes: 62x 'A' + '\r'; '\n' remains queued!
      CHECK(sink.wire_len == 63 && sink.wire[62] == '\r' && tx.pending() && sink.bank_busy);
      tx.pump(sink, 1000 + glove1::ReplyTx::STALL_TIMEOUT_MS);  // stall drops '\n' -> MUST latch sep_pending_ == 3
      CHECK(!tx.pending() && tx.dropped() == 1 && tx.sep_pending() == 3);
      tx.send_line("OK", 1070);
      sink.host_drain();
      tx.pump(sink, 1070);  // sends "\0\r\n"
      CHECK(tx.sep_pending() == 0 && tx.pending());
      sink.host_drain();
      tx.pump(sink, 1071);  // sends "OK\r\n"
      CHECK(!tx.pending() && tx.sep_pending() == 0);
      CHECK(sink.wire_len == 63 + 3 + 4);
      CHECK(!memcmp(sink.wire + 62, "\r\0\r\nOK\r\n", 8));
      CHECK(sink.blocked_violations == 0);
    }

    // 6d. Separator write at t0 refreshes last_progress_ms_, then subsequent data write blocked: queued reply
    //     MUST still be pending at t0 + 59 and dropped at t0 + 60 (kills T24, serial_tx.hpp:119).
    {
      glove1::ReplyTx tx;
      FakeUsbSink sink;
      char msg100[101];
      memset(msg100, 'D', 100);
      msg100[100] = 0;
      tx.send_line(msg100, 1000);
      tx.pump(sink, 1000);  // 63 bytes written -> mid_line_ == true
      tx.pump(sink, 1000 + glove1::ReplyTx::STALL_TIMEOUT_MS);  // mid-line drop -> sep_pending_ == 3
      CHECK(!tx.pending() && tx.dropped() == 1 && tx.sep_pending() == 3 && sink.bank_busy);

      // Queue new reply at 1070 while Bank 1 stays busy (last_progress_ms_ = 1070).
      tx.send_line("AFTER", 1070);
      CHECK(tx.pending() && tx.sep_pending() == 3);
      // At t0 = 1110 (40 ms later), host drains one packet -> separator "\0\r\n" writes and refreshes last_progress_ms_ = 1110.
      const uint32_t t0 = 1110;
      sink.host_drain();
      tx.pump(sink, t0);
      CHECK(tx.sep_pending() == 0 && tx.pending() && tx.dropped() == 1 && sink.bank_busy);
      // Keep data write blocked: at t0 + 59 (1169, 99 ms after 1070!) reply MUST still be pending; dropped at t0 + 60.
      tx.pump(sink, t0 + glove1::ReplyTx::STALL_TIMEOUT_MS - 1);
      CHECK(tx.pending() && tx.dropped() == 1);
      tx.pump(sink, t0 + glove1::ReplyTx::STALL_TIMEOUT_MS);
      CHECK(!tx.pending() && tx.dropped() == 2);
      CHECK(sink.blocked_violations == 0);
    }

    // 6e. NEON-R50-6 / OPUS-R50-6 (kills R07/T22: serial_tx.hpp:139 stall flush `while` -> `if`):
    //     Queue 3 replies while sink is busy, pump ONCE at t0 + STALL_TIMEOUT_MS: ALL 3 stalled lines must be
    //     dropped in that single pump (`!tx.pending() && tx.dropped() == 3`), then a fresh reply drains alone.
    {
      glove1::ReplyTx tx;
      FakeUsbSink sink;
      sink.bank_busy = true;
      tx.send_line("L1", 1000);
      tx.send_line("L2", 1000);
      tx.send_line("L3", 1000);
      tx.pump(sink, 1000 + glove1::ReplyTx::STALL_TIMEOUT_MS);
      CHECK(!tx.pending() && tx.dropped() == 3 && tx.sep_pending() == 0);
      tx.send_line("FRESH", 1061);
      sink.host_drain();
      int guard = 0;
      while ((tx.pending() || tx.sep_pending() > 0) && guard++ < 16) {
        tx.pump(sink, 1061);
        sink.host_drain();
      }
      CHECK(!tx.pending() && tx.sep_pending() == 0 && tx.dropped() == 3);
      CHECK(!strcmp(sink.wire, "FRESH\r\n"));
      CHECK(sink.blocked_violations == 0);
    }

    // 6f. NEON-R50-6 / OPUS-R50-6 (kills R19/T12: serial_tx.hpp:116 separator-path `&& wrote <= chunk`):
    //     Latch separator mid-line, inject bogus `(size_t)-1` return on separator write once: sep_pending() must
    //     remain 3 (no underflow / OOB read on SEP), and subsequent recovery must emit exact "\0\r\n".
    {
      glove1::ReplyTx tx;
      FakeUsbSink sink;
      char msg100[101];
      memset(msg100, 'E', 100);
      msg100[100] = 0;
      tx.send_line(msg100, 1000);
      tx.pump(sink, 1000);  // 63 bytes sent -> mid_line_ == true
      tx.pump(sink, 1000 + glove1::ReplyTx::STALL_TIMEOUT_MS);
      CHECK(!tx.pending() && tx.sep_pending() == 3);
      sink.host_drain();
      sink.return_bogus_minus1 = true;
      tx.pump(sink, 1070);
      CHECK(tx.sep_pending() == 3 && !tx.pending());
      sink.return_bogus_minus1 = false;
      sink.host_drain();
      tx.pump(sink, 1071);
      CHECK(tx.sep_pending() == 0 && !tx.pending());
      CHECK(sink.wire_len == 63 + 3 && !memcmp(sink.wire + 63, "\0\r\n", 3));
      CHECK(sink.blocked_violations == 0);
    }

    // 6g. NEON-R50-6 (kills T24: serial_tx.hpp:153 `if (mid_line_ && sep_pending_ == 0)` -> `if (mid_line_)`):
    //     After a partial 1-byte SEP drain (`avail == 1`), dropping another queued line must NOT reset
    //     sep_pending_ back to 3; final wire must contain exact "\0\r\n" (never "\0\0\r\n").
    {
      glove1::ReplyTx tx;
      FakeUsbSink sink;
      char msg100[101];
      memset(msg100, 'G', 100);
      msg100[100] = 0;
      tx.send_line(msg100, 1000);
      tx.pump(sink, 1000);  // 63 bytes sent -> mid_line_ == true
      tx.pump(sink, 1000 + glove1::ReplyTx::STALL_TIMEOUT_MS);
      CHECK(!tx.pending() && tx.sep_pending() == 3 && tx.dropped() == 1);
      tx.send_line("NEXT", 1065);
      sink.max_avail = 1;
      sink.host_drain();
      tx.pump(sink, 1070);  // writes only '\0' of SEP -> sep_pending_ == 2, mid_line_ still true
      CHECK(tx.sep_pending() == 2 && tx.pending() && sink.bank_busy);
      tx.pump(sink, 1070 + glove1::ReplyTx::STALL_TIMEOUT_MS);  // drops "NEXT" while sep_pending_ == 2
      CHECK(!tx.pending() && tx.dropped() == 2 && tx.sep_pending() == 2);
      sink.max_avail = 63;
      sink.host_drain();
      tx.pump(sink, 1140);  // drains remaining "\r\n"
      CHECK(tx.sep_pending() == 0 && !tx.pending());
      CHECK(sink.wire_len == 63 + 3 && !memcmp(sink.wire + 63, "\0\r\n", 3));
      CHECK(sink.blocked_violations == 0);
    }

    // 6h. OPUS-R50-6 (kills R03: serial_tx.hpp:129 `mid_line_ = true` constant):
    //     After a complete line ("OK\r\n") finishes, dropping a subsequent unstarted stalled line must keep
    //     sep_pending() == 0 and emit exact "OK\r\nAFTER\r\n" with no spurious "\0\r\n".
    {
      glove1::ReplyTx tx;
      FakeUsbSink sink;
      tx.send_line("OK", 1000);
      tx.pump(sink, 1000);  // completes "OK\r\n" -> mid_line_ == false
      CHECK(!tx.pending() && sink.bank_busy && !strcmp(sink.wire, "OK\r\n"));
      tx.send_line("NEXT", 1005);
      tx.pump(sink, 1005 + glove1::ReplyTx::STALL_TIMEOUT_MS);
      CHECK(!tx.pending() && tx.dropped() == 1 && tx.sep_pending() == 0);
      tx.send_line("AFTER", 1070);
      sink.host_drain();
      tx.pump(sink, 1070);
      CHECK(!tx.pending() && tx.sep_pending() == 0);
      CHECK(!strcmp(sink.wire, "OK\r\nAFTER\r\n"));
      CHECK(sink.blocked_violations == 0);
    }

    // 6i. NEON-R50-6 / OPUS-R50-6 (kills R09/R17/T16/T17: data-path `avail < chunk`, `MAX_CHUNK < chunk`,
    //     and `count_ -= wrote` vs `count_ -= chunk` on partial writes).
    {
      // (i) max_avail == 10 < chunk (27 B): clamps write to 10 B (kills R17/T16).
      glove1::ReplyTx tx1;
      FakeUsbSink sink1;
      sink1.max_avail = 10;
      tx1.send_line("0123456789abcdefghijklmno", 1000);
      tx1.pump(sink1, 1000);
      CHECK(tx1.pending() && sink1.wire_len == 10 && sink1.max_chunk_seen == 10);
      int guard1 = 0;
      while (tx1.pending() && guard1++ < 16) {
        sink1.host_drain();
        tx1.pump(sink1, 1001 + (uint32_t)guard1);
      }
      CHECK(!tx1.pending() && !strcmp(sink1.wire, "0123456789abcdefghijklmno\r\n"));
      CHECK(sink1.blocked_violations == 0);

      // (ii) max_avail == 128 > MAX_CHUNK (63 B): clamps write to 63 B (kills T17).
      glove1::ReplyTx tx2;
      FakeUsbSink sink2;
      sink2.max_avail = 128;
      char msg100[101];
      memset(msg100, 'C', 100);
      msg100[100] = 0;
      tx2.send_line(msg100, 1000);
      tx2.pump(sink2, 1000);
      CHECK(tx2.pending() && sink2.wire_len == 63 && sink2.max_chunk_seen == 63 && sink2.blocked_violations == 0);
      sink2.host_drain();
      tx2.pump(sink2, 1001);
      CHECK(!tx2.pending() && sink2.wire_len == 102 && sink2.blocked_violations == 0);

      // (iii) Partial write return (wrote == 10 < chunk == 32): count_ decrements by wrote, not chunk (kills R09).
      glove1::ReplyTx tx3;
      FakeUsbSink sink3;
      sink3.max_write_return = 10;
      tx3.send_line("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123", 1000);
      tx3.pump(sink3, 1000);
      CHECK(tx3.pending() && sink3.wire_len == 10);
      int guard3 = 0;
      while (tx3.pending() && guard3++ < 16) {
        sink3.host_drain();
        tx3.pump(sink3, 1001 + (uint32_t)guard3);
      }
      CHECK(!tx3.pending() && !strcmp(sink3.wire, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123\r\n"));
      CHECK(sink3.blocked_violations == 0);
    }

    // 6j. NEON-R51-5 / CARBON-R51-4 (kills STX_04/STX_09 nullptr guard, STX_07/STX_03 exact CAPACITY=2048 B boundary,
    //     STX_34 sep-path wrote==0 guard, STX_35 data-path wrote==0 OOB+stall guard, and S42 STALL_TIMEOUT_MS==60).
    {
      CHECK(glove1::ReplyTx::STALL_TIMEOUT_MS == 60u);

      // (i) send_line(nullptr, now) emits exact "\r\n" without dereferencing null (kills STX_04 / STX_09).
      glove1::ReplyTx tx_null;
      FakeUsbSink sink_null;
      const char *volatile null_line = nullptr;
      tx_null.send_line(null_line, 1000);
      CHECK(tx_null.pending() && tx_null.dropped() == 0);
      tx_null.pump(sink_null, 1000);
      CHECK(!tx_null.pending() && tx_null.dropped() == 0 && !strcmp(sink_null.wire, "\r\n"));

      // (ii) Exact CAPACITY (2048 B = 4 x 512 B) fits with dropped() == 0; +1 reply drops oldest (kills STX_03 / STX_07).
      glove1::ReplyTx tx_cap;
      FakeUsbSink sink_cap;
      char line510[511];
      for (int k = 0; k < 4; ++k) {
        memset(line510, 'A' + k, 510);
        line510[510] = 0;
        tx_cap.send_line(line510, 2000 + (uint32_t)k);
      }
      CHECK(tx_cap.pending() && tx_cap.dropped() == 0);
      int guard_cap = 0;
      while (tx_cap.pending() && guard_cap++ < 64) {
        tx_cap.pump(sink_cap, 2010);
        sink_cap.host_drain();
      }
      CHECK(!tx_cap.pending() && tx_cap.dropped() == 0 && sink_cap.wire_len == glove1::ReplyTx::CAPACITY);
      for (int k = 0; k < 4; ++k) {
        const char *p = sink_cap.wire + (size_t)k * 512;
        CHECK(p[0] == (char)('A' + k) && p[509] == (char)('A' + k) && p[510] == '\r' && p[511] == '\n');
      }
      // Refill to exact 2048 B, then enqueue 1 more reply -> dropped() == 1 (oldest 'A' dropped, B/C/D/X kept).
      glove1::ReplyTx tx_cap2;
      FakeUsbSink sink_cap2;
      for (int k = 0; k < 4; ++k) {
        memset(line510, 'A' + k, 510);
        line510[510] = 0;
        tx_cap2.send_line(line510, 3000 + (uint32_t)k);
      }
      CHECK(tx_cap2.dropped() == 0);
      tx_cap2.send_line("X", 3004);
      CHECK(tx_cap2.dropped() == 1 && tx_cap2.sep_pending() == 0);
      int guard_cap2 = 0;
      while (tx_cap2.pending() && guard_cap2++ < 64) {
        tx_cap2.pump(sink_cap2, 3010);
        sink_cap2.host_drain();
      }
      CHECK(!tx_cap2.pending() && sink_cap2.wire_len == 3 * 512 + 3);
      CHECK(sink_cap2.wire[0] == 'B' && !memcmp(sink_cap2.wire + 3 * 512, "X\r\n", 3));

      // (iii) Separator path with avail > 0 and sink.write() == 0 must NOT refresh last_progress_ms_ (kills STX_34).
      glove1::ReplyTx tx_zsep;
      FakeUsbSink sink_zsep;
      char msg100[101];
      memset(msg100, 'Z', 100);
      msg100[100] = 0;
      tx_zsep.send_line(msg100, 1000);
      tx_zsep.pump(sink_zsep, 1000);  // 63 B written -> mid_line_ == true
      tx_zsep.pump(sink_zsep, 1060);  // stall drop -> sep_pending_ == 3, dropped() == 1
      CHECK(!tx_zsep.pending() && tx_zsep.sep_pending() == 3 && tx_zsep.dropped() == 1);
      tx_zsep.send_line("HOLD", 1070);  // last_progress_ms_ = 1070
      sink_zsep.host_drain();
      sink_zsep.return_zero = true;  // avail == 63 > 0, but write() returns 0!
      tx_zsep.pump(sink_zsep, 1100);  // +30 ms: sep path gets wrote==0 -> MUST NOT refresh last_progress_ms_
      CHECK(tx_zsep.pending() && tx_zsep.sep_pending() == 3 && tx_zsep.dropped() == 1);
      tx_zsep.pump(sink_zsep, 1129);  // +59 ms: still pending (also pins STALL_TIMEOUT_MS == 60)
      CHECK(tx_zsep.pending() && tx_zsep.dropped() == 1);
      tx_zsep.pump(sink_zsep, 1130);  // +60 ms: MUST stall-evict "HOLD"
      CHECK(!tx_zsep.pending() && tx_zsep.sep_pending() == 3 && tx_zsep.dropped() == 2);

      // (iv) Data path with avail > 0 and sink.write() == 0 at BOTH head_==0 (ASan OOB check!) and head_>0 (kills STX_35).
      glove1::ReplyTx tx_zd0;
      FakeUsbSink sink_zd0;
      sink_zd0.return_zero = true;
      tx_zd0.send_line("HEAD0", 4000);  // head_ == 0, last_progress_ms_ = 4000
      tx_zd0.pump(sink_zd0, 4030);      // +30 ms: wrote==0 -> no buf_[-1] OOB read and no progress refresh
      CHECK(tx_zd0.pending() && tx_zd0.dropped() == 0);
      tx_zd0.pump(sink_zd0, 4059);      // +59 ms: still pending
      CHECK(tx_zd0.pending() && tx_zd0.dropped() == 0);
      tx_zd0.pump(sink_zd0, 4060);      // +60 ms: MUST stall-evict
      CHECK(!tx_zd0.pending() && tx_zd0.dropped() == 1 && tx_zd0.sep_pending() == 0);

      glove1::ReplyTx tx_zd1;
      FakeUsbSink sink_zd1;
      tx_zd1.send_line("A", 5000);
      tx_zd1.pump(sink_zd1, 5000);  // advances head_ to 3, mid_line_ == false
      CHECK(!tx_zd1.pending());
      sink_zd1.host_drain();
      sink_zd1.return_zero = true;
      tx_zd1.send_line("HEAD3", 5100);  // head_ == 3 > 0, last_progress_ms_ = 5100
      tx_zd1.pump(sink_zd1, 5130);      // +30 ms: wrote==0 -> MUST NOT refresh last_progress_ms_
      CHECK(tx_zd1.pending() && tx_zd1.dropped() == 0);
      tx_zd1.pump(sink_zd1, 5160);      // +60 ms: MUST stall-evict
      CHECK(!tx_zd1.pending() && tx_zd1.dropped() == 1 && tx_zd1.sep_pending() == 0);
    }
  }
}

static void test_overrun_ticks_yield_usb_window_and_preserve_stall_timeout() {  // Council R7, NEON-R7-1
  // Mirror firmware.ino's loop() timing against a Bus whose failed writes consume realistic DXL timeout ms.
  struct TimedUsbSink {
    char wire[2048] = {};
    size_t wire_len = 0;
    bool bank_busy = false;
    bool host_reading = true;
    uint32_t drain_at_ms = 0;
    int chunks = 0;

    void service(uint32_t now_ms) {
      if (bank_busy && host_reading && (int32_t)(now_ms - drain_at_ms) >= 0) bank_busy = false;
    }
    int availableForWrite() const { return bank_busy ? 0 : 63; }
    size_t write(const uint8_t *data, size_t len) {
      if (bank_busy || len == 0 || len > 63) return 0;
      for (size_t i = 0; i < len && wire_len + 1 < sizeof wire; ++i) wire[wire_len++] = (char)data[i];
      wire[wire_len] = 0;
      bank_busy = true;
      chunks++;
      return len;
    }
  };

  struct SlowBus : FakeBus {
    uint32_t *clock_ms;
    uint32_t fail_write_ms;
    SlowBus(uint32_t *clk, uint32_t fail_ms) : clock_ms(clk), fail_write_ms(fail_ms) {}
    bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t size) override {
      const bool ok = FakeBus::write(id, addr, value, size);
      if (!ok) *clock_ms += fail_write_ms;
      return ok;
    }
    uint32_t now_ms(uint32_t) const override { return *clock_ms; }
  };

  // 1. Healthy host querying L while hub is off (5 ms and 8 ms per offline servo -> 65 ms and 104 ms ticks):
  //    advance_tick_deadline() yields a full 10 ms USB window after the overrun tick so all 5 chunks of L
  //    drain in ONE tick (well under SerialLink's 500 ms read timeout, instead of 5 ticks / 325-520 ms).
  const uint32_t per_servo_cases[] = {5, 8};
  for (uint32_t per_servo_ms : per_servo_cases) {
    uint32_t clk = 1000;
    SlowBus bus(&clk, per_servo_ms);
    bus.power = false;
    glove1::Controller c(bus, false);
    CHECK(!c.begin(clk));  // all 13 off_[] == true
    uint32_t next_tick_ms = clk + 1;  // overrun tick hits right after chunk 1 enters Bank 1

    glove1::ReplyTx tx;
    TimedUsbSink sink;
    CHECK(c.handle("L", clk, reply, sizeof reply));
    char expected[520];
    snprintf(expected, sizeof expected, "%s\r\n", reply);
    CHECK(strlen(expected) > 250);  // >= 5 USB chunks
    tx.send_line(reply, clk);

    const uint32_t t_start = clk;
    int ticks_run = 0;
    for (int step = 0; step < 500 && tx.pending(); ++step) {
      if (glove1::run_due_tick(next_tick_ms, [&]() { return clk; }, [&](uint32_t now) { c.tick(now); })) {
        ticks_run++;
      }
      sink.service(clk);
      const bool was_busy = sink.bank_busy;
      tx.pump(sink, clk);
      if (!was_busy && sink.bank_busy) sink.drain_at_ms = clk + 1;  // 1 ms USB Full Speed frame
      clk += 1;
    }
    CHECK(!tx.pending() && tx.dropped() == 0);
    CHECK(!strcmp(sink.wire, expected));
    CHECK(sink.chunks == 5);
    CHECK(ticks_run == 1);  // chunks 2..5 drain inside the single 10 ms post-tick window (not 5 ticks!)
    CHECK(clk - t_start <= per_servo_ms * NUM_JOINTS + 15);  // ~70 ms or ~109 ms (<< 500 ms SerialLink timeout)
  }

  // 2. Stalled host during overrun ticks (hub off: 65 ms/tick; and 2 unconfirmed off_ servos: 11 ms/tick):
  //    STALL_TIMEOUT_MS (60 ms) MUST fire cleanly instead of staying permanently defeated by credit_blocked().
  const int offline_counts[] = {NUM_JOINTS, 2};
  for (int offline : offline_counts) {
    uint32_t clk = 2000;
    SlowBus bus(&clk, offline == 2 ? 6 : 5);  // 2*6 = 12 ms/tick or 13*5 = 65 ms/tick (both > 10 ms)
    glove1::Controller c(bus, false);
    if (offline == NUM_JOINTS) {
      bus.power = false;
      CHECK(!c.begin(clk));
    } else {
      CHECK(c.begin(clk) && c.handle("E", clk, reply, sizeof reply));
      bus.deaf = 0;
      bus.deaf_writes = 1000;
      bus.dead = 1;
      CHECK(c.handle("X", clk, reply, sizeof reply));  // joints 0 and 1 stay off_[] = true
    }
    uint32_t next_tick_ms = clk + CONTROL_PERIOD_MS;

    glove1::ReplyTx tx;
    TimedUsbSink sink;
    sink.host_reading = false;  // host stopped reading USB Bulk IN!
    CHECK(c.handle("L", clk, reply, sizeof reply));
    tx.send_line(reply, clk);
    tx.pump(sink, clk);  // chunk 1 fills Bank 1 (BK1RDY = 1), remainder stays pending
    CHECK(sink.bank_busy && tx.pending());

    const uint32_t t_start = clk;
    for (int step = 0; step < 200 && tx.pending(); ++step) {
      glove1::run_due_tick(next_tick_ms, [&]() { return clk; }, [&](uint32_t now) { c.tick(now); });
      tx.pump(sink, clk);
      clk += 1;
    }
    const uint32_t elapsed = clk - t_start;
    CHECK(!tx.pending() && tx.dropped() == 1 && tx.sep_pending() == 3);
    CHECK(elapsed <= glove1::ReplyTx::STALL_TIMEOUT_MS + (uint32_t)offline * 6 + CONTROL_PERIOD_MS + 5);
  }

  // 3. Exact 100 Hz phase preserved on normal (< 10 ms) ticks and across 32-bit millis() wraparound.
  {
    uint32_t next_tick = 1000;
    CHECK(glove1::advance_tick_deadline(next_tick, 1003) == 1010);  // 3 ms tick: exact 100 Hz phase
    CHECK(glove1::advance_tick_deadline(next_tick, 1009) == 1010);  // 9 ms tick: still on phase
    CHECK(glove1::advance_tick_deadline(next_tick, 1010) == 1020);  // exact 10 ms overrun: yields 10 ms window
    CHECK(glove1::advance_tick_deadline(next_tick, 1069) == 1079);  // 69 ms overrun: yields 10 ms window
    // 32-bit wraparound across 0xFFFFFFFF -> 0x00000000:
    CHECK(glove1::advance_tick_deadline(0xFFFFFFF8u, 0xFFFFFFFBu) == 0x00000002u);  // normal 3 ms tick across wrap
    CHECK(glove1::advance_tick_deadline(0xFFFFFFF8u, 0x0000003Du) == 0x00000047u);  // 69 ms overrun across wrap
    // Slow E (120 ms) before a normal 3 ms tick: no catch-up burst, yields 10 ms window.
    CHECK(glove1::advance_tick_deadline(1000, 1123) == 1133);
    // OPUS-R30-1: run_due_tick() signed wrap-safe due check across 32-bit millis() wraparound.
    {
      uint32_t next = 0xFFFFFFFCu, clk = 0x00000BB8u;  // loop() blocked across the wrap (slow E)
      int n = 0;
      CHECK(glove1::run_due_tick(next, [&] { return clk; }, [&](uint32_t) { ++n; }) && n == 1);
      CHECK(next == 0x00000BB8u + CONTROL_PERIOD_MS);
    }
    {
      uint32_t next = 0x00000004u, clk = 0xFFFFFFFEu;  // not yet due across the wrap
      int n = 0;
      CHECK(!glove1::run_due_tick(next, [&] { return clk; }, [&](uint32_t) { ++n; }) && n == 0);
      CHECK(next == 0x00000004u);
    }
    {
      uint32_t next = 0xFFFFFFF8u, clk = 0xFFFFFFF8u;  // on-time 3 ms tick crossing the wrap keeps 100 Hz phase
      int n = 0;
      CHECK(glove1::run_due_tick(
                next, [&] { return clk; },
                [&](uint32_t now) {
                  CHECK(now == 0xFFFFFFF8u);
                  ++n;
                  clk += 3;
                }) &&
            n == 1);
      CHECK(next == 0x00000002u);
    }
  }
}

static void test_state_line_surfaces_fresh_flag_on_bus_outage_and_recovery() {  // Council R7, OPUS-R7-2
  Rig r;
  CHECK(r.c.begin(r.now));
  // 1. Disabled, healthy bus: S <ms> 0 1 ...
  CHECK(r.cmd("H") && !strncmp(reply, "S 1000 0 1 ", 11));

  // 2. Disabled, 500 ms servo-bus outage: every tick during outage reports fresh=0 on S line!
  r.bus.power = false;
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("H") && !strncmp(reply, "S 1010 0 0 ", 11));
  r.run(490);
  CHECK(r.cmd("H") && !strncmp(reply, "S 1500 0 0 ", 11));

  // 3. Bus recovers: next tick refreshes fresh=1 on S line.
  r.bus.power = true;
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("H") && !strncmp(reply, "S 1510 0 1 ", 11));

  // 4. Enabled, 1 missed read: S reports enabled=1 fresh=0; recovery tick restores enabled=1 fresh=1.
  CHECK(r.cmd("E") && !strncmp(reply, "S 1510 1 1 ", 11));
  r.bus.fail_reads = 1;
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("H") && !strncmp(reply, "S 1520 1 0 ", 11));
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("H") && !strncmp(reply, "S 1530 1 1 ", 11));

  // 5. Unconfirmed release clears fresh=0 immediately on S line.
  r.bus.deaf = 0;
  r.bus.deaf_writes = 2;
  CHECK(r.cmd("X"));
  CHECK(r.cmd("H") && !strncmp(reply, "S 1530 0 0 ", 11));
}

static void test_late_command_past_link_timeout_cannot_suppress_release() {  // Council R6, NEON-R6-2
  char line[256];

  // 1. Late T at age=101 ms (before tick(110)) and age=151 ms: must release immediately and refuse T.
  const uint32_t late_cases[] = {LINK_TIMEOUT_MS + 1, 151};
  for (uint32_t late_ms : late_cases) {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    r.all("T", 155.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.c.enabled() && r.torque_on() == NUM_JOINTS && r.bus.servo[0].goal == WORN_CURRENT_CAP_MA);
    // Advance clock to late_ms past last accepted command WITHOUT calling tick() first!
    r.now += late_ms - CONTROL_PERIOD_MS;
    CHECK(!r.cmd(line) && !strcmp(reply, "ERR disabled: link"));
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
    for (auto &s : r.bus.servo) CHECK(s.goal == 0);
  }

  // 2. Late P at age=101 ms: releases immediately and refuses P.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    r.all("P", 10.0, line);
    CHECK(r.cmd(line));
    r.now += LINK_TIMEOUT_MS + 1;
    CHECK(!r.cmd(line) && !strcmp(reply, "ERR disabled: link"));
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
  }

  // 3. Late H at age=109 ms: releases immediately and reports enabled=0 in state line.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    r.now += 109;
    CHECK(r.cmd("H") && !strncmp(reply, "S 1109 0 ", 9));
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
  }

  // 4. Late Q at age=109 ms: releases immediately and reports en=0 reason=link age_ms=109.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    r.now += 109;
    CHECK(r.cmd("Q") && strstr(reply, "en=0 reason=link") && strstr(reply, "age_ms=109"));
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
  }

  // 5. Late X stays released (reason=stop); late E cleanly re-enables with zeroed goals.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    r.all("T", 100.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    r.now += 150;
    CHECK(r.cmd("X") && !strcmp(reply, "OK") && !r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "stop"));
    CHECK(r.cmd("E") && r.c.enabled() && r.torque_on() == NUM_JOINTS);
    r.all("T", 100.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    r.now += 150;
    CHECK(r.cmd("E") && r.c.enabled() && r.torque_on() == NUM_JOINTS && !strcmp(r.c.reason(), "none"));
    for (auto &s : r.bus.servo) CHECK(s.goal == 0);
  }

  // 6. Control boundary: T at exact age == LINK_TIMEOUT_MS (100 ms) is still accepted.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    r.all("T", 50.0, line);
    r.now += LINK_TIMEOUT_MS;
    CHECK(r.cmd(line) && r.c.enabled() && r.torque_on() == NUM_JOINTS);
  }

  // 7. 32-bit unsigned millis() wraparound across 0xFFFFFFFF -> 0x00000000 with late command before tick().
  {
    Rig r;
    r.now = 0xFFFFFFC0u;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    r.all("T", 100.0, line);
    CHECK(r.cmd(line));
    r.now = 0x00000025u;  // elapsed = 101 ms > LINK_TIMEOUT_MS
    CHECK(!r.cmd(line) && !strcmp(reply, "ERR disabled: link"));
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
  }

  // 8. Overlong and NUL-bearing lines via feed() past LINK_TIMEOUT_MS also release immediately.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E"));
    r.now += LINK_TIMEOUT_MS + 5;
    for (int i = 0; i < 512; ++i) r.c.feed('x', r.now, reply, sizeof reply);
    CHECK(r.c.feed('\n', r.now, reply, sizeof reply) && !strcmp(reply, "ERR line too long"));
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));

    CHECK(r.cmd("E") && r.c.enabled());
    r.now += LINK_TIMEOUT_MS + 5;
    r.c.feed('H', r.now, reply, sizeof reply);
    r.c.feed('\0', r.now, reply, sizeof reply);
    CHECK(r.c.feed('\n', r.now, reply, sizeof reply) && !strcmp(reply, "ERR bad byte in line"));
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
  }
}

static void test_reply_tx_poisons_mid_line_drops_for_all_replies() {  // Council R8, CARBON-R8-1
  struct RawSink {
    uint8_t wire[4096] = {};
    size_t wire_len = 0;
    bool bank_busy = false;
    int max_avail = 63;

    int availableForWrite() const { return bank_busy ? 0 : max_avail; }
    size_t write(const uint8_t *data, size_t len) {
      if (bank_busy || len == 0 || len > 63) return 0;
      for (size_t i = 0; i < len && wire_len < sizeof wire; ++i) wire[wire_len++] = data[i];
      bank_busy = true;
      return len;
    }
    void drain() { bank_busy = false; }
    void clear() { wire_len = 0; }
  };

  auto advance_head_to = [](glove1::ReplyTx &tx, RawSink &sink, size_t target_head, uint32_t now_ms) {
    char pad[64];
    size_t sent = 0;
    while (sent < target_head) {
      const size_t rem = target_head - sent;
      size_t line_bytes = rem >= 63 ? 63 : rem;
      if (line_bytes < 2) {
        // Wrap around once more to hit an exact 1-byte offset cleanly.
        line_bytes = 63;
        target_head += glove1::ReplyTx::CAPACITY;
      }
      const size_t payload = line_bytes - 2;
      memset(pad, 'p', payload);
      pad[payload] = 0;
      tx.send_line(pad, now_ms);
      while (tx.pending()) {
        tx.pump(sink, now_ms);
        sink.drain();
      }
      sent += line_bytes;
    }
    sink.clear();
  };

  auto verify_mid_line_poison = [&](const char *payload, size_t start_head, size_t expected_prefix_len) {
    glove1::ReplyTx tx;
    RawSink sink;
    advance_head_to(tx, sink, start_head, 1000);
    tx.send_line(payload, 1000);
    tx.pump(sink, 1000);  // first chunk enters Bank 1 -> mid_line_ == true
    CHECK(sink.wire_len == expected_prefix_len && sink.bank_busy && tx.pending());

    // Stall past STALL_TIMEOUT_MS -> tail dropped, sep_pending_ latches to 3 ('\0', '\r', '\n').
    tx.pump(sink, 1000 + glove1::ReplyTx::STALL_TIMEOUT_MS);
    CHECK(!tx.pending() && tx.dropped() == 1 && tx.sep_pending() == 3);

    // Host drains Bank 1 and sends follow-up "OK": wire must receive "\0\r\n" before "OK\r\n".
    tx.send_line("OK", 1070);
    sink.drain();
    tx.pump(sink, 1070);
    CHECK(tx.sep_pending() == 0 && tx.pending() && sink.bank_busy);
    sink.drain();
    tx.pump(sink, 1071);
    CHECK(!tx.pending() && tx.sep_pending() == 0);
    CHECK(sink.wire_len == expected_prefix_len + 3 + 4);
    CHECK(!memcmp(sink.wire, payload, expected_prefix_len));
    CHECK(!memcmp(sink.wire + expected_prefix_len, "\0\r\nOK\r\n", 7));
  };

  // Real controller S, Z, Q, L, and OK replies truncated at exact forgery boundaries (CARBON-R8-1).
  Rig r;
  CHECK(r.c.begin(r.now) && r.cmd("E"));
  // Set G13 measured current to -155 mA and non-zero angles so S line is >= 127 bytes and splits at -15|-5.
  for (int j = 0; j < NUM_JOINTS; ++j) r.bus.servo[j].position = glove1::HOME_COUNTS - JOINTS[j].sign * 200;
  char t_cmd[256] = "T";
  for (int j = 0; j < NUM_JOINTS; ++j) strcat(t_cmd, j == NUM_JOINTS - 1 ? " -155.0" : " 0.0");
  CHECK(r.cmd(t_cmd));
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("H") && strlen(reply) > 100);
  verify_mid_line_poison(reply, 0, 63);  // S line mid-line drop

  CHECK(r.cmd("X"));
  verify_mid_line_poison(reply, glove1::ReplyTx::CAPACITY - 2, 2);  // OK split right before "\r\n"

  // Z reply ("OK" + 13 * " 2348" = 67 bytes, 69 with "\r\n"): a 63-byte chunk truncates G13 mid-count.
  char z_cmd[256] = "Z";
  for (int j = 0; j < NUM_JOINTS; ++j) strcat(z_cmd, " 2348");
  CHECK(r.cmd(z_cmd) && strlen(reply) == 67);  // "OK" + 13 * " 2348" = 67 bytes (+ "\r\n" = 69)
  verify_mid_line_poison(reply, glove1::ReplyTx::CAPACITY - 66, 63);  // Z truncated mid-G13 count

  CHECK(r.cmd("Q") && strlen(reply) > 63);
  verify_mid_line_poison(reply, 0, 63);  // Q truncated before read_us

  CHECK(r.cmd("L") && strlen(reply) > 200);
  verify_mid_line_poison(reply, glove1::ReplyTx::CAPACITY - 48, 48);  // L truncated after 2 joints

  // Incremental 1-byte-at-a-time drain of the 3-byte poison separator ("\0", "\r", "\n") before next reply.
  {
    glove1::ReplyTx tx;
    RawSink sink;
    tx.send_line("OK 2348 2348 2348 2348 2348 2348 2348 2348 2348 2348 2348 2348 2348", 1000);
    tx.pump(sink, 1000);
    tx.pump(sink, 1000 + glove1::ReplyTx::STALL_TIMEOUT_MS);
    CHECK(tx.sep_pending() == 3);
    tx.send_line("OK", 1070);
    sink.max_avail = 1;
    sink.clear();
    for (int i = 0; i < 3; ++i) {
      sink.drain();
      tx.pump(sink, 1070 + (uint32_t)i);
      CHECK(tx.sep_pending() == (uint8_t)(2 - i));
    }
    CHECK(sink.wire_len == 3 && !memcmp(sink.wire, "\0\r\n", 3));
    sink.max_avail = 63;
    sink.drain();
    tx.pump(sink, 1075);
    CHECK(!tx.pending() && sink.wire_len == 7 && !memcmp(sink.wire, "\0\r\nOK\r\n", 7));
  }
}

static void test_controller_null_and_zero_capacity_reply_guards() {  // Council R8, CARBON-R8-2
  Rig r;
  CHECK(r.c.begin(r.now));

  // 1. handle() with (nullptr, 0) and (nullptr, 64): no UBSan pointer-wraparound, side effects still run.
  CHECK(r.c.handle("E", r.now, nullptr, 0));
  CHECK(r.c.enabled() && r.torque_on() == NUM_JOINTS);
  CHECK(r.c.handle("H", r.now, nullptr, 0));  // exercises state_line()
  CHECK(r.c.handle("Q", r.now, nullptr, 64));
  CHECK(r.c.handle("X", r.now, nullptr, 0));
  CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "stop"));

  // 2. Heap 1-byte buffer passed as (buf + 1, 0): zero remaining capacity -> ASan catches any OOB write!
  char *buf = new char[1];
  buf[0] = 'Z';
  CHECK(r.c.handle("V", r.now, buf + 1, 0));
  CHECK(r.c.handle("E", r.now, buf + 1, 0) && r.c.enabled());
  CHECK(r.c.handle("H", r.now, buf + 1, 0));
  CHECK(r.c.handle("X", r.now, buf + 1, 0) && !r.c.enabled());
  CHECK(buf[0] == 'Z');

  // 3. handle() with nullptr line and 1-byte valid buffer writes only NUL terminator safely.
  CHECK(!r.c.handle(nullptr, r.now, buf, 1));
  CHECK(buf[0] == '\0');
  buf[0] = 'Z';

  // 4. feed() normal, overlong, and NUL-byte error paths with (nullptr, 0) and (buf + 1, 0) + link timeout check!
  CHECK(r.c.handle("E", r.now, nullptr, 0) && r.c.enabled());
  r.now += LINK_TIMEOUT_MS + 5;
  for (int i = 0; i < 512; ++i) CHECK(!r.c.feed('a', r.now, buf + 1, 0));
  CHECK(r.c.feed('\n', r.now, buf + 1, 0));
  CHECK(!r.c.enabled() && !strcmp(r.c.reason(), "link") && buf[0] == 'Z');

  CHECK(r.c.handle("E", r.now, nullptr, 0) && r.c.enabled());
  r.now += LINK_TIMEOUT_MS + 5;
  CHECK(!r.c.feed('H', r.now, nullptr, 0));
  CHECK(!r.c.feed('\0', r.now, nullptr, 0));
  CHECK(r.c.feed('\n', r.now, nullptr, 0));
  CHECK(!r.c.enabled() && !strcmp(r.c.reason(), "link"));

  CHECK(!r.c.feed('E', r.now, buf + 1, 0));
  CHECK(r.c.feed('\n', r.now, buf + 1, 0) && r.c.enabled());
  CHECK(!r.c.feed('X', r.now, nullptr, 0));
  CHECK(r.c.feed('\n', r.now, nullptr, 0) && !r.c.enabled());
  CHECK(buf[0] == 'Z');

  delete[] buf;
}

static void test_bus_errors_saturates_and_reports_in_q() {  // OPUS-R10-2, OPUS-R10-3
  Rig r;
  CHECK(r.c.begin(r.now));
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("Q") && strstr(reply, "bus=ok") && strstr(reply, "bus_err=0"));
  r.bus.power = false;
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=1"));
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=2"));
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=3"));
  // Saturated at BUS_ERROR_LIMIT (3) even across 100 further disabled failed ticks (zero signed overflow UB).
  r.run(100 * CONTROL_PERIOD_MS);
  CHECK(r.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=3"));
  r.bus.power = true;
  r.run(CONTROL_PERIOD_MS);
  CHECK(r.cmd("Q") && strstr(reply, "bus=ok") && strstr(reply, "bus_err=0"));

  // CARBON-R11-2: Pending off_[j] torque-off retries on a dead bus must still saturate-increment bus_errors_
  // both after boot with hub off and after 1-miss -> X -> sustained dead bus.
  {
    Rig boot_off;
    boot_off.bus.power = false;
    CHECK(!boot_off.c.begin(boot_off.now));  // begin() runs 1 tick with pending off_ -> bus_err=1
    CHECK(boot_off.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=1"));
    boot_off.run(CONTROL_PERIOD_MS);
    CHECK(boot_off.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=2"));
    boot_off.run(CONTROL_PERIOD_MS);
    CHECK(boot_off.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=3"));
    boot_off.run(100 * CONTROL_PERIOD_MS);
    CHECK(boot_off.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=3"));
    boot_off.bus.power = true;
    boot_off.run(CONTROL_PERIOD_MS);
    CHECK(boot_off.cmd("Q") && strstr(reply, "bus=ok") && strstr(reply, "bus_err=0"));
  }
  {
    Rig rel_off;
    CHECK(rel_off.c.begin(rel_off.now));
    CHECK(rel_off.cmd("E") && rel_off.c.enabled());
    rel_off.bus.power = false;
    rel_off.run(CONTROL_PERIOD_MS);  // 1 failed read tick -> bus_err=1
    CHECK(rel_off.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=1"));
    CHECK(rel_off.cmd("X") && !rel_off.c.enabled());  // sets pending off_[j] on dead bus
    rel_off.run(CONTROL_PERIOD_MS);
    CHECK(rel_off.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=2"));
    rel_off.run(CONTROL_PERIOD_MS);
    CHECK(rel_off.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=3"));
    rel_off.run(100 * CONTROL_PERIOD_MS);
    CHECK(rel_off.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "bus_err=3"));
    rel_off.bus.power = true;
    rel_off.run(CONTROL_PERIOD_MS);
    CHECK(rel_off.cmd("Q") && strstr(reply, "bus=ok") && strstr(reply, "bus_err=0"));
  }
}

static void test_out_of_order_read_dt_clamped_to_zero() {  // Council R14, CARBON-R14-2
  // 1. Out-of-order tick (now_ms = 10 < last_read_ms_ = 11): raw_read_ms must clamp to 0 instead of
  //    wrapping to 4294967.295 s. At target=10.0 deg and angle moving 12.65625 -> 11.25 deg:
  //    KP*(10.0 - 11.25) = -37.5 mA exact; with rate=0 -> -38 mA; with wrapped rate=-3.27e-7 -> -37 mA.
  {
    Rig r;
    r.now = 0;
    CHECK(r.c.begin(0));
    r.bus.servo[0].position = glove1::HOME_COUNTS + 144;  // +12.65625 deg exact
    CHECK(r.c.handle("E", 11, reply, sizeof reply) && r.c.enabled());
    CHECK(r.c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", 11, reply, sizeof reply));
    r.bus.servo[0].position = glove1::HOME_COUNTS + 128;  // +11.25 deg exact (delta = -1.40625 deg)
    r.c.tick(10);  // now_ms (10) < last_read_ms_ (11): raw_read_ms clamped to 0, rate[0] = 0.0
    CHECK(r.c.enabled() && r.bus.servo[0].goal == -38);
    // Subsequent forward tick at 20 ms uses last_read_ms_ = 10 -> dt = 0.01 s -> full KD damping.
    r.bus.servo[0].position = glove1::HOME_COUNTS + 144;  // delta = +1.40625 deg -> rate = +140.625 deg/s
    r.c.tick(20);
    // KP*(10 - 12.65625) - KD*(+140.625) = -79.6875 - 84.375 = -164.0625 -> clamped to -WORN_CURRENT_CAP_MA (-155).
    CHECK(r.c.enabled() && r.bus.servo[0].goal == -WORN_CURRENT_CAP_MA);
  }

  // 2. Out-of-order across uint32_t 0 boundary (last_read_ms_ = 2, now_ms = 0xFFFFFFFE -> delta = -4 ms).
  {
    Rig r;
    r.now = 0xFFFFFFF2u;
    CHECK(r.c.begin(r.now));
    r.bus.servo[0].position = glove1::HOME_COUNTS + 144;
    CHECK(r.c.handle("E", r.now, reply, sizeof reply) && r.c.enabled());
    CHECK(r.c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", r.now, reply, sizeof reply));
    r.c.tick(0xFFFFFFFCu);  // +10 ms: target_[0] slews to 10.0 deg
    r.c.tick(2u);           // +6 ms across wrap: last_read_ms_ = 2, target_[0] = 10.0 deg
    r.bus.servo[0].position = glove1::HOME_COUNTS + 128;
    r.c.tick(0xFFFFFFFEu);  // -4 ms behind last_read_ms_ = 2 -> raw_read_ms clamped to 0 -> goal = -38
    CHECK(r.c.enabled() && r.bus.servo[0].goal == -38);
  }

  // 3. Exact INT32_MIN delta (0x80000000u: negative in signed 32-bit -> clamped to 0 -> goal = -38).
  {
    Rig r;
    r.now = 0x80000000u;
    CHECK(r.c.begin(r.now));
    r.bus.servo[0].position = glove1::HOME_COUNTS + 144;
    CHECK(r.c.handle("E", r.now, reply, sizeof reply) && r.c.enabled());
    CHECK(r.c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", r.now, reply, sizeof reply));
    r.c.tick(0x8000000Au);  // target_[0] slews to 10.0 deg, last_read_ms_ = 0x8000000Au
    r.bus.servo[0].position = glove1::HOME_COUNTS + 128;
    r.c.tick(0x0000000Au);  // delta = 0x80000000u -> (int32_t)INT32_MIN < 0 -> clamped to 0 -> goal = -38
    CHECK(r.c.enabled() && r.bus.servo[0].goal == -38);
  }

  // 4. Forward wraparound across UINT32_MAX (last_read_ms_ = 0xFFFFFFFCu, now_ms = 6u -> +10 ms, NOT clamped!).
  {
    Rig r;
    r.now = 0xFFFFFFF2u;
    CHECK(r.c.begin(r.now));
    r.bus.servo[0].position = glove1::HOME_COUNTS + 144;
    CHECK(r.c.handle("E", r.now, reply, sizeof reply) && r.c.enabled());
    CHECK(r.c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", r.now, reply, sizeof reply));
    r.c.tick(0xFFFFFFFCu);  // +10 ms: target_[0] slews to 10.0 deg, last_read_ms_ = 0xFFFFFFFCu
    r.bus.servo[0].position = glove1::HOME_COUNTS + 128;  // delta = -1.40625 deg
    r.c.tick(6u);  // +10 ms forward wraparound -> rate = -140.625 deg/s -> -37.5 - 0.6*(-140.625) = +46.875 -> +47 mA
    CHECK(r.c.enabled() && r.bus.servo[0].goal == 47);
  }
}

static void test_r17_deep_audit_drain_budget_pump_negative_read_and_limit_guards() {
  // 1. dxl2::BUS_DRAIN_MAX_US is 5000 us (covers 12 stuffed status packets) while still early-exiting at BUS_IDLE_US.
  CHECK(dxl2::BUS_DRAIN_MAX_US == 5000u);
  {
    FakeClock clk;
    clk.step_us = 10;
    FakeUart uart;
    uart.clk = &clk;
    dxl2::Transport<FakeUart, FakeClock> proto(uart, clk);
    // Trigger need_idle_wait_ via H0 timeout.
    uint32_t v = 0;
    CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, v, 1));
    CHECK(proto.idle_wait_pending());
    // Quiet bus early-exits right after BUS_IDLE_US (<< BUS_DRAIN_MAX_US).
    const uint32_t t_quiet0 = clk.us;
    proto.prepare_bus();
    const uint32_t quiet_dt = clk.us - t_quiet0;
    CHECK(quiet_dt >= dxl2::BUS_IDLE_US && quiet_dt < 1000u);

    // Continuous trailing bytes for 3500 us (> old 3000 us cap) are fully drained before returning when bus goes quiet.
    CHECK(!proto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, v, 1));
    CHECK(proto.idle_wait_pending());
    struct BurstUart {
      FakeClock *clk = nullptr;
      uint32_t burst_end_us = 0;
      uint32_t next_byte_us = 0;
      int drained = 0;
      int available() {
        if (clk->us <= burst_end_us && clk->us >= next_byte_us) return 1;
        return 0;
      }
      int read() {
        if (available() <= 0) return -1;
        next_byte_us = clk->us + 100;  // 1 byte every 100 us (< BUS_IDLE_US = 300 us)
        drained++;
        return 0x55;
      }
      size_t write(const uint8_t *, size_t n) { return n; }
      void flush() {}
    };
    BurstUart bu;
    bu.clk = &clk;
    dxl2::Transport<BurstUart, FakeClock> bproto(bu, clk);
    CHECK(!bproto.read_reg(3, glove1::ADDR_PRESENT_POSITION, 4, v, 1));
    const uint32_t t_b0 = clk.us;
    bu.burst_end_us = t_b0 + 3600u;
    bu.next_byte_us = t_b0;
    bproto.prepare_bus();
    const uint32_t burst_dt = clk.us - t_b0;
    CHECK(bu.drained >= 35 && burst_dt >= 3500u + dxl2::BUS_IDLE_US && burst_dt < dxl2::BUS_DRAIN_MAX_US);

    // Exact 1 us boundary checks for BUS_IDLE_US (300 us) and BUS_DRAIN_MAX_US (5000 us) (CARBON-R51-4 / OPUS-R51, kills DXL_01/DXL_02/D09).
    {
      // Exact BUS_IDLE_US = 300 us quiet break (`>= BUS_IDLE_US` vs `> BUS_IDLE_US`):
      struct QuietStepClock {
        uint32_t us = 0;
        uint32_t micros() const { return us; }
      };
      struct QuietStepUart {
        QuietStepClock *clk = nullptr;
        int available() {
          if (clk) clk->us += 1;
          return 0;
        }
        int read() { return -1; }
        size_t write(const uint8_t *, size_t n) { return n; }
        void flush() {}
      };
      QuietStepClock qclk;
      QuietStepUart quart;
      dxl2::Transport<QuietStepUart, QuietStepClock> qproto(quart, qclk);
      // Trigger need_idle_wait_ via H0 timeout with a 1 us clock jump.
      qclk.us = 10;
      uint8_t dummy_out[4] = {};
      CHECK(!qproto.rx_status(3, dummy_out, 4, 0));
      CHECK(qproto.idle_wait_pending());
      qclk.us = 1000;
      quart.clk = &qclk;
      qproto.prepare_bus();
      // 300 loop iterations advance us from 1000 -> 1300 (break at exact elapsed == 300); trailing available() adds +1 -> 1301.
      CHECK(!qproto.idle_wait_pending());
      CHECK(qclk.us - 1000u == dxl2::BUS_IDLE_US + 1u);

      // Exact BUS_DRAIN_MAX_US = 5000 us flood cap (`< BUS_DRAIN_MAX_US` vs `<= BUS_DRAIN_MAX_US`):
      struct FloodStepRig {
        uint32_t us = 0;
        int avail_state = 1;
        uint32_t reads = 0;
        uint32_t micros() {
          if (avail_state == 0) {
            us += 1;
            avail_state = 1;
          }
          return us;
        }
        int available() const { return avail_state; }
        int read() {
          if (avail_state <= 0) return -1;
          avail_state = 0;
          reads++;
          return 0x55;
        }
        size_t write(const uint8_t *, size_t n) { return n; }
        void flush() {}
      };
      FloodStepRig frig;
      dxl2::Transport<FloodStepRig, FloodStepRig> fproto(frig, frig);
      frig.avail_state = 0;
      CHECK(!fproto.rx_status(3, dummy_out, 4, 0));
      CHECK(fproto.idle_wait_pending());
      frig.us = 2000;
      frig.avail_state = 1;
      frig.reads = 0;
      fproto.prepare_bus();
      CHECK(!fproto.idle_wait_pending());
      // 5000 iterations (elapsed 0..4999) read 5000 bytes advancing us to 7000; exit at exact 5000; trailing drain reads 1 -> 5001.
      CHECK(frig.us - 2000u == dxl2::BUS_DRAIN_MAX_US);
      CHECK(frig.reads == dxl2::BUS_DRAIN_MAX_US + 1u);
    }
  }

  // 2. Controller::pump() breaks cleanly on in.read() < 0 without feeding bogus 0xFF into line_.
  {
    struct NegativeReadSource {
      int neg_left = 3;
      const char *after = "V\n";
      size_t pos = 0;
      int available() const { return (neg_left > 0 || after[pos] != '\0') ? 1 : 0; }
      int read() {
        if (neg_left > 0) {
          neg_left--;
          return -1;
        }
        return after[pos] ? (unsigned char)after[pos++] : -1;
      }
    };
    Rig r;
    CHECK(r.c.begin(r.now));
    NegativeReadSource src;
    char out[256] = {};
    // First 3 pump passes hit read() == -1 and must stop without injecting 0xFF into line_.
    CHECK(!r.c.pump(src, r.now, out, sizeof out));
    CHECK(!r.c.pump(src, r.now, out, sizeof out));
    CHECK(!r.c.pump(src, r.now, out, sizeof out));
    // Fourth pass reads "V\n" cleanly with no leading 0xFF corruption!
    CHECK(r.c.pump(src, r.now, out, sizeof out));
    CHECK(!strncmp(out, "OK " GLOVE1_NAME " ", 10));
  }

  // 3. Controller::limit() returns 0.0 on OOB joint index (j < 0 or j >= NUM_JOINTS) and NaN deg/want.
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    CHECK(r.c.limit(-1, 50.0, 0.0) == 0.0);
    CHECK(r.c.limit(-100, -50.0, 0.0) == 0.0);
    CHECK(r.c.limit(NUM_JOINTS, 50.0, 0.0) == 0.0);
    CHECK(r.c.limit(999, 50.0, 0.0) == 0.0);
    const double nan_val = 0.0 / 0.0;
    CHECK(r.c.limit(0, 50.0, nan_val) == 0.0);
    CHECK(r.c.limit(0, -50.0, nan_val) == 0.0);
    CHECK(r.c.limit(0, nan_val, 0.0) == 0.0);
    CHECK(r.c.limit(0, 50.0, 0.0) == 50.0);
  }
}

static void test_r17_deep_fold_single_clock_z_integers_bounds_fresh_and_homed() {
  // 1. DEEP-G1-M02: Controller::handle() samples bus_.now_ms() ONCE at entry for Q/H/T/P so a 1 ms millis()
  //    tick mid-handle() cannot emit inconsistent `en=1 age_ms=101` or stamp last_cmd_ms_ = t0 + 101.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
    const uint32_t t0 = r.now;
    r.bus.live_clock_ms = &r.now;
    r.bus.now_ms_step = 1;

    // Q at exact t0 + LINK_TIMEOUT_MS (100): must call now_ms() once and emit en=1 with age_ms=100, never 101.
    r.now = t0 + LINK_TIMEOUT_MS;
    r.bus.now_ms_calls = 0;
    CHECK(r.c.handle("Q", r.now, reply, sizeof reply));
    CHECK(r.bus.now_ms_calls == 1);
    CHECK(r.c.enabled() && strstr(reply, "en=1") && strstr(reply, "age_ms=100") && !strstr(reply, "age_ms=101"));

    // H at t1 + LINK_TIMEOUT_MS: single clock sample -> S timestamp is t1+100 (not +101), and last_cmd_ms_ = t1+100.
    const uint32_t t1 = t0 + LINK_TIMEOUT_MS;
    r.now = t1 + LINK_TIMEOUT_MS;
    r.bus.now_ms_calls = 0;
    CHECK(r.c.handle("H", r.now, reply, sizeof reply));
    CHECK(r.bus.now_ms_calls == 1);
    char want_s[32];
    snprintf(want_s, sizeof want_s, "S %lu 1 1 ", (unsigned long)(t1 + LINK_TIMEOUT_MS));
    CHECK(!strncmp(reply, want_s, strlen(want_s)));
    // 101 ms past t1+100 (which is only 100 ms past t1+101!): must release because last_cmd_ms_ was t1+100!
    r.bus.now_ms_step = 0;
    r.now = t1 + 2 * LINK_TIMEOUT_MS + 1;
    CHECK(r.c.handle("Q", r.now, reply, sizeof reply));
    CHECK(!r.c.enabled() && !strcmp(r.c.reason(), "link") && strstr(reply, "en=0 reason=link"));

    // Repeat for T and P at exact t_prev + LINK_TIMEOUT_MS with live 1 ms tick mid-handle().
    const char *const tp_cmds[] = {"T", "P"};
    for (const char *prefix : tp_cmds) {
      CHECK(r.c.handle("E", r.now, reply, sizeof reply) && r.c.enabled());
      const uint32_t base = r.now;
      char cmd_line[256];
      r.all(prefix, 0.0, cmd_line);
      r.now = base + LINK_TIMEOUT_MS;
      r.bus.now_ms_step = 1;
      r.bus.now_ms_calls = 0;
      CHECK(r.c.handle(cmd_line, r.now, reply, sizeof reply));
      CHECK(r.bus.now_ms_calls == 1);
      snprintf(want_s, sizeof want_s, "S %lu 1 1 ", (unsigned long)(base + LINK_TIMEOUT_MS));
      CHECK(!strncmp(reply, want_s, strlen(want_s)));
      r.bus.now_ms_step = 0;
      r.now = base + 2 * LINK_TIMEOUT_MS + 1;
      CHECK(r.c.handle("Q", r.now, reply, sizeof reply));
      CHECK(!r.c.enabled() && !strcmp(r.c.reason(), "link"));
    }
    r.bus.live_clock_ms = nullptr;
  }

  // 2. DEEP-G1-M05 & DF-M1: Z <13 counts> rejects non-integer floats, enforces exact lower & upper trim
  //    bounds (1478 vs 1479, 2617 vs 2618), preserves angle_ when fresh_ == false, and tracks homed=0/1 in Q.
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    CHECK(r.cmd("Q") && strstr(reply, "homed=0"));
    CHECK(r.cmd("Z ?") && strstr(reply, "OK 2048 2048 2048"));
    CHECK(r.cmd("Q") && strstr(reply, "homed=0"));  // Z ? must NOT set homed=1

    const int lo = glove1::HOME_COUNTS - ZERO_TRIM_LIMIT_COUNTS;  // 1479
    const int hi = glove1::HOME_COUNTS + ZERO_TRIM_LIMIT_COUNTS;  // 2617
    CHECK(lo == 1479 && hi == 2617);

    auto make_z = [](const char *first, char *buf, size_t cap) {
      size_t n = (size_t)snprintf(buf, cap, "Z %s", first);
      for (int j = 1; j < NUM_JOINTS && n < cap; j++) n += (size_t)snprintf(buf + n, cap - n, " 2048");
    };
    char zbuf[256];
    // Non-integer float tokens and out-of-range lower/upper bounds must all fail and leave homed=0.
    const char *const bad_z[] = {"2617.99", "2048.5", "2048.0", "1478.99", "2048.", ".5", "1478", "2618", "-1479", "99999999999999999999"};
    for (const char *bad : bad_z) {
      make_z(bad, zbuf, sizeof zbuf);
      CHECK(!r.cmd(zbuf) && strstr(reply, "ERR home"));
      CHECK(r.cmd("Q") && strstr(reply, "homed=0"));
    }
    // Lower trim boundary on bare Z capture: 1478 fails, 1479 succeeds and sets homed=1.
    r.bus.servo[0].position = lo - 1;
    CHECK(!r.cmd("Z") && strstr(reply, "ERR home"));
    CHECK(r.cmd("Q") && strstr(reply, "homed=0"));
    r.bus.servo[0].position = lo;
    CHECK(r.cmd("Z") && strstr(reply, "OK 1479 2048 "));
    CHECK(r.cmd("Q") && strstr(reply, "homed=1"));

    // Exact wire lower (1479) and upper (2617) bounds accepted.
    make_z("1479", zbuf, sizeof zbuf);
    CHECK(r.cmd(zbuf) && !strcmp(reply, "OK 1479 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048"));
    make_z("2617", zbuf, sizeof zbuf);
    CHECK(r.cmd(zbuf) && !strcmp(reply, "OK 2617 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048"));

    // Re-begin simulates reboot: homed resets to 0 AND zero_[] resets to HOME_COUNTS (2048),
    // angle_[] resets to 0.0 (CARBON-R17-3, docs/wiring.md:77).
    r.bus.servo[0].position = glove1::HOME_COUNTS;
    CHECK(r.c.begin(r.now));
    CHECK(r.cmd("Q") && strstr(reply, "homed=0") && strstr(reply, "bus_err=0"));
    CHECK(r.cmd("Z ?") && !strcmp(reply, "OK 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048"));
    CHECK(r.c.angle(0) == 0.0);

    // Z <13 counts> while fresh_ == false (bus power off): updates zero_ & homed=1, does NOT overwrite stale angle_.
    r.bus.servo[2].position = glove1::HOME_COUNTS + 100;
    r.run(CONTROL_PERIOD_MS);
    const double angle2_before = r.c.angle(2);
    CHECK(fabs(angle2_before) > 5.0);
    r.bus.power = false;
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "homed=0"));
    CHECK(r.cmd("Z 2048 2048 2148 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048"));
    CHECK(r.c.angle(2) == angle2_before);  // fresh_ == false -> stale angle_ untouched
    CHECK(r.cmd("Q") && strstr(reply, "bus=down") && strstr(reply, "homed=1"));
    r.bus.power = true;
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.c.angle(2) == 0.0);  // live tick after power restore uses the new zero_[2] == 2148
    CHECK(r.cmd("Q") && strstr(reply, "bus=ok") && strstr(reply, "homed=1"));
  }
}

static void test_r18_neon1_v_seq_tag_echo_and_rejection() {
  // 1. Bare V and V <seq> echo exact alphanumeric tag in both worn and execution modes (NEON-R17-1).
  for (int exec = 0; exec <= 1; exec++) {
    Rig r(exec != 0);
    CHECK(r.c.begin(r.now));
    char base[128];
    snprintf(base, sizeof base, "OK " GLOVE1_NAME " " GLOVE1_VERSION " " GLOVE1_SERVO " %s cap_ma=%d",
             exec ? "execution" : "worn", exec ? EXEC_CURRENT_CAP_MA : WORN_CURRENT_CAP_MA);
    CHECK(r.cmd("V") && !strcmp(reply, base));
    CHECK(r.cmd("  V   ") && !strcmp(reply, base));

    const char *const valid_seqs[] = {
        "1",
        "1099511627777",
        "abcXYZ09",
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",  // exact 64 chars
    };
    for (const char *seq : valid_seqs) {
      char cmd_buf[128], want[256];
      snprintf(cmd_buf, sizeof cmd_buf, "V %s", seq);
      snprintf(want, sizeof want, "%s %s", base, seq);
      CHECK(r.cmd(cmd_buf) && !strcmp(reply, want));
    }
    // Leading/trailing blanks and comma separator are accepted (matches blank() in controller.cpp).
    char want42[256];
    snprintf(want42, sizeof want42, "%s 42", base);
    CHECK(r.cmd("  V  42 \t ") && !strcmp(reply, want42));
    CHECK(r.cmd("V,42,") && !strcmp(reply, want42));

    // Invalid V tags: extra tokens, punctuation, non-ASCII, >64 chars, or no separator.
    const char *const bad_cmds[] = {
        "V123",
        "V 1 2",
        "V 1,2",
        "V 12-34",
        "V 12_34",
        "V 12.34",
        "V !@#",
        "V \x80",
        "V 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0",  // 65 chars (> 64)
    };
    for (const char *bad : bad_cmds) {
      CHECK(!r.cmd(bad) && !strcmp(reply, "ERR unknown command"));
    }
  }

  // 2. Rejected V <bad> does NOT refresh link timeout; late valid V <seq> past LINK_TIMEOUT_MS still releases first.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
    r.run(90);
    CHECK(!r.cmd("V bad!tag") && !strcmp(reply, "ERR unknown command"));
    r.run(20);  // 110 ms since E -> rejected V did not keep link alive
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));

    CHECK(r.cmd("E") && r.c.enabled());
    r.now += LINK_TIMEOUT_MS + 1;
    CHECK(r.c.handle("V 777", r.now, reply, sizeof reply));
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
    CHECK(strstr(reply, " 777") != nullptr);
  }

  // 3. Small/zero reply buffers with V <seq> never write out of bounds (ASan+UBSan).
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    CHECK(r.c.handle("V 987654321", r.now, nullptr, 0));
    char tiny[16] = {};
    CHECK(r.c.handle("V 987654321", r.now, tiny, sizeof tiny));
    CHECK(tiny[sizeof tiny - 1] == '\0' && !strncmp(tiny, "OK " GLOVE1_NAME, 9));
  }
}

static void test_r18_carbon3_begin_resets_zero_bus_errors_pd_and_feed_state() {
  // CARBON-R17-3: Controller::begin() must reset zero_[] to HOME_COUNTS (2048), bus_errors_ to 0,
  // PD/torque state (position_mode_, want_ma_, goal_, target_, measured_ma_, angle_, rate_),
  // and partial feed() RX state (line_len_, overlong_, bad_byte_) alongside homed_ = false.
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    // Mutate home zero, position/torque PD state, measured_ma_, and bus_errors_.
    CHECK(r.cmd("Z 2617 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048"));
    CHECK(r.cmd("Q") && strstr(reply, "homed=1"));
    CHECK(r.cmd("E") && r.c.enabled());
    CHECK(r.cmd("P 10 10 10 10 10 10 10 10 10 10 10 10 10"));
    r.run(20);
    // Feed partial bad-byte line BEFORE reset (without '\n'): must NOT poison the first clean V\n after begin().
    CHECK(!r.c.feed('T', r.now, reply, sizeof reply));
    CHECK(!r.c.feed('\0', r.now, reply, sizeof reply));
    // Re-begin on live bus: zero_[], angle_[], measured_ma_[], PD state, and feed() buffer are all clean.
    r.bus.servo[0].position = glove1::HOME_COUNTS;
    CHECK(r.c.begin(r.now));
    CHECK(r.cmd("Q") && strstr(reply, "homed=0") && strstr(reply, "bus=ok") && strstr(reply, "bus_err=0"));
    CHECK(r.cmd("Z ?") && !strcmp(reply, "OK 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048"));
    CHECK(r.c.angle(0) == 0.0);
    // First clean V\n fed byte-by-byte after begin() must succeed (not ERR bad byte in line).
    CHECK(!r.c.feed('V', r.now, reply, sizeof reply));
    CHECK(r.c.feed('\n', r.now, reply, sizeof reply));
    CHECK(!strncmp(reply, "OK " GLOVE1_NAME " ", 10));

    // Also verify overlong partial feed() line is cleared by begin().
    for (int i = 0; i < 600; i++) CHECK(!r.c.feed('A', r.now, reply, sizeof reply));
    CHECK(r.c.begin(r.now));
    CHECK(!r.c.feed('V', r.now, reply, sizeof reply));
    CHECK(r.c.feed('\n', r.now, reply, sizeof reply));
    CHECK(!strncmp(reply, "OK " GLOVE1_NAME " ", 10));
  }

  // Hub-off re-begin after 3 prior bus errors must match fresh boot (bus_err=1, angle=0.0, zero=2048, measured_ma=0).
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    CHECK(r.cmd("Z 2617 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048"));
    CHECK(r.cmd("E") && r.c.enabled());
    CHECK(r.cmd("T 100 0 0 0 0 0 0 0 0 0 0 0 0"));
    r.run(20);
    r.bus.power = false;
    r.run(50);  // saturates bus_errors_ == 3
    CHECK(r.cmd("Q") && strstr(reply, "bus_err=3"));

    CHECK(!r.c.begin(r.now));  // re-begin with hub off: must match fresh boot exactly
    CHECK(r.cmd("Q") && strstr(reply, "reason=fault") && strstr(reply, "bus=down") && strstr(reply, "bus_err=1") &&
          strstr(reply, "homed=0"));
    CHECK(r.cmd("Z ?") && !strcmp(reply, "OK 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048"));
    CHECK(r.c.angle(0) == 0.0);
    CHECK(r.cmd("H") && strstr(reply, " 0.00 0.00 ") && strstr(reply, " 0 0 0 0 0 0 0 0 0 0 0 0 0"));
  }
}

static void test_r19_carbon2_handle_enforces_line_length_cap() {
  // CARBON-R18-2: Direct Controller::handle() must enforce the same 512-byte line cap (sizeof line_)
  // as Controller::feed() and Python SimController.handle(): 511 bytes accepted, >= 512 bytes rejected
  // with "ERR line too long" without executing or refreshing last_cmd_ms_.
  char line511[512];
  memset(line511, ' ', 510);
  line511[510] = 'H';
  line511[511] = '\0';

  char line512[513];
  memset(line512, ' ', 511);
  line512[511] = 'H';
  line512[512] = '\0';

  char line513[514];
  memset(line513, ' ', 512);
  line513[512] = 'H';
  line513[513] = '\0';

  char line512_e[513];
  memset(line512_e, ' ', 511);
  line512_e[511] = 'E';
  line512_e[512] = '\0';

  // 1. 512-byte "E" while disabled is rejected and does NOT enable.
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    CHECK(!r.c.handle(line512_e, r.now, reply, sizeof reply));
    CHECK(!strcmp(reply, "ERR line too long"));
    CHECK(!r.c.enabled() && r.torque_on() == 0);
  }

  // 2. 511-byte "H" is accepted and refreshes last_cmd_ms_; 512-byte and 513-byte "H" are rejected
  //    without refreshing last_cmd_ms_, so link timeout fires at 110 ms.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
    r.run(90);
    CHECK(r.c.handle(line511, r.now, reply, sizeof reply) && !strncmp(reply, "S ", 2));
    r.run(20);
    CHECK(r.c.enabled() && r.torque_on() == NUM_JOINTS);

    // Now test 512-byte and 513-byte rejections at 90 ms -> release after +20 ms.
    const char *const overlongs[] = {line512, line513};
    for (const char *over : overlongs) {
      CHECK(r.cmd("E") && r.c.enabled());
      r.run(90);
      CHECK(!r.c.handle(over, r.now, reply, sizeof reply));
      CHECK(!strcmp(reply, "ERR line too long"));
      r.run(20);  // 110 ms since E: rejected >=512-byte line did NOT refresh last_cmd_ms_
      CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));
    }
  }

  // 3. >=512-byte line arriving after LINK_TIMEOUT_MS still runs check_link_timeout() first,
  //    and null / zero-cap reply buffers stay safe under ASan+UBSan.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
    r.now += LINK_TIMEOUT_MS + 1;
    CHECK(!r.c.handle(line512, r.now, reply, sizeof reply));
    CHECK(!strcmp(reply, "ERR line too long"));
    CHECK(!r.c.enabled() && r.torque_on() == 0 && !strcmp(r.c.reason(), "link"));

    CHECK(!r.c.handle(line512, r.now, nullptr, 0));
    char tiny[8] = {};
    CHECK(!r.c.handle(line512, r.now, tiny, sizeof tiny));
    CHECK(tiny[sizeof tiny - 1] == '\0' && !strncmp(tiny, "ERR lin", 7));
  }
}

static void test_configure_safety_order_hw_error_and_wdt_pets() {  // Audit 2026-12-08, NEON-R22-3
  struct ConfigureSafetySpyBus : FakeBus {
    bool forbid_driving_on_write = false;
    bool check_mode_goal_capped = false;
    int cap_ma = WORN_CURRENT_CAP_MA;
    int saw_driving_during_cfg = 0;
    int saw_uncapped_mode_goal = 0;

    bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t width) override {
      const bool ok = FakeBus::write(id, addr, value, width);
      const int j = find(id);
      if (ok && j >= 0) {
        if (forbid_driving_on_write && servo[j].driving()) saw_driving_during_cfg++;
        if (check_mode_goal_capped && addr == glove1::ADDR_OPERATING_MODE && abs(servo[j].goal) > cap_ma)
          saw_uncapped_mode_goal++;
      }
      return ok;
    }
  };

  // M3: TORQUE_ENABLE=0 must precede BUS_WATCHDOG=0 so a tripped servo never re-energizes during configure().
  {
    ConfigureSafetySpyBus bus;
    for (auto &s : bus.servo) {
      s.mode = glove1::MODE_CURRENT;
      s.current_limit = WORN_CURRENT_CAP_MA;
      s.return_delay = glove1::RETURN_DELAY_2US;
      s.torque = 1;
      s.watchdog = SERVO_BUS_WATCHDOG_MS / 20;
      s.tripped = true;
      s.goal = WORN_CURRENT_CAP_MA;
    }
    bus.forbid_driving_on_write = true;
    glove1::Controller c(bus, false);
    CHECK(c.begin(1000) && !c.fault() && !strcmp(c.reason(), "boot"));
    CHECK(bus.saw_driving_during_cfg == 0);
  }

  // M6: ADDR_CURRENT_LIMIT must precede ADDR_OPERATING_MODE on factory servos (goal never spikes to 1750 mA).
  {
    ConfigureSafetySpyBus bus;
    bus.check_mode_goal_capped = true;
    glove1::Controller c(bus, false);
    CHECK(c.begin(1000) && !c.fault());
    CHECK(bus.saw_uncapped_mode_goal == 0);
  }

  // M5: begin() must fail into fault state when any servo already has latched HARDWARE_ERROR_STATUS != 0.
  {
    Rig r;
    r.bus.servo[3].hw_error = 0x20;
    CHECK(!r.c.begin(r.now) && r.c.fault() && !strcmp(r.c.reason(), "fault"));
  }

  // M10 & M11: configure() must pet WDT per servo during begin() (>= NUM_JOINTS), and E must pet during both
  // configure() and its per-servo enable loop (>= 2 * NUM_JOINTS).
  {
    Rig r;
    r.bus.watchdog_pets = 0;
    CHECK(r.c.begin(r.now));
    CHECK(r.bus.watchdog_pets >= NUM_JOINTS);
    r.bus.watchdog_pets = 0;
    CHECK(r.cmd("E") && r.c.enabled());
    CHECK(r.bus.watchdog_pets >= 2 * NUM_JOINTS);
  }

  // R24 (NEON-R23-2, CARBON-R23-2, OPUS-R23-1): Pin remaining configure()/begin()/E safety mutants:
  //   - Single-register EEPROM drift: ONLY mode=3 (kills right_drop_mode/M07) or ONLY return_delay=250 (kills right_drop_delay/M05).
  //   - Sticky/non-committing register ACK: write() returns true without changing value on each verified register
  //     (RETURN_DELAY_TIME, DRIVE_MODE, OPERATING_MODE, CURRENT_LIMIT, GOAL_CURRENT -> kills return_drop_right/M15,
  //      return_drop_goal/M13b, M17).
  //   - TORQUE_ENABLE=1 ACK without torque actually latching on (kills E_no_torque_readback_value/M18).
  //   - begin() dead servo 0 must NOT short-circuit TORQUE_ENABLE=0 on servos 1..12 (kills CARBON-R23-2 loop short-circuit).
  auto preconfigure_all = [](FakeBus &b) {
    for (auto &s : b.servo) {
      s.drive = 0;
      s.mode = glove1::MODE_CURRENT;
      s.current_limit = WORN_CURRENT_CAP_MA;
      s.return_delay = glove1::RETURN_DELAY_2US;
      s.torque = 0;
      s.goal = 0;
      s.hw_error = 0;
    }
    b.eeprom_writes = 0;
  };

  // (A) Single-register drift on already-configured servos: ONLY mode=3 (Position Mode).
  {
    FakeBus bus;
    preconfigure_all(bus);
    bus.servo[5].mode = 3;
    glove1::Controller c(bus, false);
    CHECK(c.begin(1000) && !c.fault());
    CHECK(bus.eeprom_writes == 1 && bus.servo[5].mode == glove1::MODE_CURRENT && bus.servo[5].goal == 0);
    // Also verify drift between begin() and E is repaired on E.
    bus.servo[5].mode = 3;
    bus.eeprom_writes = 0;
    CHECK(c.handle("E", 1000, reply, sizeof reply) && c.enabled());
    CHECK(bus.eeprom_writes == 1 && bus.servo[5].mode == glove1::MODE_CURRENT);
  }

  // (B) Single-register drift on already-configured servos: ONLY return_delay=250 (500 us).
  {
    FakeBus bus;
    preconfigure_all(bus);
    bus.servo[2].return_delay = 250;
    glove1::Controller c(bus, false);
    CHECK(c.begin(1000) && !c.fault());
    CHECK(bus.eeprom_writes == 1 && bus.servo[2].return_delay == glove1::RETURN_DELAY_2US);
    bus.servo[2].return_delay = 250;
    bus.eeprom_writes = 0;
    CHECK(c.handle("E", 1000, reply, sizeof reply) && c.enabled());
    CHECK(bus.eeprom_writes == 1 && bus.servo[2].return_delay == glove1::RETURN_DELAY_2US);
  }

  // (C) Sticky/non-committing register write ACK: write() returns true without updating the register;
  //     configure()'s readback (`right() && goal == 0`) must reject in both begin() and E.
  struct StickyRegBus : FakeBus {
    int sticky_idx = -1;
    uint16_t sticky_addr = 0;
    bool sticky_enable_only = false;  // when true, ignore only TORQUE_ENABLE=1 (allow TORQUE_ENABLE=0)

    bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t width) override {
      const int j = find(id);
      if (j >= 0 && j == sticky_idx && addr == sticky_addr) {
        if (!sticky_enable_only || value == 1) {
          servo[j].quiet_ms = 0;
          return true;  // ACK on wire without committing register change
        }
      }
      return FakeBus::write(id, addr, value, width);
    }
    bool write_currents(const int16_t *current_ma) override {
      const int16_t saved = (sticky_idx >= 0 && sticky_addr == glove1::ADDR_GOAL_CURRENT) ? servo[sticky_idx].goal : 0;
      const bool ok = FakeBus::write_currents(current_ma);
      if (sticky_idx >= 0 && sticky_addr == glove1::ADDR_GOAL_CURRENT) servo[sticky_idx].goal = saved;
      return ok;
    }
  };

  const uint16_t sticky_regs[5] = {
      glove1::ADDR_RETURN_DELAY_TIME,
      glove1::ADDR_DRIVE_MODE,
      glove1::ADDR_OPERATING_MODE,
      glove1::ADDR_CURRENT_LIMIT,
      glove1::ADDR_GOAL_CURRENT,
  };
  for (uint16_t reg : sticky_regs) {
    StickyRegBus bus;
    preconfigure_all(bus);
    const int k = 6;
    if (reg == glove1::ADDR_RETURN_DELAY_TIME) bus.servo[k].return_delay = 250;
    else if (reg == glove1::ADDR_DRIVE_MODE) bus.servo[k].drive = 1;
    else if (reg == glove1::ADDR_OPERATING_MODE) bus.servo[k].mode = 3;
    else if (reg == glove1::ADDR_CURRENT_LIMIT) bus.servo[k].current_limit = 1750;
    else if (reg == glove1::ADDR_GOAL_CURRENT) bus.servo[k].goal = 40;
    bus.sticky_idx = k;
    bus.sticky_addr = reg;
    glove1::Controller c(bus, false);
    CHECK(!c.begin(1000) && c.fault() && !strcmp(c.reason(), "fault"));
    CHECK(!c.handle("E", 1000, reply, sizeof reply) && !c.enabled() && c.fault() && !strcmp(c.reason(), "fault"));
    for (int j = 0; j < NUM_JOINTS; j++) CHECK(bus.servo[j].torque == 0);
  }

  // (D) E TORQUE_ENABLE=1 ACK-without-enable (hw_error==0, torque stays 0):
  //     readback `torque == 1` must fail E with ERR bus and release earlier servos 0..k-1.
  {
    StickyRegBus bus;
    preconfigure_all(bus);
    glove1::Controller c(bus, false);
    CHECK(c.begin(1000) && !c.fault());
    bus.sticky_idx = 5;
    bus.sticky_addr = glove1::ADDR_TORQUE_ENABLE;
    bus.sticky_enable_only = true;
    CHECK(!c.handle("E", 1000, reply, sizeof reply));
    CHECK(!c.enabled() && !strcmp(c.reason(), "bus"));
    CHECK(!strcmp(reply, "ERR bus: a servo did not take the enable"));
    CHECK(c.handle("Q", 1000, reply, sizeof reply) && strstr(reply, "en=0 reason=bus"));
    for (int j = 0; j < NUM_JOINTS; j++) CHECK(bus.servo[j].torque == 0);
  }

  // (E) begin() with servo 0 dead while servos 1..12 are live, factory-unconfigured, and holding torque=1:
  //     must NOT short-circuit after servo 0 fails; every live servo 1..12 must be disarmed and configured
  //     inside begin()'s configure() loop (before begin()'s trailing tick() runs).
  {
    struct BeginLoopSpyBus : FakeBus {
      mutable int live_torque_on_at_now_ms = -1;
      uint32_t now_ms(uint32_t fallback_ms) const override {
        if (live_torque_on_at_now_ms < 0) {
          int on = 0;
          for (int j = 1; j < NUM_JOINTS; j++)
            if (servo[j].torque) on++;
          live_torque_on_at_now_ms = on;
        }
        return FakeBus::now_ms(fallback_ms);
      }
    };
    BeginLoopSpyBus bus;
    for (int j = 0; j < NUM_JOINTS; j++) {
      bus.servo[j].torque = 1;
      bus.servo[j].goal = 100;
      bus.servo[j].watchdog = SERVO_BUS_WATCHDOG_MS / 20;
    }
    bus.dead = 0;
    glove1::Controller c(bus, false);
    CHECK(!c.begin(1000) && c.fault() && !strcmp(c.reason(), "fault"));
    CHECK(bus.live_torque_on_at_now_ms == 0);
    CHECK(bus.watchdog_pets >= NUM_JOINTS);
    for (int j = 1; j < NUM_JOINTS; j++) {
      CHECK(bus.servo[j].torque == 0 && bus.servo[j].goal == 0 && bus.servo[j].watchdog == 0);
      CHECK(bus.servo[j].mode == glove1::MODE_CURRENT && bus.servo[j].current_limit == WORN_CURRENT_CAP_MA);
      CHECK(bus.servo[j].return_delay == glove1::RETURN_DELAY_2US);
    }
  }
}

static void test_r25_controller_safety_mutants_and_parser_strictness() {  // Council R24: OPUS-R24-1/2, NEON-R24-1, CARBON-R24-3
  char line[256];

  // 1. OPUS-R24-1(a) / NEON-R24-1 (controller.cpp:465, kills c_E_no_want_zero / M1):
  //    A succeeding re-entrant E after T 100 must reset want_ma_[j] = 0.0 so the next tick drives 0 mA.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
    r.all("T", 100.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    for (int j = 0; j < NUM_JOINTS; j++) CHECK(r.bus.servo[j].goal == JOINTS[j].sign * 100);
    CHECK(r.cmd("E") && r.c.enabled());  // succeeding re-entrant E (no X, no fault)
    r.run(CONTROL_PERIOD_MS);            // no new T sent
    CHECK(r.c.enabled());
    for (int j = 0; j < NUM_JOINTS; j++) CHECK(r.bus.servo[j].goal == 0);
  }

  // 2. NEON-R24-1 (controller.cpp:473, kills M2a position_mode_ = false in E):
  //    Both P -> X -> E and P -> re-entrant E must clear position_mode_ so moving a joint afterwards drives 0 mA.
  for (int reentrant = 0; reentrant < 2; reentrant++) {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
    r.all("P", 15.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.bus.servo[0].goal != 0);
    if (!reentrant) CHECK(r.cmd("X") && !r.c.enabled());
    CHECK(r.cmd("E") && r.c.enabled());
    for (int j = 0; j < NUM_JOINTS; j++) r.bus.servo[j].position = glove1::HOME_COUNTS + 100;
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.c.enabled());
    for (int j = 0; j < NUM_JOINTS; j++) CHECK(r.bus.servo[j].goal == 0);
  }

  // 3. OPUS-R24-1(b) (controller.cpp:435-436, kills c_E_off_not_cleared):
  //    If servo 5 (G06) missed X's torque-off (off_[5] = true) and E succeeds before the retry tick,
  //    E must clear off_[5] so the next tick does NOT silently switch G06 off while Q says en=1 bus=ok.
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
    r.bus.deaf = 5;
    r.bus.deaf_writes = 1;
    CHECK(r.cmd("X") && !r.c.enabled() && r.bus.servo[5].torque == 1);
    CHECK(r.cmd("E") && r.c.enabled());
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.c.enabled() && r.bus.servo[5].torque == 1 && r.torque_on() == NUM_JOINTS);
    CHECK(r.cmd("Q") && strstr(reply, "en=1 reason=none") && strstr(reply, "bus=ok") && strstr(reply, "bus_err=0"));
  }

  // 4. OPUS-R24-1(c) (controller.cpp:314-315, kills c_tick_write_ok_noreset):
  //    Non-consecutive read misses (miss, miss, good, miss; and 3 isolated misses separated by good ticks)
  //    must reset bus_errors_ = 0 on good enabled ticks and NEVER release with reason="bus".
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
    r.bus.fail_reads = 2;
    r.run(2 * CONTROL_PERIOD_MS);
    CHECK(r.c.enabled() && r.cmd("Q") && strstr(reply, "bus_err=2"));
    CHECK(r.cmd("H"));
    r.run(CONTROL_PERIOD_MS);  // good read + write_currents(out) -> resets bus_errors_ to 0
    CHECK(r.c.enabled() && r.cmd("Q") && strstr(reply, "bus_err=0"));
    r.bus.fail_reads = 1;
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.c.enabled() && !strcmp(r.c.reason(), "none") && r.cmd("Q") && strstr(reply, "bus_err=1"));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.c.enabled() && r.cmd("Q") && strstr(reply, "bus_err=0"));

    // Three isolated single-tick read misses separated by good ticks and H keepalives.
    for (int i = 0; i < 3; i++) {
      r.bus.fail_reads = 1;
      r.run(CONTROL_PERIOD_MS);
      CHECK(r.cmd("H"));
      r.run(CONTROL_PERIOD_MS);
      CHECK(r.c.enabled() && !strcmp(r.c.reason(), "none") && r.cmd("Q") && strstr(reply, "bus_err=0"));
    }
    CHECK(r.c.enabled() && !strcmp(r.c.reason(), "none") && r.torque_on() == NUM_JOINTS);
  }

  // 5. OPUS-R24-1(d) (controller.cpp:476, kills c_E_buserr_keep):
  //    Stale bus_err=2 from disabled failed ticks must be cleared to 0 by a clean E, so one later miss does not release.
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    r.bus.fail_reads = 2;
    r.run(2 * CONTROL_PERIOD_MS);
    CHECK(r.cmd("Q") && strstr(reply, "bus_err=2"));
    CHECK(r.cmd("E") && r.c.enabled());
    CHECK(r.cmd("Q") && strstr(reply, "bus_err=0"));
    r.bus.fail_reads = 1;
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.c.enabled() && !strcmp(r.c.reason(), "none") && r.cmd("Q") && strstr(reply, "bus_err=1"));
  }

  // 6. OPUS-R24-1(e) (controller.cpp:248 used at :569, kills c_ra_no_pos):
  //    After a tick reads servo 0 at HOME+52 (2100), Z <2100, 2048..> must recompute angle_[0] == 0.00 immediately.
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    r.bus.servo[0].position = glove1::HOME_COUNTS + 52;
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.cmd("Z 2100 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048"));
    CHECK(fabs(r.c.angle(0)) < 1e-9);
    CHECK(r.cmd("H") && strstr(reply, " 0 1 0.00 "));
  }

  // 7. OPUS-R24-1(f) / NEON-R24-1 / CARBON-R24-3 (controller.cpp:218, kills >=/> and <=/< exact-bound mutants):
  //    Exact deg == hi and deg == lo clamp outward torque to 0.0 while allowing inward torque, including G06 middle_pip
  //    at exact encoder count HOME_COUNTS + 512 (45.0 deg == JOINTS[5].hi bit-for-bit).
  {
    Rig r;
    CHECK(r.c.begin(r.now) && r.cmd("E") && r.c.enabled());
    for (int j = 0; j < NUM_JOINTS; j++) {
      CHECK(r.c.limit(j, 100.0, JOINTS[j].hi) == 0.0);
      CHECK(r.c.limit(j, -100.0, JOINTS[j].hi) == -100.0);
      CHECK(r.c.limit(j, -100.0, JOINTS[j].lo) == 0.0);
      CHECK(r.c.limit(j, 100.0, JOINTS[j].lo) == 100.0);
    }
    // End-to-end tick() clamp at JOINTS[5].hi (derived from config.h, never hardcoded to a stale limit).
    const int32_t hi5_counts = (int32_t)ceil(JOINTS[5].hi * COUNTS_PER_REV / 360.0);
    r.bus.servo[5].position = glove1::HOME_COUNTS + JOINTS[5].sign * hi5_counts;
    r.all("T", 100.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.c.angle(5) >= JOINTS[5].hi && r.bus.servo[5].goal == 0);
    r.all("T", -100.0, line);
    CHECK(r.cmd(line));
    r.run(CONTROL_PERIOD_MS);
    CHECK(r.bus.servo[5].goal == JOINTS[5].sign * -100);
  }

  // 8. OPUS-R24-2 parser strictness (controller.cpp:124, :114, :69, :531):
  //    Reject 14-count Z, glued token Z 2048+2048, glued token T/P 1-2, and trailing chars after Z ?.
  {
    Rig r;
    CHECK(r.c.begin(r.now));
    CHECK(!r.cmd("Z 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048") && strstr(reply, "ERR home"));
    CHECK(!r.cmd("Z 2048+2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048 2048") && strstr(reply, "ERR home"));
    CHECK(!r.cmd("Z ?x") && strstr(reply, "ERR home"));
    CHECK(!r.cmd("Z ? 1") && strstr(reply, "ERR home"));
    CHECK(r.cmd("E") && r.c.enabled());
    CHECK(!r.cmd("T 1-2 3 4 5 6 7 8 9 10 11 12 13") && !strcmp(reply, "ERR need 13 numbers"));
    CHECK(!r.cmd("P 1-2 3 4 5 6 7 8 9 10 11 12 13") && !strcmp(reply, "ERR need 13 numbers"));
  }
}

static void test_r38_watchdog_inter_feed_gap_budget() {  // Council R37, OPUS-R37-2
  // Mirror firmware/firmware.ino's exact deadline constants (pinned equal by tests/test_firmware.py).
  const uint32_t SKETCH_DXL_TIMEOUT_MS = 5;
  const uint32_t SKETCH_DXL_EEPROM_TIMEOUT_MS = 50;
  const uint16_t SKETCH_DXL_EEPROM_END_ADDR = 64;
  const uint32_t SKETCH_DXL_SYNC_READ_TIMEOUT_MS = 3;
  const uint32_t SKETCH_WATCHDOG_MS = 500;
  // SAM D21 OSCULP32K WDT period: 474-524 ms at 25 C (31.293-34.570 kHz), 431-641 ms over -40..85 C
  // (25.559-38.011 kHz). Pin against the full -40..85 C worst-case fast oscillator (38.011 kHz -> 431.033 ms).
  const uint64_t WDT_MIN_PERIOD_25C_US = (uint64_t)SKETCH_WATCHDOG_MS * 1000ULL * 32768ULL / 34570ULL;
  const uint64_t WDT_MIN_PERIOD_US = (uint64_t)SKETCH_WATCHDOG_MS * 1000ULL * 32768ULL / 38011ULL;
  const uint64_t WDT_MAX_PERIOD_US = (uint64_t)SKETCH_WATCHDOG_MS * 1000ULL * 32768ULL / 25559ULL;
  CHECK(WDT_MIN_PERIOD_25C_US == 473936ULL);
  CHECK(WDT_MIN_PERIOD_US == 431033ULL);
  CHECK(WDT_MAX_PERIOD_US == 641026ULL);

  auto force_all_four_eeprom_dirty = [](FakeBus &bus) {
    for (auto &s : bus.servo) {
      s.return_delay = 250;
      s.drive = 1;
      s.mode = 3;
      s.current_limit = 1750;
    }
  };
  auto run_loop_pass = [](FakeBus &bus, Controller &c, uint64_t &now_us, const char *cmd) -> bool {
    bus.record_wdt_pet();  // firmware.ino loop() top
    c.tick((uint32_t)(now_us / 1000ULL));
    const bool ok = c.handle(cmd, (uint32_t)(now_us / 1000ULL), reply, sizeof reply);
    bus.record_wdt_pet();  // next loop() top
    return ok;
  };

  // 1. Exact sketch deadlines, all 4 EEPROM registers dirty, last Sync Read packet lost -> release("bus").
  //    With pet_watchdog() in release(), worst gap is last configure() (265 ms) + Sync Read (39 ms) = 304.0 ms
  //    (without release()'s feed this would be 369.3 ms).
  {
    FakeBus bus;
    Controller c(bus, false);
    CHECK(c.begin(1000));
    force_all_four_eeprom_dirty(bus);
    uint64_t now_us = 1000000ULL;
    bus.virtual_us = &now_us;
    bus.eeprom_end_addr = SKETCH_DXL_EEPROM_END_ADDR;
    bus.ram_op_us = SKETCH_DXL_TIMEOUT_MS * 1000U;
    bus.ram_timeout_us = SKETCH_DXL_TIMEOUT_MS * 1000U;
    bus.eeprom_write_us = SKETCH_DXL_EEPROM_TIMEOUT_MS * 1000U;
    bus.eeprom_timeout_us = SKETCH_DXL_EEPROM_TIMEOUT_MS * 1000U;
    bus.sync_read_ok_us = SKETCH_DXL_SYNC_READ_TIMEOUT_MS * 1000U;
    bus.sync_read_timeout_us = SKETCH_DXL_SYNC_READ_TIMEOUT_MS * 1000U;
    bus.bus_idle_guard_us = dxl2::BUS_IDLE_US;
    bus.eeprom_writes = 0;
    bus.watchdog_pets = 0;
    bus.fail_reads = 2;  // 1st consumed by tick(), 2nd fails E's Sync Read -> release("bus")

    const uint64_t t0 = now_us;
    CHECK(!run_loop_pass(bus, c, now_us, "E"));
    CHECK(!c.enabled() && !strcmp(c.reason(), "bus"));
    CHECK(bus.eeprom_writes == 4 * NUM_JOINTS);
    CHECK(bus.watchdog_pets == 2 + NUM_JOINTS + 1);  // 2 loop tops + 13 configure() + 1 release()
    CHECK(now_us - t0 > 3500000ULL);                 // whole E pass > 3.5 s (>> WATCHDOG_MS)
    const uint64_t expected_gap_us =
        (uint64_t)(13 * SKETCH_DXL_TIMEOUT_MS + 4 * SKETCH_DXL_EEPROM_TIMEOUT_MS +
                   NUM_JOINTS * SKETCH_DXL_SYNC_READ_TIMEOUT_MS) *
        1000ULL;
    CHECK(expected_gap_us == 304000ULL);
    CHECK(bus.max_wdt_gap_us == expected_gap_us);
    CHECK(bus.max_wdt_gap_us < WDT_MIN_PERIOD_US);
  }

  // 2. Worst-case deadlines + 1 Mbps TX wire time + adversarial BUS_DRAIN_MAX_US (5 ms) noisy bus
  //    where power drops during E's Sync Read so all 13 release() writes time out and drain 5 ms each.
  {
    struct DropOnSecondReadBus : FakeBus {
      int reads = 0;
      bool read_state(int32_t *position, int16_t *current_ma) override {
        reads++;
        if (reads == 2) {
          fail_reads = 1;
          const bool ok = FakeBus::read_state(position, current_ma);
          power = false;  // bus goes dead right after E's failed Sync Read, so all 13 release() writes time out
          return ok;
        }
        return FakeBus::read_state(position, current_ma);
      }
    };
    DropOnSecondReadBus bus;
    Controller c(bus, false);
    CHECK(c.begin(1000));
    force_all_four_eeprom_dirty(bus);
    uint64_t now_us = 1000000ULL;
    bus.virtual_us = &now_us;
    bus.eeprom_end_addr = SKETCH_DXL_EEPROM_END_ADDR;
    bus.ram_op_us = SKETCH_DXL_TIMEOUT_MS * 1000U + 140U;
    bus.ram_timeout_us = SKETCH_DXL_TIMEOUT_MS * 1000U + 140U;
    bus.eeprom_write_us = SKETCH_DXL_EEPROM_TIMEOUT_MS * 1000U + 140U;
    bus.eeprom_timeout_us = SKETCH_DXL_EEPROM_TIMEOUT_MS * 1000U + 140U;
    bus.sync_read_tx_us = 270U;
    bus.sync_read_ok_us = SKETCH_DXL_SYNC_READ_TIMEOUT_MS * 1000U;
    bus.sync_read_timeout_us = SKETCH_DXL_SYNC_READ_TIMEOUT_MS * 1000U;
    bus.sync_write_us = 530U;
    bus.bus_idle_guard_us = dxl2::BUS_DRAIN_MAX_US;  // 5000 us adversarial continuous noise
    bus.reads = 0;
    bus.eeprom_writes = 0;
    bus.watchdog_pets = 0;

    CHECK(!run_loop_pass(bus, c, now_us, "E"));
    CHECK(!c.enabled() && !strcmp(c.reason(), "bus"));
    CHECK(bus.eeprom_writes == 4 * NUM_JOINTS);
    // Gap 1 = last configure() (13*5140 + 4*50140 = 267380) + failed Sync Read (270 + 13*3000 = 39270) = 306650 us.
    // Gap 2 = release() with 5 ms noisy-bus drain per timeout = 132350 us (isolated by release()'s feed!).
    CHECK(bus.max_wdt_gap_us == 306650ULL);
    CHECK(bus.max_wdt_gap_us < WDT_MIN_PERIOD_US);
  }

  // 3. All-deadline worst case, E succeeds (enabled): handle("E") takes 3.7162 s (tick + E = 3.7555 s,
  //    both strictly < host 4.5 s ENABLE_TIMEOUT_S); same 306.65 ms peak WDT gap before enable loop feeds.
  {
    FakeBus bus;
    Controller c(bus, false);
    CHECK(c.begin(1000));
    force_all_four_eeprom_dirty(bus);
    uint64_t now_us = 1000000ULL;
    bus.virtual_us = &now_us;
    bus.eeprom_end_addr = SKETCH_DXL_EEPROM_END_ADDR;
    bus.ram_op_us = SKETCH_DXL_TIMEOUT_MS * 1000U + 140U;
    bus.ram_timeout_us = SKETCH_DXL_TIMEOUT_MS * 1000U + 140U;
    bus.eeprom_write_us = SKETCH_DXL_EEPROM_TIMEOUT_MS * 1000U + 140U;
    bus.eeprom_timeout_us = SKETCH_DXL_EEPROM_TIMEOUT_MS * 1000U + 140U;
    bus.sync_read_tx_us = 270U;
    bus.sync_read_ok_us = SKETCH_DXL_SYNC_READ_TIMEOUT_MS * 1000U;
    bus.sync_read_timeout_us = SKETCH_DXL_SYNC_READ_TIMEOUT_MS * 1000U;
    bus.sync_write_us = 530U;
    bus.bus_idle_guard_us = dxl2::BUS_IDLE_US;
    bus.eeprom_writes = 0;
    bus.watchdog_pets = 0;

    const uint64_t t0 = now_us;
    CHECK(run_loop_pass(bus, c, now_us, "E") && c.enabled());
    CHECK(bus.eeprom_writes == 4 * NUM_JOINTS);
    CHECK(bus.watchdog_pets == 2 + 2 * NUM_JOINTS);
    const uint64_t expected_sync_read_us = 270ULL + (uint64_t)NUM_JOINTS * SKETCH_DXL_SYNC_READ_TIMEOUT_MS * 1000ULL;
    const uint64_t expected_e_us =
        530ULL +
        (uint64_t)NUM_JOINTS * (13ULL * (SKETCH_DXL_TIMEOUT_MS * 1000ULL + 140ULL) +
                                4ULL * (SKETCH_DXL_EEPROM_TIMEOUT_MS * 1000ULL + 140ULL)) +
        expected_sync_read_us + (uint64_t)NUM_JOINTS * (3ULL * (SKETCH_DXL_TIMEOUT_MS * 1000ULL + 140ULL));
    CHECK(expected_e_us == 3716200ULL);
    CHECK(now_us - t0 == expected_sync_read_us + expected_e_us);  // tick Sync Read + handle("E") = 3.75547 s
    CHECK(now_us - t0 < 4500000ULL);                              // strictly within host 4.5 s ENABLE_TIMEOUT_S
    CHECK(bus.max_wdt_gap_us == 306650ULL);
    CHECK(bus.max_wdt_gap_us < WDT_MIN_PERIOD_US);
  }

  // 4. Realistic 50 ms EEPROM + fast RAM model (app/link.py:27): whole E ~2.66 s, max gap ~207 ms.
  {
    FakeBus bus;
    Controller c(bus, false);
    CHECK(c.begin(1000));
    force_all_four_eeprom_dirty(bus);
    uint64_t now_us = 1000000ULL;
    bus.virtual_us = &now_us;
    bus.eeprom_end_addr = SKETCH_DXL_EEPROM_END_ADDR;
    bus.ram_op_us = 260U;  // 1 Mbps TX + 10 us return delay + status RX
    bus.ram_timeout_us = SKETCH_DXL_TIMEOUT_MS * 1000U + 140U;
    bus.eeprom_write_us = SKETCH_DXL_EEPROM_TIMEOUT_MS * 1000U;
    bus.eeprom_timeout_us = SKETCH_DXL_EEPROM_TIMEOUT_MS * 1000U + 140U;
    bus.sync_read_tx_us = 270U;
    bus.sync_read_ok_us = 260U;
    bus.sync_read_timeout_us = SKETCH_DXL_SYNC_READ_TIMEOUT_MS * 1000U;
    bus.sync_write_us = 530U;
    bus.bus_idle_guard_us = dxl2::BUS_IDLE_US;
    bus.eeprom_writes = 0;
    bus.watchdog_pets = 0;

    const uint64_t t0 = now_us;
    CHECK(run_loop_pass(bus, c, now_us, "E") && c.enabled());
    CHECK(bus.eeprom_writes == 4 * NUM_JOINTS);
    CHECK(now_us - t0 > 2600000ULL && now_us - t0 < 2800000ULL);
    CHECK(bus.max_wdt_gap_us == 207030ULL);
    CHECK(bus.max_wdt_gap_us < WDT_MIN_PERIOD_US);
  }

  // 5. No-servo-answering E, dead-bus tick()+link-timeout+X, and deadline tick()+bare Z stay far below WDT_MIN_PERIOD_US.
  {
    // 5a. E with no servo answering (power off).
    FakeBus bus;
    Controller c(bus, false);
    bus.power = false;
    CHECK(!c.begin(1000));
    uint64_t now_us = 1000000ULL;
    bus.virtual_us = &now_us;
    bus.ram_op_us = bus.ram_timeout_us = SKETCH_DXL_TIMEOUT_MS * 1000U + 140U;
    bus.sync_write_us = 530U;
    bus.bus_idle_guard_us = dxl2::BUS_IDLE_US;
    bus.watchdog_pets = 0;
    CHECK(!run_loop_pass(bus, c, now_us, "E") && !strcmp(c.reason(), "fault"));
    CHECK(bus.max_wdt_gap_us < 80000ULL);
    CHECK(bus.max_wdt_gap_us < WDT_MIN_PERIOD_US);

    // 5b. Link-timeout release("link") + pending retry in tick() + X release("stop") on dead bus in one loop() pass.
    FakeBus bus2;
    Controller c2(bus2, false);
    CHECK(c2.begin(1000) && c2.handle("E", 1000, reply, sizeof reply) && c2.enabled());
    uint64_t now2_us = (1000ULL + LINK_TIMEOUT_MS + 10ULL) * 1000ULL;
    bus2.power = false;
    bus2.virtual_us = &now2_us;
    bus2.ram_op_us = bus2.ram_timeout_us = SKETCH_DXL_TIMEOUT_MS * 1000U + 140U;
    bus2.sync_write_us = 530U;
    bus2.bus_idle_guard_us = dxl2::BUS_IDLE_US;
    bus2.watchdog_pets = 0;
    CHECK(run_loop_pass(bus2, c2, now2_us, "X") && !c2.enabled() && !strcmp(c2.reason(), "stop"));
    CHECK(bus2.watchdog_pets == 4);  // 2 loop tops + release("link") + release("stop")
    CHECK(bus2.max_wdt_gap_us < 150000ULL);
    CHECK(bus2.max_wdt_gap_us < WDT_MIN_PERIOD_US);

    // 5c. Healthy disabled tick() at Sync Read deadline + bare Z at RAM read deadline.
    FakeBus bus3;
    Controller c3(bus3, false);
    CHECK(c3.begin(1000));
    uint64_t now3_us = 1010000ULL;
    bus3.virtual_us = &now3_us;
    bus3.ram_op_us = bus3.ram_timeout_us = SKETCH_DXL_TIMEOUT_MS * 1000U + 140U;
    bus3.sync_read_tx_us = 270U;
    bus3.sync_read_ok_us = bus3.sync_read_timeout_us = SKETCH_DXL_SYNC_READ_TIMEOUT_MS * 1000U;
    bus3.watchdog_pets = 0;
    CHECK(run_loop_pass(bus3, c3, now3_us, "Z") && c3.homed());
    CHECK(bus3.max_wdt_gap_us == 270ULL + NUM_JOINTS * 3000ULL + NUM_JOINTS * 5140ULL);  // 106.09 ms
    CHECK(bus3.max_wdt_gap_us < WDT_MIN_PERIOD_US);
  }
}

static void test_r53_dxl2_and_controller_boundary_guards() {
  // 1. dxl2::build_packet exact capacity & byte-stuffing bounds on exact-size heap buffers (ASan-guarded)
  //    (NEON-R52-4, CARBON-R52-3, OPUS-R52-2: DXL_05..DXL_09).
  {
    uint8_t *buf9 = new uint8_t[9];
    CHECK(dxl2::build_packet(1, dxl2::INST_READ, nullptr, 0, buf9, 9) == 0);
    delete[] buf9;

    uint8_t *buf10 = new uint8_t[10];
    const uint32_t n10 = dxl2::build_packet(1, dxl2::INST_READ, nullptr, 0, buf10, 10);
    CHECK(n10 == 10);
    CHECK(buf10[0] == 0xFF && buf10[1] == 0xFF && buf10[2] == 0xFD && buf10[3] == 0x00 && buf10[4] == 1);
    CHECK(buf10[5] == 3 && buf10[6] == 0 && buf10[7] == dxl2::INST_READ);
    uint16_t crc10 = 0;
    for (uint32_t i = 0; i < 8; i++) crc10 = dxl2::crc16_update(crc10, buf10[i]);
    CHECK(buf10[8] == (uint8_t)(crc10 & 0xFFu) && buf10[9] == (uint8_t)(crc10 >> 8));
    delete[] buf10;

    // Non-FF-FF-FD sequence {0x10, 0xFF, 0xFD} must NOT be stuffed (kills TX prev2 omission X24).
    const uint8_t no_stuff[3] = {0x10, 0xFF, 0xFD};
    uint8_t tx20[20] = {};
    const uint32_t n13 = dxl2::build_packet(1, dxl2::INST_WRITE, no_stuff, 3, tx20, sizeof tx20);
    CHECK(n13 == 13);
    CHECK(tx20[8] == 0x10 && tx20[9] == 0xFF && tx20[10] == 0xFD);

    // Exact-size stuffed sequence {0xFF, 0xFF, 0xFD} needs 14 bytes (13 must fail closed, 14 must succeed).
    const uint8_t do_stuff[3] = {0xFF, 0xFF, 0xFD};
    uint8_t *buf13 = new uint8_t[13];
    CHECK(dxl2::build_packet(1, dxl2::INST_WRITE, do_stuff, 3, buf13, 13) == 0);
    delete[] buf13;

    uint8_t *buf14 = new uint8_t[14];
    const uint32_t n14 = dxl2::build_packet(1, dxl2::INST_WRITE, do_stuff, 3, buf14, 14);
    CHECK(n14 == 14);
    CHECK(buf14[8] == 0xFF && buf14[9] == 0xFF && buf14[10] == 0xFD && buf14[11] == 0xFD);
    uint16_t crc14 = 0;
    for (uint32_t i = 0; i < 12; i++) crc14 = dxl2::crc16_update(crc14, buf14[i]);
    CHECK(buf14[12] == (uint8_t)(crc14 & 0xFFu) && buf14[13] == (uint8_t)(crc14 >> 8));
    delete[] buf14;

    // R54 (NEON-R53-5 / CARBON-R53-4, kills DXL_A3): TX post-stuffing prev2/prev1 reset on {FF, FF, FD, FD}
    // and {FF, FF, FD, FF, FD} must emit exactly ONE stuffed 0xFD (never re-trigger stuffing on trailing bytes).
    const uint8_t stuff_fd[4] = {0xFF, 0xFF, 0xFD, 0xFD};
    uint8_t *buf15 = new uint8_t[15];
    const uint32_t n15 = dxl2::build_packet(1, dxl2::INST_WRITE, stuff_fd, 4, buf15, 15);
    CHECK(n15 == 15);
    CHECK(buf15[5] == 8 && buf15[6] == 0);  // inst(1) + 5 stuffed param bytes + crc(2)
    CHECK(buf15[8] == 0xFF && buf15[9] == 0xFF && buf15[10] == 0xFD && buf15[11] == 0xFD && buf15[12] == 0xFD);
    uint16_t crc15 = 0;
    for (uint32_t i = 0; i < 13; i++) crc15 = dxl2::crc16_update(crc15, buf15[i]);
    CHECK(buf15[13] == (uint8_t)(crc15 & 0xFFu) && buf15[14] == (uint8_t)(crc15 >> 8));
    delete[] buf15;

    const uint8_t stuff_ff_fd[5] = {0xFF, 0xFF, 0xFD, 0xFF, 0xFD};
    uint8_t *buf16 = new uint8_t[16];
    const uint32_t n16 = dxl2::build_packet(1, dxl2::INST_WRITE, stuff_ff_fd, 5, buf16, 16);
    CHECK(n16 == 16);
    CHECK(buf16[5] == 9 && buf16[6] == 0);
    CHECK(buf16[8] == 0xFF && buf16[9] == 0xFF && buf16[10] == 0xFD && buf16[11] == 0xFD &&
          buf16[12] == 0xFF && buf16[13] == 0xFD);
    uint16_t crc16 = 0;
    for (uint32_t i = 0; i < 14; i++) crc16 = dxl2::crc16_update(crc16, buf16[i]);
    CHECK(buf16[14] == (uint8_t)(crc16 & 0xFFu) && buf16[15] == (uint8_t)(crc16 >> 8));
    delete[] buf16;
  }

  // 1b. R54 (NEON-R53-5 / CARBON-R53-4, kills DXL_A9): direct rx_status() must zero *err_out on entry even when
  //     failing on timeout, bad CRC, or wrong ID (never leaking a caller's pre-seeded 0x80 Hardware Error Alert).
  {
    FakeClock clk;
    FakeUart uart;
    uart.clk = &clk;
    dxl2::Transport<FakeUart, FakeClock> proto(uart, clk);
    uint8_t out[4] = {};

    // Timeout with pre-seeded 0x80 alert bit.
    uint8_t err = 0x80;
    CHECK(!proto.rx_status(1, out, 2, 1000, &err));
    CHECK(err == 0);

    // Bad CRC status packet with pre-seeded 0x80 alert bit.
    const uint8_t pay2[2] = {0x11, 0x22};
    uint8_t bad_pkt[20] = {};
    const size_t bad_len = make_status_packet(1, 0x80, pay2, 2, bad_pkt, sizeof bad_pkt);
    bad_pkt[bad_len - 1] ^= 0xFFu;
    uart.push_rx(bad_pkt, bad_len);
    err = 0x80;
    CHECK(!proto.rx_status(1, out, 2, 5000, &err));
    CHECK(err == 0);

    // Clean status packet clears pre-seeded err to 0; genuine 0x80 packet writes 0x80.
    uint8_t ok_pkt[20] = {};
    const size_t ok_len = make_status_packet(1, 0x00, pay2, 2, ok_pkt, sizeof ok_pkt);
    uart.push_rx(ok_pkt, ok_len);
    err = 0x80;
    CHECK(proto.rx_status(1, out, 2, 5000, &err));
    CHECK(err == 0 && out[0] == 0x11 && out[1] == 0x22);

    uint8_t alert_pkt[20] = {};
    const size_t alert_len = make_status_packet(1, 0x80, pay2, 2, alert_pkt, sizeof alert_pkt);
    uart.push_rx(alert_pkt, alert_len);
    err = 0x00;
    CHECK(proto.rx_status(1, out, 2, 5000, &err));
    CHECK(err == 0x80);
  }

  // 2. dxl2::Transport::rx_status transient negative read() (c < 0) must be skipped, not cast to 0xFF (NEON-R52-4).
  {
    struct TransientNegUart {
      uint8_t rx[64] = {};
      size_t rx_head = 0, rx_tail = 0;
      int neg_at = 9;  // inject transient -1 mid-payload
      int neg_left = 2;
      int available() { return (rx_head < rx_tail) ? 1 : 0; }
      int read() {
        if ((int)rx_head == neg_at && neg_left > 0) {
          neg_left--;
          return -1;
        }
        return rx_head < rx_tail ? rx[rx_head++] : -1;
      }
      size_t write(const uint8_t *, size_t n) { return n; }
      void flush() {}
    };
    FakeClock clk;
    TransientNegUart uart;
    const uint8_t payload[4] = {0x12, 0x34, 0x56, 0x78};
    uart.rx_tail = make_status_packet(2, 0x00, payload, 4, uart.rx, sizeof uart.rx);
    dxl2::Transport<TransientNegUart, FakeClock> proto(uart, clk);
    uint8_t out[4] = {};
    CHECK(proto.rx_status(2, out, 4, 5000));
    CHECK(memcmp(out, payload, 4) == 0);
  }

  // 3. dxl2::Transport::rx_status null out_buf with expected_len > 0 must fail closed (NEON-R52-4).
  {
    FakeClock clk;
    FakeUart uart;
    uart.clk = &clk;
    const uint8_t payload[4] = {0xAA, 0xBB, 0xCC, 0xDD};
    uint8_t pkt[32] = {};
    const size_t plen = make_status_packet(3, 0x00, payload, 4, pkt, sizeof pkt);
    uart.push_rx(pkt, plen);
    dxl2::Transport<FakeUart, FakeClock> proto(uart, clk);
    CHECK(!proto.rx_status(3, nullptr, 4, 5000));
    CHECK(proto.idle_wait_pending());
  }

  // 4. dxl2::Transport RX un-stuffing must require prev2 == 0xFF (OPUS-R52-2 X10):
  //    Sync Read 10-byte status payloads containing `10 FF FD ...` (cur=-240 mA, vel=-3) and
  //    `9C FF FD ...` (cur=-100 mA, vel=+253) must both be accepted and decoded byte-exact.
  {
    FakeClock clk;
    FakeUart uart;
    uart.clk = &clk;
    const uint8_t p1[10] = {0x10, 0xFF, 0xFD, 0xFF, 0xFF, 0xFF, 0x00, 0x08, 0x00, 0x00};
    const uint8_t p2[10] = {0x9C, 0xFF, 0xFD, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00};
    uint8_t s1[32] = {}, s2[32] = {}, combined[64] = {};
    const size_t n1 = make_status_packet(1, 0x00, p1, 10, s1, sizeof s1);
    const size_t n2 = make_status_packet(2, 0x00, p2, 10, s2, sizeof s2);
    memcpy(combined, s1, n1);
    memcpy(combined + n1, s2, n2);
    uart.arm_reply(combined, n1 + n2, 10);
    dxl2::Transport<FakeUart, FakeClock> proto(uart, clk);
    const uint8_t ids[2] = {1, 2};
    uint8_t out[20] = {};
    bool alert = true;
    CHECK(proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 10, ids, 2, out, 5, &alert));
    CHECK(!alert);
    CHECK(memcmp(out, p1, 10) == 0);
    CHECK(memcmp(out + 10, p2, 10) == 0);
  }

  // 5. dxl2::Transport::sync_read exact count == 32 (max allowed) & sync_write exact 128-byte payload (CARBON-R52-3).
  {
    struct MultiStatusUart {
      uint8_t rx[1024] = {};
      size_t rx_head = 0, rx_tail = 0;
      uint8_t on_tx[1024] = {};
      size_t on_tx_len = 0;
      size_t last_tx_len = 0;
      int available() { return (int)(rx_tail - rx_head); }
      int read() { return rx_head < rx_tail ? rx[rx_head++] : -1; }
      size_t write(const uint8_t *, size_t n) {
        last_tx_len = n;
        if (on_tx_len) {
          memcpy(rx, on_tx, on_tx_len);
          rx_head = 0;
          rx_tail = on_tx_len;
          on_tx_len = 0;
        }
        return n;
      }
      void flush() {}
    };
    FakeClock clk;
    MultiStatusUart uart;
    uint8_t ids32[32], ids33[33];
    for (uint8_t i = 0; i < 32; i++) {
      ids32[i] = (uint8_t)(i + 1);
      ids33[i] = (uint8_t)(i + 1);
      const uint8_t pay[2] = {(uint8_t)(i + 1), (uint8_t)(0x80u + i)};
      uint8_t pkt[20] = {};
      const size_t n = make_status_packet(ids32[i], 0x00, pay, 2, pkt, sizeof pkt);
      memcpy(uart.on_tx + uart.on_tx_len, pkt, n);
      uart.on_tx_len += n;
    }
    ids33[32] = 33;
    dxl2::Transport<MultiStatusUart, FakeClock> proto(uart, clk);
    uint8_t out64[64] = {};
    bool alert = true;
    CHECK(proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 2, ids32, 32, out64, 5, &alert));
    CHECK(!alert);
    for (uint8_t i = 0; i < 32; i++) {
      CHECK(out64[2 * i] == (uint8_t)(i + 1) && out64[2 * i + 1] == (uint8_t)(0x80u + i));
    }
    CHECK(!proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 2, ids33, 33, out64, 5, &alert));

    // sync_write exact 32 * (1 + 3) == 128 bytes succeeds; 32 * (1 + 4) == 160 > 128 fails closed.
    uint8_t data96[96] = {};
    uint8_t data128[128] = {};
    for (size_t i = 0; i < sizeof data96; i++) data96[i] = (uint8_t)(i & 0x7Fu);
    CHECK(proto.sync_write(glove1::ADDR_GOAL_CURRENT, 3, ids32, data96, 32));
    CHECK(uart.last_tx_len == 10 + 4 + 128);
    CHECK(!proto.sync_write(glove1::ADDR_GOAL_CURRENT, 4, ids32, data128, 32));

    // R54 (NEON-R53-5 / CARBON-R53-4, kills DXL_A17 & DXL_A18): sync_write must reject count == 0
    // and data_len == 0 with zero wire bytes transmitted.
    uart.last_tx_len = 0;
    CHECK(!proto.sync_write(glove1::ADDR_GOAL_CURRENT, 2, ids32, data96, 0));
    CHECK(uart.last_tx_len == 0);
    CHECK(!proto.sync_write(glove1::ADDR_GOAL_CURRENT, 0, ids32, data96, 2));
    CHECK(uart.last_tx_len == 0);
    CHECK(!proto.sync_read(glove1::ADDR_PRESENT_CURRENT, 2, ids32, 0, out64, 5, &alert));
    CHECK(uart.last_tx_len == 0);
  }

  // 6. glove1::put_fixed2 exact +/-2.0e7 boundary parity with app/sim.py and app/link.py (NEON-R52-4).
  {
    auto fmt = [](double v, char *out, size_t cap) {
      char *p = out;
      glove1::put_fixed2(p, out + cap - 1, v);
      *p = 0;
    };
    char buf[64];
    fmt(2.0e7, buf, sizeof buf);
    CHECK(!strcmp(buf, "nan"));
    fmt(-2.0e7, buf, sizeof buf);
    CHECK(!strcmp(buf, "nan"));
    fmt(19999999.99, buf, sizeof buf);
    CHECK(!strcmp(buf, "19999999.99"));
    fmt(-19999999.99, buf, sizeof buf);
    CHECK(!strcmp(buf, "-19999999.99"));
    fmt(NAN, buf, sizeof buf);
    CHECK(!strcmp(buf, "nan"));
    fmt(INFINITY, buf, sizeof buf);
    CHECK(!strcmp(buf, "nan"));
    fmt(-INFINITY, buf, sizeof buf);
    CHECK(!strcmp(buf, "nan"));
  }

  // 7. Controller number() exact +/-1.0e6 boundary in T and P commands (NEON-R52-4, OPUS C27).
  {
    Rig r(false);
    CHECK(r.cmd("E"));
    CHECK(!r.cmd("T 1000000 0 0 0 0 0 0 0 0 0 0 0 0"));
    CHECK(!strcmp(reply, "ERR need 13 numbers"));
    CHECK(!r.cmd("P -1000000 0 0 0 0 0 0 0 0 0 0 0 0"));
    CHECK(!strcmp(reply, "ERR need 13 numbers"));
    CHECK(r.cmd("T 999999.99 0 0 0 0 0 0 0 0 0 0 0 0"));
    CHECK(r.cmd("P -999999.99 0 0 0 0 0 0 0 0 0 0 0 0"));
  }

  // 8. Controller::configure() execution mode raising EEPROM Current Limit from worn 155 -> exec 318 (OPUS-R52-2 C10).
  {
    FakeBus bus;
    for (auto &s : bus.servo) {
      s.return_delay = glove1::RETURN_DELAY_2US;
      s.drive = 0;
      s.mode = glove1::MODE_CURRENT;
      s.current_limit = WORN_CURRENT_CAP_MA;  // left behind by a prior worn session
    }
    Controller e(bus, true);
    bus.eeprom_writes = 0;
    CHECK(e.begin(1000));
    CHECK(bus.eeprom_writes == NUM_JOINTS);
    for (const auto &s : bus.servo) CHECK(s.current_limit == EXEC_CURRENT_CAP_MA);
    CHECK(e.handle("E", 1010, reply, sizeof reply));
    CHECK(e.enabled());
    CHECK(bus.eeprom_writes == NUM_JOINTS);  // already 318: E performs 0 extra EEPROM writes
  }
}

int main() {
  test_r53_dxl2_and_controller_boundary_guards();
  test_r38_watchdog_inter_feed_gap_budget();
  test_r25_controller_safety_mutants_and_parser_strictness();
  test_r19_carbon2_handle_enforces_line_length_cap();
  test_r18_carbon3_begin_resets_zero_bus_errors_pd_and_feed_state();
  test_r18_neon1_v_seq_tag_echo_and_rejection();
  test_r17_deep_fold_single_clock_z_integers_bounds_fresh_and_homed();
  test_r17_deep_audit_drain_budget_pump_negative_read_and_limit_guards();
  test_out_of_order_read_dt_clamped_to_zero();
  test_bus_errors_saturates_and_reports_in_q();
  test_dxl2_transport_hardening();
  test_dxl2_skips_echoed_and_non_status_frames();
  test_dxl2_preserves_hw_alert_with_protocol_error();
  test_embedded_nul_bytes_are_rejected();
  test_selective_eeprom_writes_on_mode_change();
  test_slow_enable_does_not_self_timeout();
  test_32bit_unsigned_timestamps_and_bounds();
  test_z_updates_angles_immediately_without_tick();
  test_range_rule_both_limits_negative_sign_position_mode_and_nan();
  test_partial_enable_write_failures_mode_switch_and_wraparound();
  test_reentrant_enable_zeroes_all_currents_before_configure();
  test_partial_sync_read_upstream_hw_alert_releases_on_tick_1();
  test_enable_pose_read_upstream_hw_alert_reports_fault();
  test_failed_read_and_unconfirmed_release_clear_fresh_immediately();
  test_nonblocking_reply_tx_never_stalls_tick_or_corrupts_framing();
  test_overrun_ticks_yield_usb_window_and_preserve_stall_timeout();
  test_reply_tx_poisons_mid_line_drops_for_all_replies();
  test_controller_null_and_zero_capacity_reply_guards();
  test_state_line_surfaces_fresh_flag_on_bus_outage_and_recovery();
  test_late_command_past_link_timeout_cannot_suppress_release();
  test_begin_configures_every_servo();
  test_a_servo_in_hardware_shutdown_blocks_enable();
  test_mid_run_hardware_error_alert_releases_immediately();
  test_a_byte_flood_cannot_starve_the_tick();
  test_enable_reads_the_pose_before_torque_comes_on();
  test_a_missed_read_writes_no_stale_current_and_no_derivative_kick();
  test_a_servo_that_does_not_confirm_blocks_enable();
  test_a_reset_lets_go_of_a_servo_that_missed_its_torque_off();
  test_torque_never_comes_on_before_a_zero_goal();
  test_a_lost_torque_off_is_retried_until_it_lands();
  test_a_servo_deaf_to_its_release_stops_by_its_own_watchdog();
  test_servo_power_may_come_up_after_the_controller();
  test_torque_cap(false);
  test_torque_cap(true);
  test_never_pushes_a_joint_past_its_range();
  test_link_loss_releases_every_joint();
  test_garbage_does_not_keep_the_link_alive();
  test_an_overlong_line_is_dropped_whole();
  test_stop_and_bus_failure_release();
  test_servos_stop_alone_if_the_controller_dies();
  test_position_goals_are_clamped_slewed_and_capped();
  test_home_capture_and_parsing();
  test_configure_safety_order_hw_error_and_wdt_pets();
  printf("%d failures\n", failures);
  return failures ? 1 : 0;
}
