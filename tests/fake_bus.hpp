// Thirteen pretend XL330 servos on a bus, for the host tests. Register level, with the rules of the real
// control table that the safety checks lean on: EEPROM writes need torque off, a Goal Current over the
// Current Limit is refused, and a servo whose Bus Watchdog runs out stops driving until it is cleared.
// The plant is still: a servo holds its position, and reports the current it is driving.
#pragma once

#include <stdlib.h>

#include "../firmware/src/controller.h"

struct FakeServo {
  uint32_t mode = 3, current_limit = 1750, torque = 0, watchdog = 0;  // as shipped: position mode
  int32_t position = glove1::HOME_COUNTS;
  int16_t goal = 0;
  uint32_t quiet_ms = 0;  // since the last instruction
  bool tripped = false;
  bool driving() const { return torque && !tripped; }
};

struct FakeBus : glove1::Bus {
  FakeServo servo[NUM_JOINTS];
  int dead = -1;           // index of a servo that never answers
  int fail_frames = 0;     // the next read_state / write_currents calls fail
  int max_goal = 0;        // largest |Goal Current| the controller ever asked for
  int refused = 0;         // Goal Current writes a servo refused (over its Current Limit)
  int frames = 0;

  int find(uint8_t id) const {
    for (int j = 0; j < NUM_JOINTS; j++)
      if (JOINTS[j].id == id) return j == dead ? -1 : j;
    return -1;
  }
  void advance(uint32_t ms) {
    for (auto &s : servo) {
      s.quiet_ms += ms;
      if (s.watchdog && s.quiet_ms > s.watchdog * 20) s.tripped = true;
    }
  }
  void goal(FakeServo &s, int ma) {
    if (abs(ma) > max_goal) max_goal = abs(ma);
    if ((uint32_t)abs(ma) > s.current_limit) {
      refused++;
      return;
    }
    s.goal = (int16_t)ma;
  }
  bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t) override {
    const int j = find(id);
    if (j < 0) return false;
    FakeServo &s = servo[j];
    s.quiet_ms = 0;
    switch (addr) {
      case glove1::ADDR_TORQUE_ENABLE: s.torque = value; if (!value) s.goal = 0; return true;
      case glove1::ADDR_OPERATING_MODE: if (s.torque) return false; s.mode = value; return true;
      case glove1::ADDR_CURRENT_LIMIT: if (s.torque) return false; s.current_limit = value; return true;
      case glove1::ADDR_BUS_WATCHDOG: s.watchdog = value; if (!value) s.tripped = false; return true;
      case glove1::ADDR_GOAL_CURRENT: goal(s, (int16_t)value); return true;
    }
    return false;
  }
  bool read(uint8_t id, uint16_t addr, uint8_t, uint32_t &value) override {
    const int j = find(id);
    if (j < 0) return false;
    FakeServo &s = servo[j];
    s.quiet_ms = 0;
    switch (addr) {
      case glove1::ADDR_OPERATING_MODE: value = s.mode; return true;
      case glove1::ADDR_CURRENT_LIMIT: value = s.current_limit; return true;
      case glove1::ADDR_PRESENT_POSITION: value = (uint32_t)s.position; return true;
    }
    return false;
  }
  bool frame() {
    frames++;
    if (fail_frames > 0) {
      fail_frames--;
      return false;
    }
    for (auto &s : servo) s.quiet_ms = 0;
    return dead < 0;
  }
  bool read_state(int32_t *position, int16_t *current_ma) override {
    if (!frame()) return false;
    for (int j = 0; j < NUM_JOINTS; j++) {
      position[j] = servo[j].position;
      current_ma[j] = servo[j].driving() ? servo[j].goal : 0;
    }
    return true;
  }
  bool write_currents(const int16_t *current_ma) override {
    if (!frame()) return false;
    for (int j = 0; j < NUM_JOINTS; j++) goal(servo[j], current_ma[j]);
    return true;
  }
};
