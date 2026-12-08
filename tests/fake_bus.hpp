// Thirteen pretend XL330 servos on a bus, for the host tests. Register level, with the rules of the real
// control table that the safety checks lean on: EEPROM writes need torque off, a change of mode sets Goal
// Current to the Current Limit, torque off leaves Goal Current as it was, a Goal Current over the Current Limit
// is refused, and a servo whose Bus Watchdog runs out stops driving, with its goals read-only, until it is cleared.
// The plant is still: a servo holds its position, and reports the current it is driving.
#pragma once

#include <stdlib.h>

#include "../firmware/src/controller.h"

struct FakeServo {
  uint32_t drive = 0, mode = 3, current_limit = 1750, torque = 0, watchdog = 0;  // as shipped: position mode
  uint32_t return_delay = 250;                                                   // as shipped: 500 us
  uint32_t hw_error = 0;  // Hardware Error Status: a servo in shutdown acknowledges Torque Enable 1 and stays off
  int32_t position = glove1::HOME_COUNTS;
  int16_t goal = 0;
  uint32_t quiet_ms = 0;  // since the last instruction
  bool tripped = false;
  bool driving() const { return torque && !tripped; }
};

struct FakeBus : glove1::Bus {
  FakeServo servo[NUM_JOINTS];
  int dead = -1;           // index of a servo that never answers
  bool power = true;       // false: the hub is switched off, nothing answers
  int deaf = -1;           // index of a servo that loses the next deaf_writes writes addressed to it
  int deaf_writes = 0;
  int eeprom_writes = 0;
  int fail_frames = 0;     // the next read_state / write_currents calls fail
  int fail_reads = 0;      // the next read_state calls fail; writes still land
  int fail_writes = 0;     // the next write_currents calls fail; read_state still succeeds
  int fail_enable_at = -1; // index of a servo whose TORQUE_ENABLE=1 write fails during E
  int max_goal = 0;        // largest |Goal Current| the controller ever asked for
  int refused = 0;         // Goal Current writes a servo refused (over its Current Limit)
  int frames = 0;
  bool hw_alert_ = false;
  uint32_t *live_clock_ms = nullptr;  // optional simulated live clock advanced during bus ops
  uint32_t write_delay_ms = 0;
  uint32_t now_ms_step = 0;           // optional per-call clock tick to test mid-handle() millis() ticks (DEEP-G1-M02)
  mutable int now_ms_calls = 0;
  int watchdog_pets = 0;

  uint32_t now_ms(uint32_t fallback_ms) const override {
    now_ms_calls++;
    if (live_clock_ms) {
      const uint32_t t = *live_clock_ms;
      *live_clock_ms += now_ms_step;
      return t;
    }
    return fallback_ms;
  }
  void pet_watchdog() override { watchdog_pets++; }

  int find(uint8_t id) const {
    for (int j = 0; j < NUM_JOINTS; j++)
      if (JOINTS[j].id == id) return j == dead || !power ? -1 : j;
    return -1;
  }
  void advance(uint32_t ms) {
    for (auto &s : servo) {
      s.quiet_ms += ms;
      if (s.torque && s.watchdog && s.quiet_ms > s.watchdog * 20) s.tripped = true;
    }
  }
  bool goal(FakeServo &s, int ma) {
    if (abs(ma) > max_goal) max_goal = abs(ma);
    if ((uint32_t)abs(ma) > s.current_limit) {
      refused++;
      return false;
    }
    if (s.tripped) return false;
    s.goal = (int16_t)ma;
    return true;
  }
  bool write(uint8_t id, uint16_t addr, uint32_t value, uint8_t) override {
    if (live_clock_ms && write_delay_ms) *live_clock_ms += write_delay_ms;
    const int j = find(id);
    if (j < 0) return false;
    if (j == deaf && deaf_writes > 0) {
      deaf_writes--;
      return false;
    }
    FakeServo &s = servo[j];
    s.quiet_ms = 0;
    switch (addr) {
      case glove1::ADDR_TORQUE_ENABLE:
        if (value == 1 && j == fail_enable_at) return false;
        if (!(value && s.hw_error)) s.torque = value;
        return true;
      case glove1::ADDR_RETURN_DELAY_TIME:
        if (s.torque) return false;
        eeprom_writes++;
        s.return_delay = value;
        return true;
      case glove1::ADDR_DRIVE_MODE:
        if (s.torque) return false;
        eeprom_writes++;
        s.drive = value;
        return true;
      case glove1::ADDR_OPERATING_MODE:
        if (s.torque) return false;
        eeprom_writes++;
        s.mode = value;
        s.goal = (int16_t)s.current_limit;
        return true;
      case glove1::ADDR_CURRENT_LIMIT:
        if (s.torque) return false;
        eeprom_writes++;
        s.current_limit = value;
        return true;
      case glove1::ADDR_BUS_WATCHDOG: s.watchdog = value; if (!value) s.tripped = false; return true;
      case glove1::ADDR_GOAL_CURRENT: return goal(s, (int16_t)value);
    }
    return false;
  }
  bool read(uint8_t id, uint16_t addr, uint8_t, uint32_t &value) override {
    const int j = find(id);
    if (j < 0) return false;
    FakeServo &s = servo[j];
    s.quiet_ms = 0;
    switch (addr) {
      case glove1::ADDR_RETURN_DELAY_TIME: value = s.return_delay; return true;
      case glove1::ADDR_TORQUE_ENABLE: value = s.torque; return true;
      case glove1::ADDR_HARDWARE_ERROR_STATUS: value = s.hw_error; return true;
      case glove1::ADDR_DRIVE_MODE: value = s.drive; return true;
      case glove1::ADDR_OPERATING_MODE: value = s.mode; return true;
      case glove1::ADDR_CURRENT_LIMIT: value = s.current_limit; return true;
      case glove1::ADDR_GOAL_CURRENT: value = (uint16_t)s.goal; return true;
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
    if (!power) return false;
    for (auto &s : servo) s.quiet_ms = 0;
    return dead < 0;
  }
  bool hw_alert() const override { return hw_alert_; }
  bool read_state(int32_t *position, int16_t *current_ma) override {
    hw_alert_ = false;
    if (fail_reads > 0) {
      fail_reads--;
      frames++;
      return false;
    }
    const bool had_fail_frame = fail_frames > 0;
    if (!frame()) {
      // Upstream servos 0..dead-1 answered before servo `dead` timed out in the Sync Read frame.
      if (!had_fail_frame && power && dead > 0) {
        for (int j = 0; j < dead && j < NUM_JOINTS; j++) {
          if (servo[j].hw_error != 0) hw_alert_ = true;
        }
      }
      return false;
    }
    for (int j = 0; j < NUM_JOINTS; j++) {
      if (servo[j].hw_error != 0) hw_alert_ = true;
      position[j] = servo[j].position;
      current_ma[j] = servo[j].driving() ? servo[j].goal : 0;
    }
    return true;
  }
  bool write_currents(const int16_t *current_ma) override {
    if (fail_writes > 0) {
      fail_writes--;
      frames++;
      return false;
    }
    const bool had_fail_frame = fail_frames > 0;
    if (!frame()) {
      // Broadcast Sync Write has no reply: if power is on and only one servo is dead, live servos still receive it.
      if (!had_fail_frame && power && dead >= 0) {
        for (int j = 0; j < NUM_JOINTS; j++)
          if (j != dead) goal(servo[j], current_ma[j]);
      }
      return false;
    }
    for (int j = 0; j < NUM_JOINTS; j++) goal(servo[j], current_ma[j]);
    return true;
  }
};
