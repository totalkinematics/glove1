// Non-blocking multi-reply FIFO ring transmitter for USB CDC replies (Council R6, NEON-R6-1).
// Hardware-free: shared by firmware/firmware.ino and the host tests.
//
// In arduino:samd (OpenRB-150), Serial.println() makes two USBDeviceClass::send() calls, each of
// which busy-waits up to TX_TIMEOUT_MS (70 ms) per stalled 64-byte Bulk IN packet while BK1RDY is
// set, and Serial_::availableForWrite() always returns 63 without inspecting BK1RDY. That freezes
// loop() for 70-260 ms, breaching RELEASE_TIME_MS (120 ms, safety S2) and starving 10 ms range
// checks (safety S3). ReplyTx buffers complete CR/LF-terminated replies in a bounded FIFO ring,
// writes at most one chunk (<= MAX_CHUNK = 63 bytes, avoiding multi-packet loops and AutoZLP) per
// pump() call when the sink reports ready, drops stalled replies after STALL_TIMEOUT_MS, and
// latches a poisoned NUL+CR/LF ('\0', '\r', '\n') recovery separator if a line was dropped
// mid-transmission so the host immediately rejects any truncated prefix instead of parsing it.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../config.h"

namespace glove1 {

// Advance the 100 Hz control-tick schedule AFTER controller->tick(now) completes (Council R7, NEON-R7-1).
// Preserves exact CONTROL_PERIOD_MS phase on normal (< 10 ms) ticks; if a tick overruns (e.g. servo hub off,
// >= 2 unconfirmed off_ servos, or a slow E command), yields a full CONTROL_PERIOD_MS window from after_tick_ms
// so loop() never re-enters tick() back-to-back and starving USB CDC RX/TX (ReplyTx::pump).
inline uint32_t advance_tick_deadline(uint32_t next_tick_ms, uint32_t after_tick_ms) {
  next_tick_ms += CONTROL_PERIOD_MS;
  if ((int32_t)(after_tick_ms - next_tick_ms) >= 0) next_tick_ms = after_tick_ms + CONTROL_PERIOD_MS;
  return next_tick_ms;
}

// Run one due control tick and re-anchor next_tick_ms using a fresh post-tick clock read (OPUS-R8-3).
// Shared directly between firmware/firmware.ino and tests/firmware_host_test.cpp so the sketch's
// overrun-scheduling order cannot drift from the host regression tests.
template <typename NowFn, typename TickFn>
inline bool run_due_tick(uint32_t& next_tick_ms, NowFn now_fn, TickFn tick_fn) {
  const uint32_t now = now_fn();
  if ((int32_t)(now - next_tick_ms) < 0) return false;
  tick_fn(now);
  next_tick_ms = advance_tick_deadline(next_tick_ms, now_fn());
  return true;
}

class ReplyTx {
 public:
  // Long enough to tolerate brief host USB jitter, short enough to clear stalled backlogs well
  // inside LINK_TIMEOUT_MS (100 ms) and RELEASE_TIME_MS (120 ms).
  static const uint32_t STALL_TIMEOUT_MS = 60;
  // Matches firmware.ino's 512-byte reply buffer (511 chars + NUL).
  static const size_t MAX_REPLY_LEN = 511;
  // Strictly < EPX_SIZE (64) so arduino:samd USBDeviceClass::send() completes in one Bank 1 load
  // without looping for a second packet or enabling AutoZLP.
  static const size_t MAX_CHUNK = 63;
  // Power-of-2 ring (fast bitwise wrap on Cortex-M0+ without hardware divide); holds >= 3 maximal
  // 511-byte replies (~6.25% of SAMD21G18's 32 KB SRAM).
  static const size_t CAPACITY = 2048;
  // Poison + CR/LF recovery separator ('\0', '\r', '\n') emitted when a reply is dropped mid-line
  // (CARBON-R8-1): NUL never occurs in valid ASCII replies, so the host rejects any truncated prefix.
  static const uint8_t ABORT_SEP_LEN = 3;
  static_assert(CAPACITY >= 2 * (MAX_REPLY_LEN + 2) + 2, "ReplyTx ring must hold at least 2 full replies");
  static_assert((CAPACITY & (CAPACITY - 1)) == 0, "ReplyTx CAPACITY must be a power of 2");

  ReplyTx() : head_(0), count_(0), last_progress_ms_(0), dropped_(0), mid_line_(false), sep_pending_(0) {}

  bool pending() const { return count_ > 0; }
  uint8_t sep_pending() const { return sep_pending_; }
  uint32_t dropped() const { return dropped_; }

  // Queue one reply line (without trailing CR/LF) in FIFO order. If the ring lacks space, whole
  // oldest queued lines are dropped first so newer replies (such as OK to X) are never lost behind
  // a stalled backlog; if a dropped line was already partially on the wire, a poisoned NUL+CR/LF
  // recovery separator ('\0', '\r', '\n') is latched to poison and terminate it before the next line.
  // Note: SAMD21's USB peripheral autonomously serves host Bulk IN tokens and clears BK1RDY while
  // the CPU is busy inside tick() or E, so healthy hosts always make progress on the next pump()
  // without artificially crediting CPU time (which would defeat STALL_TIMEOUT_MS on overrun ticks).
  void send_line(const char *s, uint32_t now_ms) {
    size_t n = s ? strlen(s) : 0;
    if (n > MAX_REPLY_LEN) n = MAX_REPLY_LEN;
    const size_t need = n + 2;  // payload + "\r\n"

    while (CAPACITY - count_ < need) {
      drop_oldest_line();
    }
    if (count_ == 0) {
      last_progress_ms_ = now_ms;
    }
    for (size_t i = 0; i < n; ++i) {
      const char c = s[i];
      push_byte((c == '\r' || c == '\n') ? ' ' : c);
    }
    push_byte('\r');
    push_byte('\n');
  }

  // Write at most ONE non-blocking chunk (<= MAX_CHUNK bytes) per call when sink.availableForWrite() > 0.
  // Because SAMD21 CDC flushes Bank 1 on every Serial.write(), issuing at most one write per pass
  // guarantees a second write can never hit BK1RDY == 1 and enter USBCore.cpp's 70 ms wait loop.
  // Opportunistically drains any pending poisoned NUL+CR/LF recovery separator as soon as TX space
  // opens. Drops queued replies if no byte has been accepted for STALL_TIMEOUT_MS.
  template <class Sink>
  void pump(Sink &sink, uint32_t now_ms) {
    if (sep_pending_ == 0 && count_ == 0) return;

    const int avail = sink.availableForWrite();
    bool made_progress = false;

    if (avail > 0) {
      if (sep_pending_ > 0) {
        static const uint8_t SEP[ABORT_SEP_LEN] = {'\0', '\r', '\n'};
        const size_t offset = ABORT_SEP_LEN - sep_pending_;
        size_t chunk = (size_t)sep_pending_;
        if ((size_t)avail < chunk) chunk = (size_t)avail;
        if (MAX_CHUNK < chunk) chunk = MAX_CHUNK;
        const size_t wrote = sink.write(SEP + offset, chunk);
        if (wrote > 0 && wrote <= chunk) {
          sep_pending_ = (uint8_t)(sep_pending_ - wrote);
          if (sep_pending_ == 0) mid_line_ = false;
          last_progress_ms_ = now_ms;
          made_progress = true;
        }
      } else if (count_ > 0) {
        const size_t contig = CAPACITY - head_;
        size_t chunk = count_ < contig ? count_ : contig;
        if ((size_t)avail < chunk) chunk = (size_t)avail;
        if (MAX_CHUNK < chunk) chunk = MAX_CHUNK;
        const size_t wrote = sink.write(reinterpret_cast<const uint8_t *>(buf_ + head_), chunk);
        if (wrote > 0 && wrote <= chunk) {
          mid_line_ = (buf_[head_ + wrote - 1] != '\n');
          head_ = (head_ + wrote) & (CAPACITY - 1);
          count_ -= wrote;
          last_progress_ms_ = now_ms;
          made_progress = true;
        }
      }
    }

    if (!made_progress && count_ > 0 && (uint32_t)(now_ms - last_progress_ms_) >= STALL_TIMEOUT_MS) {
      while (count_ > 0) {
        drop_oldest_line();
      }
    }
  }

 private:
  void push_byte(char c) {
    buf_[(head_ + count_) & (CAPACITY - 1)] = c;
    ++count_;
  }

  void drop_oldest_line() {
    if (count_ == 0) return;
    if (mid_line_ && sep_pending_ == 0) sep_pending_ = ABORT_SEP_LEN;
    while (count_ > 0) {
      const char c = buf_[head_];
      head_ = (head_ + 1) & (CAPACITY - 1);
      --count_;
      if (c == '\n') break;
    }
    ++dropped_;
  }

  char buf_[CAPACITY];
  size_t head_;
  size_t count_;
  uint32_t last_progress_ms_;
  uint32_t dropped_;
  bool mid_line_;
  uint8_t sep_pending_;
};

}  // namespace glove1
