// Self-contained DYNAMIXEL Protocol 2.0 transport (half-duplex TTL).
//
// Replaces Dynamixel2Arduino 0.8.1's Master/protocol parser (Audit 2026-12-07, GLOVE1-FWA-1, GLOVE1-FWA-11):
//   - Zero static/retained parser state: a mid-packet timeout can never wedge the next write/read.
//   - Drains stale RX bytes before every transaction, and waits for half-duplex bus idle after an
//     aborted Sync Read before transmitting (preventing collisions with in-flight status packets).
//   - Explicitly verifies responder ID, Status Packet instruction (0x55), unstuffed parameter length,
//     CRC-16, and protocol error bits (0x7F), while exposing bit 7 (0x80, Hardware Error Alert).
//   - Supports per-transaction timeouts (e.g. longer timeout for XL330 EEPROM writes < addr 64).
#pragma once

#include <stdint.h>

namespace dxl2 {

enum : uint8_t {
  INST_READ = 0x02,
  INST_WRITE = 0x03,
  INST_STATUS = 0x55,
  INST_SYNC_READ = 0x82,
  INST_SYNC_WRITE = 0x83,
  BROADCAST_ID = 0xFE,
  ERR_ALERT_BIT = 0x80,
  ERR_PROTO_MASK = 0x7F,
};

// Half-duplex bus-idle guard after an aborted Sync Read: wait until RX is silent for BUS_IDLE_US
// (bounded by BUS_DRAIN_MAX_US, covering up to 12 remaining stuffed status packets at 1 Mbps).
const uint32_t BUS_IDLE_US = 300;
const uint32_t BUS_DRAIN_MAX_US = 5000;
// Bounded RX byte budget per rx_status() call so a continuous garbage/echo stream can never hang past timeout.
const uint32_t MAX_RX_SCAN_BYTES = 1024;

// DYNAMIXEL Protocol 2.0 CRC-16 (polynomial 0x8005, MSB-first, init 0x0000).
inline uint16_t crc16_update(uint16_t crc, uint8_t b) {
  crc ^= (uint16_t)b << 8;
  for (int i = 0; i < 8; i++) {
    crc = (crc & 0x8000u) ? (uint16_t)((crc << 1) ^ 0x8005u) : (uint16_t)(crc << 1);
  }
  return crc;
}

// Build a Protocol 2.0 instruction packet with byte stuffing (FF FF FD -> FF FF FD FD).
// Returns total packet length in bytes, or 0 if `cap` is too small.
inline uint32_t build_packet(uint8_t id, uint8_t inst, const uint8_t *params, uint32_t param_len, uint8_t *out,
                             uint32_t cap) {
  if (cap < 10u) return 0;
  out[0] = 0xFF;
  out[1] = 0xFF;
  out[2] = 0xFD;
  out[3] = 0x00;
  out[4] = id;
  out[7] = inst;
  uint32_t n = 8;
  uint8_t prev2 = 0, prev1 = inst;
  for (uint32_t i = 0; i < param_len; i++) {
    if (n + 3u > cap) return 0;
    const uint8_t b = params[i];
    out[n++] = b;
    if (prev2 == 0xFF && prev1 == 0xFF && b == 0xFD) {
      if (n + 3u > cap) return 0;
      out[n++] = 0xFD;
      prev2 = 0xFD;
      prev1 = 0xFD;
    } else {
      prev2 = prev1;
      prev1 = b;
    }
  }
  const uint16_t field_len = (uint16_t)((n - 7u) + 2u);  // inst(1) + stuffed_params + crc(2)
  out[5] = (uint8_t)(field_len & 0xFFu);
  out[6] = (uint8_t)(field_len >> 8);
  uint16_t crc = 0;
  for (uint32_t i = 0; i < n; i++) crc = crc16_update(crc, out[i]);
  out[n++] = (uint8_t)(crc & 0xFFu);
  out[n++] = (uint8_t)(crc >> 8);
  return n;
}

template <class Port, class Clock>
class Transport {
 public:
  Transport(Port &port, Clock &clock) : port_(port), clock_(clock), need_idle_wait_(false) {}

  // Drain stale RX bytes; if a prior transaction aborted mid-stream (e.g. partial Sync Read),
  // wait for the half-duplex TTL bus to fall quiet before transmitting.
  void prepare_bus() {
    if (need_idle_wait_) {
      const uint32_t t0 = clock_.micros();
      uint32_t last_rx = t0;
      while ((uint32_t)(clock_.micros() - t0) < BUS_DRAIN_MAX_US) {
        if (port_.available() > 0) {
          while (port_.available() > 0) (void)port_.read();
          last_rx = clock_.micros();
        } else if ((uint32_t)(clock_.micros() - last_rx) >= BUS_IDLE_US) {
          break;
        }
      }
      need_idle_wait_ = false;
    }
    while (port_.available() > 0) (void)port_.read();
  }

  // Receive and validate one Status Packet from `expected_id` carrying exactly `expected_len`
  // unstuffed parameter bytes. Skips leading noise and echoed/non-status frames (inst != 0x55) within
  // the deadline and MAX_RX_SCAN_BYTES budget. Rejects wrong ID, bad CRC, protocol errors (err & 0x7F != 0),
  // or wrong payload length. Writes the status error byte (including bit 0x80 Hardware Error Alert) into
  // `*err_out` if non-null. Zero retained state across calls.
  bool rx_status(uint8_t expected_id, uint8_t *out_buf, uint32_t expected_len, uint32_t timeout_us,
                 uint8_t *err_out = nullptr) {
    if (err_out) *err_out = 0;
    enum State { H0, H1, H2, H3, ID, LEN_L, LEN_H, INST, SKIP, ERR, PARAM, CRC_L, CRC_H };
    State st = H0;
    uint16_t crc = 0, pkt_len = 0, raw_rem = 0, skip_rem = 0, rx_crc = 0;
    uint8_t rx_id = 0, rx_inst = 0, rx_err = 0;
    uint8_t prev2 = 0, prev1 = 0;
    bool expect_stuff = false;
    uint32_t out_len = 0;
    uint32_t bytes_read = 0;

    const uint32_t t0 = clock_.micros();
    while ((uint32_t)(clock_.micros() - t0) < timeout_us) {
      if (port_.available() <= 0) continue;
      const int c = port_.read();
      if (c < 0) continue;
      if (++bytes_read > MAX_RX_SCAN_BYTES) {
        need_idle_wait_ = true;
        return false;
      }
      const uint8_t b = (uint8_t)c;

      switch (st) {
        case H0:
          if (b == 0xFF) st = H1;
          break;
        case H1:
          st = (b == 0xFF) ? H2 : H0;
          break;
        case H2:
          if (b == 0xFD) st = H3;
          else if (b != 0xFF) st = H0;
          break;
        case H3:
          if (b == 0x00) {
            crc = 0;
            crc = crc16_update(crc, 0xFF);
            crc = crc16_update(crc, 0xFF);
            crc = crc16_update(crc, 0xFD);
            crc = crc16_update(crc, 0x00);
            st = ID;
          } else {
            st = (b == 0xFF) ? H1 : H0;
          }
          break;
        case ID:
          rx_id = b;
          crc = crc16_update(crc, b);
          st = LEN_L;
          break;
        case LEN_L:
          pkt_len = b;
          crc = crc16_update(crc, b);
          st = LEN_H;
          break;
        case LEN_H:
          pkt_len |= (uint16_t)b << 8;
          crc = crc16_update(crc, b);
          if (pkt_len < 3 || pkt_len > 256) {
            need_idle_wait_ = true;
            return false;
          }
          st = INST;
          break;
        case INST:
          rx_inst = b;
          crc = crc16_update(crc, b);
          if (rx_inst != INST_STATUS) {
            // Skip echoed TX or foreign instruction frames by wire length (params + stuffing + 2-byte CRC)
            // so FF FF FD 00 inside a skipped frame cannot form a false header (OPUS-R5-3).
            skip_rem = (uint16_t)(pkt_len - 1);
            st = SKIP;
            break;
          }
          if (pkt_len < 4) {
            need_idle_wait_ = true;
            return false;
          }
          raw_rem = (uint16_t)(pkt_len - 4);
          st = ERR;
          break;
        case SKIP:
          if (--skip_rem == 0) st = H0;
          break;
        case ERR:
          rx_err = b;
          crc = crc16_update(crc, b);
          prev2 = rx_inst;
          prev1 = rx_err;
          expect_stuff = false;
          out_len = 0;
          st = (raw_rem == 0) ? CRC_L : PARAM;
          break;
        case PARAM:
          crc = crc16_update(crc, b);
          raw_rem--;
          if (expect_stuff) {
            if (b != 0xFD) {
              need_idle_wait_ = true;
              return false;
            }
            expect_stuff = false;
            prev2 = 0;
            prev1 = 0;
          } else {
            if (!out_buf || out_len >= expected_len) {
              need_idle_wait_ = true;
              return false;
            }
            out_buf[out_len++] = b;
            expect_stuff = (prev2 == 0xFF && prev1 == 0xFF && b == 0xFD);
            prev2 = prev1;
            prev1 = b;
          }
          if (raw_rem == 0) st = CRC_L;
          break;
        case CRC_L:
          rx_crc = b;
          st = CRC_H;
          break;
        case CRC_H:
          rx_crc |= (uint16_t)b << 8;
          if (expect_stuff || rx_crc != crc || rx_id != expected_id) {
            need_idle_wait_ = true;
            return false;
          }
          // CRC and responder ID are verified: record rx_err (including bit 0x80 Hardware Error Alert)
          // BEFORE rejecting on protocol error or payload-length mismatch (OPUS-R5-4).
          if (err_out) *err_out = rx_err;
          if (out_len != expected_len || (rx_err & ERR_PROTO_MASK) != 0) {
            need_idle_wait_ = true;
            return false;
          }
          return true;
      }
    }
    need_idle_wait_ = true;  // wait for half-duplex bus idle even after H0 timeout (late status arrival guard)
    return false;
  }

  bool write_reg(uint8_t id, uint16_t addr, uint32_t value, uint8_t size, uint32_t timeout_ms,
                 uint8_t *err_out = nullptr) {
    if (err_out) *err_out = 0;
    if (size == 0 || size > 4) return false;
    uint8_t params[6];
    params[0] = (uint8_t)(addr & 0xFFu);
    params[1] = (uint8_t)(addr >> 8);
    for (uint8_t i = 0; i < size; i++) params[2 + i] = (uint8_t)((value >> (8 * i)) & 0xFFu);
    uint8_t tx[24];
    const uint32_t n = build_packet(id, INST_WRITE, params, (uint32_t)(2u + size), tx, (uint32_t)sizeof tx);
    if (!n) return false;
    prepare_bus();
    port_.write(tx, n);
    port_.flush();
    return rx_status(id, nullptr, 0, timeout_ms * 1000u, err_out);
  }

  bool read_reg(uint8_t id, uint16_t addr, uint8_t size, uint32_t &value, uint32_t timeout_ms,
                uint8_t *err_out = nullptr) {
    value = 0;
    if (err_out) *err_out = 0;
    if (size == 0 || size > 4) return false;
    uint8_t params[4] = {
        (uint8_t)(addr & 0xFFu),
        (uint8_t)(addr >> 8),
        size,
        0,
    };
    uint8_t tx[20];
    const uint32_t n = build_packet(id, INST_READ, params, (uint32_t)sizeof params, tx, (uint32_t)sizeof tx);
    if (!n) return false;
    prepare_bus();
    port_.write(tx, n);
    port_.flush();
    uint8_t raw[4] = {};
    if (!rx_status(id, raw, size, timeout_ms * 1000u, err_out)) return false;
    uint32_t v = 0;
    for (uint8_t i = 0; i < size; i++) v |= ((uint32_t)raw[i]) << (8 * i);
    value = v;
    return true;
  }

  // Sync Read `block_len` bytes starting at `addr` from `count` servos in `ids[0..count-1]`.
  // Stores each servo's `block_len` bytes at `out + j * block_len`. Sets `*any_hw_alert = true`
  // if any servo's status packet had Hardware Error Alert (0x80) set.
  bool sync_read(uint16_t addr, uint16_t block_len, const uint8_t *ids, uint8_t count, uint8_t *out,
                 uint32_t per_packet_timeout_ms, bool *any_hw_alert) {
    if (any_hw_alert) *any_hw_alert = false;
    if (count == 0 || count > 32) return false;
    uint8_t params[4 + 32];
    params[0] = (uint8_t)(addr & 0xFFu);
    params[1] = (uint8_t)(addr >> 8);
    params[2] = (uint8_t)(block_len & 0xFFu);
    params[3] = (uint8_t)(block_len >> 8);
    for (uint8_t j = 0; j < count; j++) params[4 + j] = ids[j];
    uint8_t tx[64];
    const uint32_t n = build_packet(BROADCAST_ID, INST_SYNC_READ, params, (uint32_t)(4u + count), tx, (uint32_t)sizeof tx);
    if (!n) return false;
    prepare_bus();
    port_.write(tx, n);
    port_.flush();
    bool alert = false;
    for (uint8_t j = 0; j < count; j++) {
      uint8_t err = 0;
      const bool ok = rx_status(ids[j], out + (uint32_t)j * block_len, block_len, per_packet_timeout_ms * 1000u, &err);
      if ((err & ERR_ALERT_BIT) != 0) alert = true;
      if (!ok) {
        need_idle_wait_ = true;  // remaining servos in the ID list may still be transmitting
        if (any_hw_alert) *any_hw_alert = alert;  // preserve 0x80 HW alert across failed/partial Sync Read (OPUS-R5-4)
        return false;
      }
    }
    if (any_hw_alert) *any_hw_alert = alert;
    return true;
  }

  // Sync Write `data_len` bytes starting at `addr` to `count` servos (`ids[j]`, `data + j * data_len`).
  bool sync_write(uint16_t addr, uint16_t data_len, const uint8_t *ids, const uint8_t *data, uint8_t count) {
    if (count == 0 || data_len == 0 || (uint32_t)count * (1u + data_len) > 128u) return false;
    uint8_t params[4 + 128];
    params[0] = (uint8_t)(addr & 0xFFu);
    params[1] = (uint8_t)(addr >> 8);
    params[2] = (uint8_t)(data_len & 0xFFu);
    params[3] = (uint8_t)(data_len >> 8);
    uint32_t p = 4;
    for (uint8_t j = 0; j < count; j++) {
      params[p++] = ids[j];
      for (uint16_t k = 0; k < data_len; k++) params[p++] = data[(uint32_t)j * data_len + k];
    }
    uint8_t tx[200];
    const uint32_t n = build_packet(BROADCAST_ID, INST_SYNC_WRITE, params, p, tx, (uint32_t)sizeof tx);
    if (!n) return false;
    prepare_bus();
    port_.write(tx, n);
    port_.flush();
    return true;
  }

  bool idle_wait_pending() const { return need_idle_wait_; }

 private:
  Port &port_;
  Clock &clock_;
  bool need_idle_wait_;
};

}  // namespace dxl2
