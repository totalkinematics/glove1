# Wiring

One power input, one USB link, one servo bus. Decisions E1 to E4 give the reasons.

```
5 V 10 A supply --2.1 mm jack adapter--[3 A fuse]-- 16 AWG --> power hub (switch) --> 2 servo chains
                                                                     |
PC <------------------ USB A to C ---------------- OpenRB-150 --X3P cable (data, ground)
```

## Power

| Step | What | Check |
|---|---|---|
| W1 | Screw the female 2.1 mm jack adapter onto 16 AWG red and black wire. Splice the inline blade fuse holder into the red wire, within 150 mm of the jack. Fit the 3 A fuse, in both modes: it is the largest that protects the hub's 3 A sockets and the servo cables (decisions E3). | Continuity from the jack's centre pin through the fuse to the red wire's end. |
| W2 | Screw the two wires into the power hub's terminal block: black to the left (−), red to the right (+), as the hub's manual shows. Mount the hub on the forearm cuff with its switch outward. | With the switch on and no servo plugged in: 5.0 V between VDD and GND on a hub socket, centre positive at the jack. |
| W3 | Join the controller to the hub with the 100 mm X3P cable from the hub's box. Take the controller's power-source jumper off, so the board does not feed the bus from USB and the bus does not feed the board. | Hub switch on, USB unplugged: the controller's power LED is off. USB plugged, hub off: 0 V on the hub's VDD. If either fails, cut the middle (VDD) wire of this one cable. |

Run step **W4** below **after** assigning servo IDs/baud (`## Servo bus`), uploading the glove firmware, and capturing `home.json` (`docs/calibration.md` section 1).

Servo power must not pass through the controller: its ports carry 3 A, the bus draws up to 4.36 A at the execution cap.

**The fuse.** It protects the thinnest conductor it feeds: a hub socket's JST EH contact (3 A, rated with 22 AWG wire) and the servo cables, whose gauge ROBOTIS does not publish. Thirteen servos at the worn cap, each with its 17 mA standby, draw 2.24 A, 75 % of the 3 A fuse. At the execution cap they draw 4.36 A, which opens the 3 A fuse within minutes if every servo holds its cap that long: a release, not a hazard, since nothing is worn then. A 7.5 or 10 A fuse would let a shorted servo cable carry the supply's whole current, about 10 A, for seconds to minutes. Per-chain fuses, so that execution mode may run every joint at its cap, are the owner's decision.

**Voltage along a chain.** Each hop of a chain is a 180 mm X3P cable and four JST EH contacts (10 mΩ each new, 20 mΩ aged): about 0.09 Ω there and back at 26 AWG, 0.12 Ω at 28 AWG. The radial chain's seven hops carry from seven servos' current down to one's, 28 servo-currents in all. At the execution cap that drops 0.87 V (26 AWG) to 1.14 V (28 AWG) by G13, the chain's last servo, and the supply lead, fuse, jack and hub about 0.4 V more: G13 sees 3.5 to 3.7 V, at the XL330's lowest operating voltage, and with aged contacts (20 mΩ, 0.04 Ω more a hop) the chain drops 1.25 V (26 AWG) to 1.52 V (28 AWG), leaving G13 3.1 to 3.4 V, under it: execution mode with all seven radial joints at the cap is not safe on aged connectors (Neon re-check 2026-12-02, glove1-hardware-3 F3). Worn, half the current: 4.2 to 4.4 V new, 4.0 to 4.2 V aged (4.02 V at 28 AWG aged). Note also that a 3 A ATO/ATC blade fuse self-heats under sustained execution load (fuse resistance rises from ~31 mΩ cold to ~46 mΩ at 3 A), so linear scaling of `V0 − Vs` from 0.38 A slightly underestimates hot-fuse drop in execution mode. W4 measures it.

## Servo bus

DYNAMIXEL protocol 2.0, TTL half duplex, 1 000 000 baud. Give each servo its id with DYNAMIXEL Wizard before it is fitted, and before the glove's sketch is flashed. The hub has no USB interface (it is made to sit under a U2D2, which the BOM does not buy), so the OpenRB-150 is Wizard's bridge while it runs `usb_to_dynamixel`, its factory sketch and an example in its board package. Hub on, one servo on the hub at a time: scan at 57 600 baud (they ship as id 1), set the id, turn the servo to 2048 counts and switch torque off (assembly step 2.2), then set the baud rate to 1 000 000; nothing else. Unplug it and mark the id on its case. Then flash the glove's sketch (README, Firmware; `firmware.ino` uses `src/dxl2.h` and has zero third-party library dependencies). To replace a servo later, install the `Dynamixel2Arduino` library (required by ROBOTIS's stock `usb_to_dynamixel.ino` example, not by `glove1`'s firmware), upload `usb_to_dynamixel` again, set up the new servo alone, and flash the glove's sketch back. The controller sets the rest itself at every boot and every `E`, writing each only when it reads wrong: Return Delay Time 5 (10 µs, against the factory 500 µs, which alone would fill the 10 ms control tick with 13 servos), Drive Mode 0, current mode and the Current Limit.

The hub has three TTL sockets (the 3-pin J3 to J5; its three 4-pin sockets are RS-485 and stay empty). Socket 1 takes the controller's 100 mm cable. The thirteen servos hang on sockets 2 and 3 in two chains of the 180 mm cables that come with them, each chain starting at the servo nearest the cuff; a servo passes the bus on from its second connector. A socket's JST EH contact carries 3 A: the radial chain, seven servos, draws 2.35 A at the execution cap (1.2 A worn), with each servo's 17 mA standby. If the hub on the cuff does not reach a chain's first servo, about 65 mm behind the back row, use a longer 3-pin JST EH cable for that first hop.

| Chain | Order from the hub | Joint | Id | Servo's place |
|---|---|---|---|---|
| Radial (hub socket 2) | 1 | G03 index_pip | 3 | rack, back row, radial |
| | 2 | G02 index_mcp | 2 | rack, front row, radial |
| | 3 | G01 index_abd | 1 | deck, over the index knuckle |
| | 4 | G10 thumb_yaw | 10 | deck, radial edge (swing servo) |
| | 5 | G11 thumb_shoulder | 11 | on the swing servo's carriage |
| | 6 | G12 thumb_elbow | 12 | on the thumb arm's link 1 |
| | 7 | G13 thumb_ip | 13 | on the thumb saddle |
| Ulnar (hub socket 3) | 1 | G06 middle_pip | 6 | rack, back row, centre |
| | 2 | G05 middle_mcp | 5 | rack, front row, centre |
| | 3 | G04 middle_abd | 4 | deck, over the middle knuckle |
| | 4 | G07 ring_abd | 7 | deck, over the ring knuckle |
| | 5 | G08 ring_mcp | 8 | rack, front row, ulnar |
| | 6 | G09 ring_pip | 9 | rack, back row, ulnar |

Leave a loop of cable at each moving joint of the thumb arm and tie the cables to the links.

## Chain voltage drop check (W4 — after Servo bus setup and firmware upload)

Prerequisite: all 13 servos have their IDs and 1 000 000 baud set (`## Servo bus`), the glove's firmware is flashed on OpenRB-150 (`README.md`, Firmware), every servo is wired on its chain, and `home.json` has been captured (`docs/calibration.md` section 1).

| Step | What | Check |
|---|---|---|
| W4 | Read the wire gauge printed on an X3P cable's jacket and write it into decisions E3. Read the supply's own voltage at the jack's wires with nothing on the hub: `V0`. **After** setting servo IDs/baud (`## Servo bus`), flashing the firmware (`README.md`, Firmware), and capturing `home.json` (`docs/calibration.md` section 1): with the hub on, every servo on its chain, nothing in the glove, and G13's crank blocked away from its `+73 deg` upper limit (near home), run `uv run python -m app.main hold thumb_ip=5000 --seconds 30 --home home.json --port PORT` (the cap clamps it to 155 mA; confirm `hold` prints ~155 mA measured on `thumb_ip` at the end — if G13 sits at or past its `+73 deg` limit, `Controller::limit()` commands 0 mA and the reading is invalid). While holding, read VDD to GND at socket 2 (`Vs`, back-probing its plugged connector with a needle past the hub's switch) and at G13's free connector (`V_G13`); if hop 1 uses a cable longer than 180 mm, also back-probe G03 (`V_G03`). | The cable is 28 AWG or thicker. Let `d = Vs − V_G13`. When all 7 hops use equal 180 mm cables, full-load chain drop scales by **3.1 d** worn and **6.0 d** in execution. Whenever hop 1 (cuff to G03) is longer than 180 mm, split it because hop 1 carries all 7 servos: measure `d1 = Vs − V_G03` (scaled by **4.4** worn / **8.6** execution) and `d27 = V_G03 − V_G13` (scaled by **2.8** worn / **5.5** execution; a 2x longer hop 1 raises the combined multiplier to 3.3 / 6.4). Upstream drop `V0 − Vs` at ~0.38 A scales by ~6x worn (2.24 A) and ~11.6x in execution (4.36 A, plus hot-fuse resistance rise). Worn: projected `V_G13 >= 4.0 V`. Execution: projected `V_G13 >= 3.7 V`, the XL330's lowest operating voltage; if not, execution mode must not drive all seven radial joints at the cap at once (owner's decision). Repeat W4 once connectors have been mated a few dozen times: aged contacts drop more. |

## Controller

| Pin | Use |
|---|---|
| USB-C | The one link to the PC |
| DYNAMIXEL port | To the hub's TTL socket 1: data and ground |
| D2 | Mode jumper: open is worn mode; a jumper wire to GND is execution mode. Read at boot only, five times about 1 ms apart: execution mode needs all five low, so a glitch keeps worn mode. |
| LED | On while torque is enabled |

Build and flash: `README.md`, Firmware.

## Commands

One line per command over USB serial; one line back. Values are in joint order G01 to G13.

| Command | Does | Reply |
|---|---|---|
| `V` | Name, version, servo, mode, cap; optional alphanumeric `V <seq>` (1–64 chars) echoes `<seq>` at the end for host link resync | `OK glove1 0.1.0 XL330-M077-T worn cap_ma=155` (plus ` <seq>` when given) |
| `E` | Set and check every servo's mode, Current Limit and a goal of zero, and that it reports no hardware error (a servo in overload, overheat or voltage shutdown answers `ERR fault` until it is power-cycled), read every angle afresh, then enable torque and read each servo's Torque Enable back. Needed after boot, `X` or a release. `ERR bus` if the angles cannot be read: no torque comes on | state line, with the angles just read |
| `X` | Release: torque off on every joint | `OK` |
| `H` | Heartbeat | state line |
| `T` + 13 x mA | Joint currents. Clamped to the cap | state line |
| `P` + 13 x deg | Position goals, held by the controller. Clamped to the joint limits | state line |
| `Q` | Status | `OK en=1 reason=none mode=worn cap_ma=155 age_ms=3 bus=ok read_us=3130 bus_err=0 homed=1` |
| `L` | Joint limits | `OK index_abd=-16.00:19.00 ...` |
| `Z` | Take the present pose as home (disabled only). `Z` + 13 counts sets it; `Z ?` lists it | `OK 2048 2048 ...` |

The state line is `S <controller ms> <enabled> <fresh> <13 angles, deg from home> <13 measured currents, mA>`. `<fresh>` is `1` when the last tick or `E` read every servo and `0` when the bus was down (the angles are then stale: the recorder skips transient 1–2 missed firmware ticks (`bus_err < 3` in `Q`) without logging frozen angles and aborts once 3 consecutive firmware ticks fail (`bus_err >= 3`, matching `BUS_ERROR_LIMIT`)). Errors answer `ERR ...`. Command lines must be `< 512` bytes (at most 511 non-NUL bytes before `\n`, including any trailing `\r`); a longer line answers `ERR line too long`, runs nothing, and does not refresh the 100 ms link timer. With no accepted command for 100 ms the controller releases every joint (safety S2); release reasons are `boot`, `stop`, `link`, `bus`, `fault`. `bus=down` in `Q` means the same as `<fresh>=0` (hub off, or a released servo has not yet confirmed its torque-off). `homed=1` in `Q` means a valid `Z` home has been loaded since boot (`homed=0` right after boot or reset, when all zeros sit at mid travel 2048). `read_us` is how long the last state read took on the servo bus, in microseconds (0 in the simulator): about 3130 with all 13 servos answering at 1 000 000 baud (`docs/calibration.md` section 4 checks it). If a USB TX stall drops a reply mid-line, the controller terminates the partial frame with a NUL+CR/LF (`\x00\r\n`) poison recovery separator so the host rejects any truncated prefix.
