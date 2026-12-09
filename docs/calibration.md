# Calibration

Three things are set: the mechanism's home, the hand size, and the checks that the safety rules are alive. The controller stores nothing; the host keeps the home counts in a file and sends them at start.

## 1. Home (once, and after any crank or rod is moved)

Home is the pose in which every servo angle is zero: the medium hand's fingers straight and together, thumb at opposition 30, splay 20, MCP 10, IP 10 deg (decisions K3).

1. Nothing in the glove, hub switched on, no jumper on D2.
2. Home is taken one arm at a time, so one person can hold it. Hold one finger arm's ball at its home position with the dimensions of `docs/assembly.md` step 5, or the thumb arm's ball 63.9 mm radial of the middle knuckle line, 39.3 mm below the top of the plate and 63.3 mm behind its front edge. A printed gauge for this is not designed yet; use calipers.
3. Run `uv run python -m app.main home --arm index --home home.json --port PORT` (then `middle`, `ring`, `thumb`). The app takes that arm's present counts as its home, keeps the other arms' home from `home.json` (mid travel if there is no file yet), sends all 13 to the controller and writes them back. Without `--arm` it takes all 13 at once.
4. The controller refuses a home more than 50 deg (569 counts) from mid travel on any joint. If it does, that part went on its horn more than 45 deg from where Wizard left the servo: refit it one hole position nearer (assembly step 2.2).

Pass `--home home.json` to every later command, except where a check below says otherwise.

## 2. Hand size

Choose `--size M` or `--size L`: the hand model that turns servo angles into the wearer's joint angles. A hand between the two starts with the nearer model — or `--size L` if a tight fist pushes any finger past the size-M reach ceiling (up to 3.0 mm of distal finger-PIP model overshoot is tolerated without aborting; see step 3.4, `README.md` Known limits, and decisions A5).

## 3. Fit check (each wearer, joints released)

1. Hub switched on, so that the servos can report their angles, and the joints released: `info` never enables torque, so every joint is free. Wear the glove. Run `uv run python -m app.main info --home home.json --size M --port PORT`: it prints the wearer's 13 joint angles as the glove reads them, or says that the servo bus does not answer. Run it at each pose below.
2. Close each finger slowly from flat, then spread it: its MCP and PIP readings must rise as it closes, and its abduction must rise as it moves towards the thumb. A reading that moves the other way means that servo counts against its sign in `cad/parameters.py` (four of the thirteen count down, decisions F5): check that its horn faces the way `cad/assembly.py` draws it before going on.
3. Flat hand, fingers together: every finger's abduction, MCP and PIP should read within 5 deg of zero.
4. Fist: MCP near 90 deg. PIP reads near 100 deg only if the wearer's proximal phalanges match the hand model's to about a millimetre (M: index 43, middle 47, ring 43 mm; L: index 47, middle 52, ring 48 mm, joint to joint): near a fist each millimetre is about 10 deg of PIP, and a proximal phalanx 1–3 mm longer than the chosen model pushes the saddle ball past the finger inverse's `l1 + rho` reach ceiling (`README.md`, Known limits). Try the other size (`--size L` avoids the ceiling for between-sizes hands—keeping MCP within ~5–6 deg and reading PIP low instead—whereas a shorter model reads MCP ~4–8 deg low as the fist closes and ~6.5–11 deg low on over-model tight-fist rows). When a tight fist exceeds the chosen model by up to 3.0 mm on finger PIP, `info` marks that finger's PIP `over-model` with a size/cap hint, `record` keeps the take with `NaN` for that finger's PIP (keeping `servo_deg` finite for replay) and prints a post-take summary, and `teleop` holds that finger's previous `hand1` PIP goal with zero feedback on that finger (decisions A5); larger overshoots, thumb failures, behind-MCP poses, or home loss still stop as unreachable (check `--size`, caps, rods, or `--home`). Keep the size that reads nearer, and note how far off the fist reads, because recordings and `hand1` goals carry that error.
5. If a finger reads wrong when flat as well, its cap is misplaced: it belongs 5 mm past the PIP crease. If all fingers read wrong the same way, the deck has slid: the abduction servos belong over the knuckles. A PIP that is right flat and wrong only in a fist is the hand model's bone length, not the cap, and moving the cap does not fix it.
6. Open and close slowly through the whole range and watch each arm, including a full thumb curl into an index-tip pinch (watching `servo_thumb_ip`) and a flat-hand-pressed MCP hyperextension (watching `ring_rod_B`, the rack, and stepped `middle`/`ring` `link1 <-> coupler` clearances for wearers whose range exceeds `HAND_RANGE`, safety S3). Nothing may touch a finger except its cap (safety S3).
7. **Before starting `teleop`:** hold the hand open and neutral (`K.HAND_HOME` ± 15 deg). `Bridge.start()` refuses curled starts > 15 deg from `K.HAND_HOME` by default (pass `--allow-curled` only for an intentional curled start — `hand1` still jumps unslewed at full joint speed on `E` from wherever unpowered joints rest, so keep clear of every finger, the thumb, the wrist, and the forearm roll joint; see `docs/safety.md` S5 and `GLOVE1-FWA-14`).

## 4. Safety checks (before the first powered wear, and after any firmware change)

These are bench checks, nothing in the glove. Passing them does not clear powered wear: until all structural blockers — `carriage`'s 2.5 x 3.5 mm neck (188–479 MPa torsion/bending and 1.36 N·m horn roll), `link 1`'s bending (40–102 MPa), `link 2`'s bending (up to 93 MPa), and C24 (finger `link2`'s 0.4 mm stud-tip walls) — are settled (`README.md`, What is left), nobody wears the glove with torque on.

### Torque against current: a gate, on one servo before it is fitted

The caps rest on a model of how the XL330 turns its supply current into torque (safety S1). Measure it while the OpenRB-150 still runs its factory `usb_to_dynamixel` sketch, the USB bridge that DYNAMIXEL Wizard needs, with one servo on the hub:

1. Screw a PIP-row crank (`crank_c`) onto the horn: its ball is 22.0 mm from the servo's axis. Clamp the servo so the crank lies level with its ball on a kitchen scale, and tare the scale.
2. In DYNAMIXEL Wizard, with Torque Enable 0: Operating Mode 0 (current), Current Limit 1750, then Goal Current 0, and read it back as 0. Changing the mode sets the goal to the limit, so a servo enabled before this pushes with all it has, about three times the worn cap. Only then Torque Enable 1. Set Goal Current to 50, 100, 155, 250, 318 and 478 mA in turn and read the scale at each. Torque Enable 0.
3. The torque is the reading in kilograms × 9.81 × 0.022 m. The model gives 0.070 N·m at 155 mA, 0.100 N·m at 318 mA and 0.123 N·m (568 g) at 478 mA; the straight stall line would give a third of that at 155 mA.
4. **Gate:** at most **324 g at 155 mA** (0.07 N·m) and at most **463 g at 318 mA** (0.10 N·m). If either reads more, the servo gives more torque per milliampere than the model: do not wear the glove; put the measured curve into `servo_torque_nm` and `servo_current_ma` in `cad/parameters.py`, regenerate `firmware/config.h` and reflash. If both read less, the caps may be raised to the measured current for 0.07 and 0.10 N·m by the same route, with the readings written into decisions F1.
5. Torque Enable 0, Current Limit 155, Goal Current 0 (read it back as 0), Torque Enable 1, then ask for a Goal Current of 300 mA: the servo must refuse it (Wizard reports a Data Range Error).

### On the glove

On the bench, nothing in the glove. Unclip the rod from G03's crank (index PIP row) and lay the deck on its side so that the crank's ball, 22.0 mm from the servo's axis, rests on the kitchen scale; tare it. `hold` is `uv run python -m app.main hold index_pip=5000 --seconds 30 --home home.json --port PORT`: it restores `home.json`, enables, asks for 5000 mA on G03 every 10 ms, and sends `X` at the end.

| Check | Do | Expect |
|---|---|---|
| Mode | `info` | `worn cap_ma=155`, `'bus': 'ok'` |
| Bus timing (gate) | Hub on, all 13 servos on their chains: `info` five times | `read_us` at most 5000 every time. The wire time of a 13-servo read at the 10 µs return delay is 3130 µs (`tests/test_firmware.py`). Near 9500 means the servos kept the factory 500 µs delay. Over 5000 leaves the 10 ms tick less than 5 ms for the 0.53 ms Sync Write and the arithmetic: do not wear the glove until it is explained. `'bus': 'down'` with every servo powered means one answered later than the 3 ms the controller waits |
| Cap | `hold` | at most 324 g: the controller and the servo hold the cap |
| Host silent | `hold`, then Ctrl-C: the app stops without sending `X` | the scale falls to zero at once (the controller lets go within 120 ms); `info` shows `'reason': 'link'` |
| Host stops reading | Enable torque (`E`), send `H` at 50 Hz for about 2 s without reading from USB, then drain, send `Q`, and stop (`X`) | torque stays on with no `reason=link` release while `H` keeps arriving (verifying `UsbTxSink`'s EP3 `BK1RDY` gate never blocks `loop()`), replies resume cleanly after a NUL+CR/LF (`\x00\r\n`) poison recovery separator once reading resumes, and `Q` shows `en=1` with a small `age_ms` (at most 30 ms) |
| USB pulled (gate) | `hold`, then pull the USB cable; then the same holding the controller's reset button instead | the scale falls to zero within about 100 ms; after reconnecting, `uv run python -m app.main info --port PORT` (without `--home`, since `info --home home.json` restores home before querying) shows `'reason': 'boot'` and `'homed': '0'`. The controller dies with its USB power (`docs/wiring.md` W3), so only the servo's bus watchdog acts here — and the reset drops home from controller RAM, so pass `--home home.json` again before the Range check below. If the scale still reads, a servo whose watchdog has run out keeps its current: do not wear the glove (safety S2) |
| Range | `hold` (with `--home home.json` restored after the USB-pull reset), and turn the crank by hand past G03's upper limit (`L` lists it) | no push beyond the limit |
| Mid-chain unplug & HW error (`GLOVE1-FWA-1`) | During `hold`, unplug one servo mid-chain; separately trigger an overload/voltage Hardware Error Alert (`0x80`) on a bench servo | unplugging causes a `bus` release (`reason=bus`, scale drops to zero within 120 ms, no stale parser garbage on reconnect); a Hardware Error Alert (`0x80`) triggers immediate `release("fault")` (`reason=fault`, refusing `E` until power-cycled) |
| Servo enable & EEPROM/RAM configuration timing (`GLOVE1-FWA-3`) | Run first `E` after factory reset (or switch worn/execution jumper) and measure `E` reply latency | full `E` servo enable & EEPROM/RAM configuration completes within ~2.1–2.8 s realistic worst case (3.72 s sketch all-deadline upper bound) and the host's 4.5 s `ENABLE_TIMEOUT_S` (`DXL_EEPROM_TIMEOUT_MS = 50` ms per register) with zero SAMD21 watchdog resets |
| Reset-to-release latency (`GLOVE1-FWA-11`) | During `hold`, tap the OpenRB-150 reset button and time how long until the scale drops to zero | scale drops promptly with `BDPIN_DXL_PWR_EN` held `LOW` and no 500 ms power-FET delay before `controller->begin()` |
| SAMD21 watchdog reset (hung `loop()`) | On a bench-only diagnostic flash (e.g. adding `while (1) {}` after `watchdog_begin()` or blocking `loop()` without calling `watchdog_feed()`), power the board and observe reset timing and recovery; then reflash the unmodified sketch and run `uv run python -m app.main info --port PORT` (without `--home`) | the SAMD21 resets itself after ~500 ms nominal (431–641 ms over −40…85 °C OSCULP32K drift), re-enters `setup()` cleanly without stalling in the bootloader, and with the unmodified sketch `info` shows `'reason': 'boot'` and `'homed': '0'` (safety S2, decisions F3) |
| Sensors (`GLOVE1-FWA-9`) | With RealSense D405 and VIVE Tracker 3.0 connected, run `uv run python -m app.main record demo.npz --home home.json --camera --tracker --seconds 5 --port PORT` and inspect saved `.npz` | live color frames and valid tracker poses stamp on the host clock without stalling the 100 Hz joint loop; missing/disconnected tracker or dropped frames fail cleanly and close sensors on exit |

## 5. Still to calibrate on hardware

- The position loop's gains (30 mA/deg and 0.6 mA per deg/s) are estimates.
- Torque against current is a model (safety S1) until the gate in section 4 measures it; the app's feedback currents use the same model.
- The tracker-to-deck and camera-to-deck transforms are not measured; recordings store raw poses and frames.
