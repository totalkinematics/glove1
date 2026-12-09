# glove1

A wearable 13-degree-of-freedom hand interface with three modes on the same hardware: record demonstrations by hand, teleoperate a robot hand joint by joint (with a force-feedback path that hand1 as built cannot feed: it measures nothing), and run learned policies on a robot. Inspired by TriMI (UCLA RoMeLa, https://trimi-hand.github.io); all files here are original work.

The design brief is `docs/spec.md`. Status: first complete design, verified in simulation and by the test suite. Nothing has been built yet.

## What it is

Thirteen DYNAMIXEL XL330-M077-T servos, each reading and driving one joint. Nine stand on a deck on the back of the hand and work three finger arms through pushrods; four work the thumb. A finger carries only a 1.1 g cap, and the fingertips stay bare. An OpenRB-150 controller caps the torque at 0.07 N·m per actuator (155 mA; at most 11.1 N on a finger, 8 % of the ISO/TS 15066 limit; the servo's current-to-torque curve is a model until the bench check in `docs/calibration.md` measures it) and lets go of every joint within 120 ms of its host going silent. A pulled USB cable takes the controller's power with it, and then only each servo's own watchdog can stop it: that is a bench gate in `docs/calibration.md`, not yet shown. The bill of materials is USD 686.77 against a ceiling of USD 800, without the wrist tracker and camera.

| Read | For |
|---|---|
| `docs/decisions.md` | every choice and its numbers, including the brief's four open questions |
| `docs/safety.md` | the torque cap, the link-loss release, the pinch check; read before wearing |
| `docs/assembly.md`, `docs/wiring.md`, `docs/calibration.md` | building it |

## Layout

| Folder | Holds |
|---|---|
| `cad/` | `parameters.py` (every dimension, limit and safety number), `kinematics.py` (hand, arms, pushrods), `parts.py` (CadQuery parts), `assembly.py` and `check.py` (posed clash and pinch checks), `build_all.py` |
| `stl/` | the generated prints and `manifest.csv` |
| `bom/` | `bom.csv`, `excluded.csv` (tracker and camera), `total.py` |
| `firmware/` | `src/controller.cpp` (the rules, hardware-free), `src/dxl2.h` (Protocol 2.0 transport), `src/serial_tx.hpp` (non-blocking USB TX ring), `firmware.ino` (OpenRB-150 sketch), `config.h` (generated) |
| `app/` | `sim.py` (simulated glove), `link.py`, `io_utils.py` (atomic file I/O), `recorder.py`, `mapping.py` and `teleop.py` (hand1 bridge), `policy.py`, `main.py` |
| `docs/` | spec, decisions, assembly, wiring, calibration, safety |
| `tests/` | the pytest acceptance suite and the firmware host tests |

## Use

```
uv sync
uv run pytest                          # full acceptance suite (several minutes for dense CAD/clash sweeps; ~1 min for fast non-CAD tests)
uv run python cad/build_all.py         # regenerate stl/
uv run python cad/check.py             # clash and pinch at the home pose, both sizes
uv run python bom/total.py             # the BOM total against the ceiling
uv run python firmware/gen_config.py   # after changing cad/parameters.py
```

Without hardware, `--sim` runs every mode against the simulated glove:

```
uv run python -m app.main info --sim
uv run python -m app.main record demo.npz --sim --camera --tracker --seconds 5
uv run python -m app.main teleop --sim --seconds 5
uv run python -m app.main run demo.npz --sim --seconds 5
```

With the glove, replace `--sim` with `--port PORT --home home.json` (and `--hand1-port PORT` for teleoperation; `teleop` requires an open hand at start by default — pass `--allow-curled` only for an intentional curled start).

## Firmware

```
arduino-cli config add board_manager.additional_urls https://raw.githubusercontent.com/ROBOTIS-GIT/OpenRB-150/master/package_openrb_index.json
arduino-cli core install arduino:samd OpenRB-150:samd
arduino-cli compile -b OpenRB-150:samd:OpenRB-150 firmware
arduino-cli upload -b OpenRB-150:samd:OpenRB-150 -p PORT firmware
```

The rules (cap, range, link loss, protocol) are in `firmware/src/controller.cpp` and the self-contained DYNAMIXEL Protocol 2.0 transport (`firmware/src/dxl2.h`, driving the half-duplex TTL bus directly on `Serial1`, fixing `GLOVE1-FWA-1` parser/sync-read hardening and `GLOVE1-FWA-11` startup delay); both are compiled and tested on the host, and `firmware/firmware.ino` has zero third-party library dependencies (only the `OpenRB-150:samd` board package is needed to build and flash the glove's sketch). If you later re-compile and upload ROBOTIS's stock `usb_to_dynamixel` example (`usb_to_dynamixel.ino`) to talk to DYNAMIXEL Wizard (e.g., to replace a servo per `docs/wiring.md`), that example sketch requires the `Dynamixel2Arduino` library. The sketch compiles for the board (`OpenRB-150:samd 0.2.1`, `--warnings all`, zero warnings, on 2026-12-07); `tests/test_firmware.py` compiles it whenever the board package is installed and skips that check otherwise. It has not yet run on a board.

## What the tests hold

- BOM: every line linked, and either read on a dated page or marked an estimate; total at most USD 800; tracker and camera outside it.
- CAD: 30 watertight prints that fit the bed and match the source; kinematics exact both ways; joint limits equal to the operator's ranges through the linkage; linkages clear of their dead points.
- Clash and pinch: every joint range, 16 grasps, 220 random poses and fingers closed until they touch, for the medium and the large hand.
- Firmware: the cap in both modes under 2000 hostile commands; the servos' own limit set and confirmed at boot and at every enable, with a goal of zero before torque comes on; all 13 joints released within 120 ms of link loss; a lost torque-off retried; servos stop alone if the controller dies; the sketch compiles for the OpenRB-150.
- App: the simulator and the compiled firmware give identical replies; recording on one clock; hand1 mapping, and force feedback from a simulated hand1's obstacle; policy replay.

## What is left

Needs hardware:
- Flash the sketch and verify the custom `firmware/src/dxl2.h` Protocol 2.0 transport (including sync calls and Hardware Error Alert `0x80` release) and SAMD21 watchdog (including bootloader interaction) on the OpenRB-150:
  - half-duplex TX-enable turnaround timing and whether the 300 µs `BUS_IDLE_US` idle guard is enough after an aborted Sync Read;
  - whether OpenRB-150's half-duplex `Serial1` circuit echoes TX bytes onto RX during transmission (log RX during TX; confirm `dxl2.h` skips echoed instruction frames cleanly);
  - XL330 Status Return Level (default `2`, all instructions) and 1 000 000 baud (`DXL_BAUD`) operation on OpenRB-150, Sync Read timing (`Q read_us` at `RETURN_DELAY_2US = 5`, 10 µs), Hardware Error Alert (`0x80`) release, and full `E` servo enable & EEPROM/RAM configuration time (~2.1–2.8 s realistic worst case, 3.72 s sketch all-deadline upper bound) against the 50 ms `DXL_EEPROM_TIMEOUT_MS` and 4.5 s `ENABLE_TIMEOUT_S`;
  - non-blocking SAMD21 USB CDC Bulk IN gate (`UsbTxSink` in `firmware/firmware.ino` + `ReplyTx` in `firmware/src/serial_tx.hpp`): confirm on `OpenRB-150:samd` silicon that the first Bulk IN endpoint (`EPTYPE1 == 3`, EP3) is CDC data IN, that `EPSTATUS.bit.BK1RDY` clears when the host drains a packet, and that a host which keeps writing `H` without reading never blocks `loop()` or trips `reason=link` (`docs/calibration.md` section 4, "Host stops reading").
- Measure the XL330's horn and output-axis dimensions and the ball link (assembly step 0): they are nominal.
- Measure torque against current on one servo (`docs/calibration.md` section 4): the caps rest on a model until then. Measure the release time and the servo's refusal of an over-limit current (`docs/safety.md`).
- Tune the position loop; measure how freely the arms back-drive.
- Prove the servo retention (cover pads, clamp bar, cable ties) and the single-sided horn mounts under load. **Powered wear is on hold** until all four structural blockers are redesigned (owner decision, Audit 2026-12-07): (1) each finger `carriage` hangs the whole arm on a 2.5 x 3.5 mm unfilleted neck that reaches **188 MPa** von Mises torsion/bending from the abduction servo alone and **479 MPa** with all three servos at the worn cap (~4–10x printed PETG strength, ~40–50 MPa), while the single-sided plastic abduction horn takes **1.36 N·m** overturning roll moment (`GLOVE1-CAD-1`); (2) `link 1` reaches **40–102 MPa** out-of-plane bending (`GLOVE1-CAD-1`); (3) across its 2.5 mm face, link 2 takes up to 4.4 N from the abduction servo alone and 11.0 N with all three servos (middle finger, in a fist), 38 and up to 93 MPa just past its elbow hub; and (4) finger `link2`'s 0.4 mm stud-tip walls (C24). The proof pull of assembly step 3.3 checks a print, not a margin (Neon re-check 2026-12-02, glove1-hardware-3 F1; Audit 2026-12-07).
- Measure XL330 rear JST EH connector positions and plugged X3P cable bend clearance (`docs/assembly.md` step 0) before printing `deck` or `thumb_carriage`: 11 of 13 servo pockets (all 3 abduction servos seated rear-face-flat on `deck` inside 5 mm rims at 0.25 mm clearance, all 6 rack servos, `thumb_yaw`, and `thumb_shoulder`) lack cable-exit cutouts (`GLOVE1-CAD-5`, owner decision).
- Run the RealSense and VIVE adapters, which have never seen their devices.

Needs a vendor:
- XL330-M077-T, OpenRB-150 and the power hub were sold out at ROBOTIS US on 2026-11-21 (servo lead time: end of November).
- Amazon refused automated reads that day, and the Amazon lines added on 2026-12-02, 2026-12-07 and 2026-12-09 were not read either: 22 BOM lines are estimates until read in a browser.

Known limits of this design:
- There is no force feedback from hand1 as built: it measures neither position nor current, and its estimate of each joint the glove drives always equals its target, so the bridge sends zero current and the operator feels nothing when hand1 closes on an object (decisions A3). Only the simulated hand1's obstacle exercises the feedback path.
- hand1's abduction zero is its resting fan (index 13 deg radial, ring 13 deg and pinky 30 deg ulnar) and the glove's is fingers together; the bridge maps abduction one to one, so with the operator's fingers together hand1's stay spread. An offset per finger is an open decision.
- The thumb cannot lie flat in the plane of the palm (opposition below 15 deg), and the hand cannot close the thumb under the fingers.
- The deck with its cover stands about 60 mm above the back of the hand. About 500 g sits on the back of the hand: 13 servos 234 g, prints 184 g, and cables, rods, ball links, screws, foam and straps about 80 g (an estimate); about 630 g with the tracker and the camera on the cover. The cuff, controller and hub add about 75 g on the forearm. Two straps hold it, and the deck is every reading's reference: a deck that slides reads as finger motion (see the PIP reading below). Weigh it once printed.
- The PIP reading is poorly conditioned towards a fist, where the cap's ball leads the PIP axis by only 20 deg (decisions M7): 1 mm of cap slip, foam or hand-model error is about 2.4 deg of PIP with the finger straight and about 10 deg at PIP 100. An exact fist already sits within 1 mm of the finger inverse's `l1 + rho` reach ceiling (`cad/kinematics.py`). A hand between the two models (index proximal phalanx 45 mm) is better served by `--size L` (MCP stays within ~5–6 deg and PIP stays continuous, reading ~12–21 deg low in a fist with no reach-ceiling blackout; a medium hand read with `--size L` reads about 30 deg low). With a model shorter than the wearer by 1–3 mm (`--size M` for 45 mm, or `--size L` for 48–49 mm), abduction stays accurate and open-hand MCP/PIP stay within a few degrees, but as the hand closes into a fist MCP reads ~4–8 deg low on valid rows (for a 2 mm mismatch; up to ~10 deg low at 3 mm) while PIP reads high until the ball passes `l1 + rho`, and over-model tight-fist rows read MCP ~6.5–11 deg low (up to ~12 deg low at 3 mm right at the ceiling) with `NaN` PIP. Up to `3.0 mm` of distal finger-PIP model overshoot (`app/mapping.py`, decisions A5) is tolerated without aborting: `record` keeps every sample (intact `servo_deg`, `current_ma`, and timestamps, with `NaN` for that finger's PIP in `hand_deg`, and a post-take size/cap summary; `ReplayPolicy` replays `servo_deg` unaffected), `Runner.observe` returns that same 13-joint `hand_deg` array (`None` only on genuine unreachable poses), `teleop` holds that finger's previous `hand1` PIP goal with zero feedback current on that finger while updating all other joints, and `info` marks the finger's PIP `over-model` with a size/cap hint. Larger overshoots, thumb failures, behind-MCP poses, or unhomed readings still fail closed as unreachable. Recordings, and hand1's goals in teleoperation, carry the hand-model PIP and MCP error whenever the hand closes. Moving the ball's lead from 120 to 140 or 150 deg halves it, but breaks the clash checks, so the arms need reworking first: an open decision.
- **Print and mode holds awaiting owner decisions (Audit 2026-12-07 & Neon review 2026-12-02)** — each is locked by a strict xfail test in `tests/test_cad.py`, `tests/test_clash.py`, or `tests/test_audit_20261207_cad.py` and **no affected part should be printed for powered wear or execution until settled**:
  - *Structural arm strength (`GLOVE1-CAD-1`, C24):* `carriage` (2.5 x 3.5 mm neck, 188–479 MPa von Mises, 1.36 N·m abduction horn roll), `link 1` (40–102 MPa bending), `link 2` (up to 93 MPa bending), and finger `link2` stud tips (0.4 mm walls). Do not wear with torque on.
  - *Inter-finger rack ball-link clearance (`GLOVE1-CAD-4`):* `index_B`/`middle_B` and `middle_C`/`ring_C` Ø7 mm crank ball links sit 7.00 mm apart (**0.00 mm** clearance in normal curl and fist, 0.14 mm (L) / 0.18 mm (M) at home), while `ring_rod_B`'s Ø5.0 mm stem barrel clears `servo_middle_mcp`'s rear case by `>= 1.01 mm` across all admissible poses within `HAND_RANGE`, flexed-middle poses included (at nominal `XL330.shaft_from_end = 9.5 mm` and across Step-0 verified window `[9.2, 9.5] mm`). Hold printing `deck` and `rack_cover` until rack X spacing is widened.
  - *XL330 rear cable-exit cutouts (`GLOVE1-CAD-5`):* 11 of 13 servo pockets (all 3 abduction servos sealed flat on `deck` inside 5 mm rims, all 6 rack servos, `thumb_yaw`, and `thumb_shoulder`) have no cable-exit cutouts. Hold printing `deck` and `thumb_carriage` until step-0 measurement of the XL330 rear JST EH plugs and pocket updates.
  - *Execution-mode stand-in hand (`GLOVE1-CAD-10`):* `standin_hand_M` places the thumb flat in the dorsal plane (`thumb_yaw` = +36.1 deg, 19.1 deg past the +17 deg firmware limit; `thumb_shoulder` = -31.2 deg) and uses square-prism fingers (corner radius 11.3 mm) that cannot seat inside circular `saddle_M` caps (`r_in` = 9.0 mm). Hold printing `standin_hand_M` and running execution mode on it until redesigned.
  - *Cover posts and camera/tracker (`Neon review 2026-12-02`):* each cover post leaves 0.7 mm round its M3 insert and sits 0.25 mm from rack pocket rims (reprint `deck`, `rack_cover`, `arm_adapter` once moved); the camera tab holds the D405 (if threads are at mid-height) in the path of the back-row pushrods and the tracker's box reaches over the tab, so the camera stays off.
- **Open-hand teleop start:** (`GLOVE1-FWA-14`, `CROSS-03`) `Bridge.start()` refuses to start if any operator joint on the glove is more than 15 deg from `K.HAND_HOME` (fingers straight at 0 deg; thumb at opposition 30, splay 20, MCP 10, IP 10 deg); pass `--allow-curled` (`allow_curled=True`) only for an intentional curled start (`docs/safety.md` S5). That guard bounds only the first *commanded* `hand1` pose around its mapped `K.HAND_HOME` pose (within 15 deg on most joints, up to 20 deg on pinky abduction, and up to 16 deg on thumb MCP), **not** the physical snap on `E`: `hand1` firmware cannot know where unpowered or limp joints rest, so `E` drives every `hand1` joint unslewed at full joint speed (114–1285 deg/s across all 18 joints: 458–1285 deg/s on fingers/thumb, 114–365 deg/s on wrist/forearm roll) from wherever it stopped or settled (for example, 70–80 deg finger snaps on a second teleop run after a grasp, up to 20 deg on pinky abduction even on a fresh boot, thumb jump to ~30/20/10.7 deg plus up to 15/15/16 deg, and wrist/roll return to 0 deg). Keep clear of every finger, the thumb, the wrist, and the forearm roll joint on `hand1` whenever `hand1` powers up or `teleop` starts.
- The hand models are typical dimensions, not measurements; a left glove is the mirror image and has not been generated.
- There is no printed gauge for the home pose yet (`docs/calibration.md`).
