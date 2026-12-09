# Safety

The glove puts motors on a person's hand. These are the rules that keep it from hurting them, where each one is enforced, and the test that holds it. Read this before wearing the glove; the checklist is at the end.

## S1. Torque is capped in the controller, and again in each servo

**The number.** In worn mode no actuator is ever asked for more than **155 mA, which is 0.07 N·m**. The XL330 measures its current at the supply input, not in the motor (ROBOTIS e-manual, notes to Current Limit(38) and Goal Current(102)). Stalled at a PWM duty D, the winding carries D times the stall current and gives D times the stall torque, while the supply carries D² times the stall current. So the torque at a supply current I is 0.215 N·m × √(I / 1.47 A), which is above the straight stall line (0.146 N·m/A) at every current below stall. The caps are set from that curve (`servo_current_ma` in `cad/parameters.py`) until the bench measures the real one (`docs/calibration.md` section 4), and are raised only from that measurement.

The first design set the caps from the straight line, at 478 and 683 mA, and said the true torque would be lower. By the curve it is higher: about 0.123 N·m at 478 mA, 19.1 N on a finger (14 % of 140 N, over the design line of 14 N), and 0.147 N·m at 683 mA.

**Where it comes from.** ISO/TS 15066:2016, table A.2, allows 140 N of quasi-static force on hands and fingers, and at least 190 N/cm² of pressure anywhere on the hand. The glove touches a finger through its cap. `tests/test_cad.py` computes, over every pose of both hand sizes, the largest force that three servos at the cap can put on a cap through the linkage:

| Case | Per actuator | Worst force on a finger | Share of 140 N |
|---|---|---|---|
| Worn mode cap | 0.07 N·m (155 mA) | 11.1 N | 8 % |
| Execution mode cap (not worn) | 0.10 N·m (318 mA) | 15.9 N | 11 % |
| Firmware bypassed, every servo stalled | 0.215 N·m (1.47 A) | 34.2 N | 24 % |

These are stall forces over the operator range (`HAND_RANGE`). When the wearer pushes a joint back against a driving servo, the gearbox's friction adds to the motor's torque instead of taking from it, so the glove resists a moving finger harder than a scale reads at stall; the bench check of `docs/calibration.md` section 4 measures the stall case only.

At the worn cap the pressure under the smallest cap (2 cm² of lined contact) is 5.6 N/cm², 3 % of the limit. The torque on any one of the wearer's joints is at most 0.17 N·m (abduction), 0.13 N·m (MCP and PIP) and 0.14 N·m (thumb). A finger's own grip is tens of times stronger than this: the wearer can always overpower the glove.

**Where it is enforced.**

1. `firmware/src/controller.cpp`, `Controller::limit()`: every current is clamped to the cap, whether it comes from a torque command or from the position loop. `tick()` is the only place a current is written to the servos, and it writes what `limit()` returned.
2. Each servo's own Current Limit register is set to the same cap at boot and read back. A servo that does not confirm puts the controller in a fault state that refuses to enable. The servo then refuses any larger goal by itself.
3. The servo cannot exceed its stall torque at 5 V, whatever it is told (the third row above).

The host software is not one of the layers. It sends requests; the controller decides.

**Execution mode** raises the cap to 318 mA. It is selected by a jumper from pin D2 to GND, read once at boot. Never wear the glove with the jumper fitted. `V` and `Q` report the mode, and the app refuses to enable a controller in execution mode unless it is told to by name: `teleop` always refuses it, and `run` and `hold` accept it only with `--execution`, for the bench with nothing in the glove (`GloveClient.check`, `test_worn_workflows_refuse_an_execution_mode_glove`). That check is a guard against a forgotten jumper, not a safety layer: the controller's cap is what holds.

**Tests.** `tests/firmware_host_test.cpp` sends 2000 random and extreme torque and position commands in each mode and checks that the largest current ever written equals the cap and that no servo had to refuse one. `tests/test_app.py` does the same through the app.

## S2. A lost link releases every joint

If the controller accepts no command for **100 ms**, it switches torque off on all 13 joints. The control tick is 10 ms, so every joint is free **within 120 ms** of the last command. The joints stay free until the host sends `E` again. A line the controller rejects does not count as a command.

A host that stops talking (an app that crashed or hung, or Ctrl-C) is this case. A pulled USB cable is not: the controller takes its power from the cable (`docs/wiring.md` W3) and dies with it, so it sends nothing more. Then, as when the controller hangs, each servo's own bus watchdog, armed at enable, stops that servo after 100 ms of silence on the bus; a hung controller is also reset by its own watchdog after 500 ms, and switches every servo's torque off as it starts again. The e-manual says a servo whose bus watchdog runs out "will stop" without saying what that means in current mode, so the pulled cable is proven only by the bench gate in `docs/calibration.md` section 4.

`X` releases at once. Three failed bus frames in a row release with reason `bus`; a tick whose read fails writes zero current to every joint rather than drive from an angle it did not read, and the next good read takes its speed over the real time since the last one. A release sets every goal current to zero in one frame, then switches each servo's torque off; a servo that misses its torque-off is asked again every 10 ms, and no servo is polled meanwhile, so that one that cannot hear is stopped by its own bus watchdog. A controller that starts again under a live hub (a reset, its own watchdog) does the same before anything else: every goal to zero in one frame, then each servo's torque off, and a servo that misses it is retried every 10 ms with nobody polled. `E` sets and reads back every servo's mode, Current Limit and a goal current of zero before any torque comes on, so a servo powered after the controller, or swapped, is checked too.

**Tests.** `test_link_loss_releases_every_joint` (still enabled at 100 ms, all 13 off by 120 ms, stays off, refuses commands), `test_garbage_does_not_keep_the_link_alive`, `test_servos_stop_alone_if_the_controller_dies`, `test_a_lost_torque_off_is_retried_until_it_lands`, `test_a_servo_deaf_to_its_release_stops_by_its_own_watchdog`, `test_a_reset_lets_go_of_a_servo_that_missed_its_torque_off`, `test_torque_never_comes_on_before_a_zero_goal`, `test_servo_power_may_come_up_after_the_controller`, and `test_a_silent_host_releases_every_joint_within_the_stated_time` in the app tests. The servos in these tests follow the e-manual's rules; what a tripped servo does in current mode is the bench's to show.

## S3. Nothing pinches a finger

**What is checked.** `cad/check.py` poses the printed parts, the 13 servo bodies and the 6 pushrods for a hand size and pose, with the hand as capsules and a box for the palm.

- Clash: no two glove parts on different links touch, except where a part bolts directly to a servo horn or seats on a ball stud (pin-jointed arm plates keep a 0.50 mm running gap and are NOT exempted from `Scene.clashes()`).
- Pinch: no part that is not strapped to the hand comes within **2.0 mm** of a finger, the thumb or the palm. The deck is the exception against the palm: it rests on the back of the hand on its pad.
- Parts strapped to a digit (the finger caps, the thumb saddle and the thumb's tip link) count as part of that digit. They are no wider than the finger, or lie on the sides of the thumb that face away from the fingers. Where one touches a neighbouring digit it touches as a ring would, with the wearer's own force or at most the force of S1. The thumb's IP servo, crank and coupler ride on the saddle but move against the thumb and the fingers, so the pinch check holds them 2.0 mm off the whole hand like an unstrapped part across every admissible pose (`Scene.admissible(q)` within `HAND_RANGE`, extended to the uncoupled G13 `thumb_ip` firmware range `[-3, +83] deg`).
- The controller enforces independent per-servo box limits (`P.JOINTS`, decisions F4), bounding each servo's single-axis travel and keeping counts clear of encoder wraparound. Because finger kinematics couple the `mcp` and `pip` servos (and thumb kinematics couple `thumb_yaw`/`thumb_shoulder`/`thumb_elbow`) across both hand sizes, independent per-servo box limits do **not** prevent coupled finger hyperextension, hyperflexion and hyper-abduction (on the physical `elbow = +1` / `fold > 0` branch enforced by `cad/kinematics.py`, the coupled linkage inside the servo box reaches `abd ±90.0 deg` approaching the `p[2] -> 0+` singularity, `PIP -60.0 to +120.0 deg` — from the saddle fold limit `SADDLE_ETA_DEG - 180 deg` to `SADDLE_ETA_DEG` — and `MCP -49.2 to +123.9 deg` M / `-48.5 to +120.7 deg` L — low bounded by the `fold -> 0+` collinearity edge (`-49.11 deg` M / `-48.44 deg` L), high approaching `90 deg + arcsin(SADDLE_RHO / min_l1)` = `123.93 deg` M / `120.71 deg` L), coupled thumb excursions (`thumb_mcp` `-30.0 to +150.0 deg` — from `THUMB_ETA_DEG - 180 deg` to `THUMB_ETA_DEG` — `thumb_abd` `-46.4 to +160.0 deg` M / `-43.6 to +160.0 deg` L — low approaching the `radial -> 0+` analytic floor `-(arcsin(THUMB_RHO / l1) + THUMB_SPLAY0)` = `-46.39 deg` M / `-43.58 deg` L, high approaching `180 deg - THUMB_SPLAY0` = `+160.0 deg` — and `thumb_opp` `-25.8 to +149.6 deg` M / `-26.4 to +159.8 deg` L), or linkage self-clash/pinch; protection against every coupled excursion rests on the wearer torque cap (S1) and host kinematics/policy validation.

**What is swept**, for the medium and the large hand: each of the 13 hand joints over its range (`HAND_RANGE`, plus uncoupled `thumb_ip` across `[-3, +83] deg`); 16 grasps (fist, hook, spread, each finger alone, thumb out, thumb opposed, and others); 220 random poses; each finger closed against its straight neighbour until they touch; and all four ordered neighbour-finger abduction families across both inward-abducted flexion (`mcp < 70 deg`) and folded flexion (`mcp >= 70 deg`) with multi-start constrained local search across every arm link, coupler, idler, carriage, pushrod arm ball/barrel, `link2` barrel, and saddle ball (keeping all printed finger-arm links and barrels `>= 2.50 mm` M / `>= 3.50 mm` L and all unstrapped finger-arm bodies `>= 2.10 mm` M / `>= 2.50 mm` L within `HAND_RANGE`). A pose outside `Scene.admissible(q)` (outside `HAND_RANGE`/`abd_range`, outside `P.JOINTS`, or geometrically impossible) is skipped and counted, and each sweep must keep most of its poses.

**What is not covered.** The elbow of each arm closes to 19 deg. Links 1 and 2 are in different planes, 0.5 mm apart, and the elbow stands ahead of and above the finger it serves: that hand's own fingers cannot reach it, but a fingertip of the other hand could be nipped there with the force of S1. Keep the other hand off the arms while the glove is enabled. The hand model is capsules with typical dimensions, not the wearer's hand: all documented clearance floors hold over `Scene.admissible(q)` (within `HAND_RANGE`, plus uncoupled `thumb_ip` in `[-3, +83] deg`), and drop if a wearer's joints exceed the model's `HAND_RANGE` boundaries while remaining inside `P.JOINTS`: when `thumb_mcp` exceeds `HAND_RANGE` (60 deg) while all other 12 joints remain inside `HAND_RANGE` and `P.JOINTS`, multi-joint `servo_thumb_ip` clearance to `index_distal` crosses below `PINCH_CLEARANCE` (2.0 mm) at feasible poses inside `P.JOINTS` by `thumb_mcp` <= `63.5 deg` (M) / `62.5 deg` (L) and reaches hard contact (`<= 0 mm`) by `thumb_mcp` <= `65.0 deg` (M) / `64.5 deg` (L) at `thumb_ip = 80 deg`, and at the `thumb_ip = 83 deg` firmware limit crosses below `2.0 mm` by `thumb_mcp` <= `61.5 deg` (M) / `61.0 deg` (L) and reaches hard contact (`<= 0 mm`) by `thumb_mcp` <= `63.0 deg` (M) / `63.0 deg` (L) (holding the other 12 joints frozen at a single `thumb_mcp = 60 deg` witness stays wider, but small 1–2 deg natural index flexions inside `HAND_RANGE` bring servo-on-fingertip contact on both sizes within 3–5 deg past `HAND_RANGE`); on the rack, `ring_rod_B`'s Ø5.0 mm barrel crosses below `ROD_CLEARANCE` (1.0 mm) against `servo_middle_mcp` at the flexed-middle witness at feasible poses inside `P.JOINTS` by `ring_mcp` = `-10.3 deg` (M) / `-11.7 deg` (L) (keeping positive clearance down to `0.70 mm` M / `0.92 mm` L at the feasible firmware edge with no hard contact). Do the fit check of `docs/calibration.md` with the power off.

## S4. Electrical

- 5 V only, from a 5 V 10 A desktop supply. No mains near the wearer.
- A 3 A blade fuse in the positive lead, in both modes: the largest that protects the hub's 3 A sockets and the servo cables (`docs/wiring.md`, the fuse). Thirteen servos at the worn cap draw 2.24 A with their standby, 75 % of it (4.36 A at the execution cap opens it within minutes: a release).
- The power switch on the hub, on the forearm cuff, cuts servo power. The wearer reaches it with the other hand.
- Servo power does not pass through the controller board (`docs/wiring.md` W3).

## S5. Before wearing: every time

1. No jumper on D2. `uv run python -m app.main info --port PORT` prints `worn cap_ma=155` and `bus=ok`.
2. The 3 A fuse is fitted.
3. On the bench with nothing in the glove, run `uv run python -m app.main hold index_pip=5000 --seconds 30 --port PORT` and press Ctrl-C: the arm goes limp at once. Run it again and pull the USB cable instead: the arm goes limp at once.
4. Hub on, joints released: `info` and recording never enable torque. Put the glove on. **No step with torque on is done on a hand** until all four structural blockers are settled (`README.md`, What is left): `carriage`'s 2.5 x 3.5 mm neck (188–479 MPa von Mises torsion/bending and 1.36 N·m abduction horn roll moment), `link 1`'s bending (40–102 MPa), `link 2`'s bending (up to 93 MPa), and C24's 0.4 mm stud-tip walls on finger `link2`. Open and close the hand fully. Nothing touches a finger except the caps.
5. **Before running `teleop`:** hold your hand open and flat/neutral (`K.HAND_HOME` ± 15 deg) matching `hand1`'s resting open pose. `Bridge.start()` enforces this open-hand guard by default and refuses a curled hand (`GLOVE1-FWA-14`, `CROSS-03`) because `hand1` jumps unslewed at full servo speed (458–1285 deg/s) to the first commanded pose on `E`; pass `--allow-curled` only for an intentional curled start.
6. Keep the other hand near the hub's switch from here on.

## Not yet proven on hardware

Everything above is computed or run against simulated servos. Before a person wears a powered glove, measure on the bench: torque against current on one servo, which the caps rest on (at 155 mA at most 0.07 N·m), that a servo refuses a goal current above its Current Limit, and that a servo whose bus watchdog runs out in current mode lets go (the pulled cable rests on it).
