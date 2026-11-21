# Safety

The glove puts motors on a person's hand. These are the rules that keep it from hurting them, where each one is enforced, and the test that holds it. Read this before wearing the glove; the checklist is at the end.

## S1. Torque is capped in the controller, and again in each servo

**The number.** In worn mode no actuator is ever asked for more than **478 mA, which is 0.07 N·m**. The servo's stall line gives the conversion: 0.215 N·m at 1.47 A, so 0.146 N·m/A. That line passes through zero and so overstates torque at a given current; the true torque is lower.

**Where it comes from.** ISO/TS 15066:2016, table A.2, allows 140 N of quasi-static force on hands and fingers, and at least 190 N/cm² of pressure anywhere on the hand. The glove touches a finger through its cap. `tests/test_cad.py` computes, over every pose of both hand sizes, the largest force that three servos at the cap can put on a cap through the linkage:

| Case | Per actuator | Worst force on a finger | Share of 140 N |
|---|---|---|---|
| Worn mode cap | 0.07 N·m (478 mA) | 11.3 N | 8 % |
| Execution mode cap (not worn) | 0.10 N·m (683 mA) | 16.1 N | 12 % |
| Firmware bypassed, every servo stalled | 0.215 N·m (1.47 A) | 34.6 N | 25 % |

At the worn cap the pressure under the smallest cap (2 cm² of lined contact) is 5.6 N/cm², 3 % of the limit. The torque on any one of the wearer's joints is at most 0.17 N·m (abduction), 0.12 N·m (MCP and PIP) and 0.14 N·m (thumb). A finger's own grip is tens of times stronger than this: the wearer can always overpower the glove.

**Where it is enforced.**

1. `firmware/src/controller.cpp`, `Controller::limit()`: every current is clamped to the cap, whether it comes from a torque command or from the position loop. `tick()` is the only place a current is written to the servos, and it writes what `limit()` returned.
2. Each servo's own Current Limit register is set to the same cap at boot and read back. A servo that does not confirm puts the controller in a fault state that refuses to enable. The servo then refuses any larger goal by itself.
3. The servo cannot exceed its stall torque at 5 V, whatever it is told (the third row above).

The host software is not one of the layers. It sends requests; the controller decides.

**Execution mode** raises the cap to 683 mA. It is selected by a jumper from pin D2 to GND, read once at boot. Never wear the glove with the jumper fitted. `V` and `Q` report the mode.

**Tests.** `tests/firmware_host_test.cpp` sends 2000 random and extreme torque and position commands in each mode and checks that the largest current ever written equals the cap and that no servo had to refuse one. `tests/test_app.py` does the same through the app.

## S2. A lost link releases every joint

If the controller accepts no command for **100 ms**, it switches torque off on all 13 joints. The control tick is 10 ms, so every joint is free **within 120 ms** of the last command. The joints stay free until the host sends `E` again. A line the controller rejects does not count as a command.

A pulled USB cable is one case of this. If the controller itself stops (hung, or its power lost with the cable), each servo's own bus watchdog, armed at enable, stops that servo after 100 ms of silence on the bus.

`X` releases at once. Three failed bus frames in a row release with reason `bus`.

**Tests.** `test_link_loss_releases_every_joint` (still enabled at 100 ms, all 13 off by 120 ms, stays off, refuses commands), `test_garbage_does_not_keep_the_link_alive`, `test_servos_stop_alone_if_the_controller_dies`, and `test_a_lost_usb_link_releases_every_joint_within_the_stated_time` in the app tests.

## S3. Nothing pinches a finger

**What is checked.** `cad/check.py` poses the printed parts, the 13 servo bodies and the 6 pushrods for a hand size and pose, with the hand as capsules and a box for the palm.

- Clash: no two glove parts on different links touch, except where they share a pin, a horn or a ball.
- Pinch: no part that is not strapped to the hand comes within **2.0 mm** of a finger, the thumb or the palm. The deck is the exception against the palm: it rests on the back of the hand on its pad.
- Parts strapped to a digit (the finger caps; the thumb saddle with the IP servo and its linkage) count as part of that digit. They are no wider than the finger, or lie on the sides of the thumb that face away from the fingers. Where one touches a neighbouring digit it touches as a ring would, with the wearer's own force or at most the force of S1.
- The controller never drives a joint further past its range (decisions F4), so feedback cannot push a finger into a limit.

**What is swept**, for the medium and the large hand: each of the 13 hand joints over its range; 16 grasps (fist, hook, spread, each finger alone, thumb out, thumb opposed, and others); 220 random poses; and each finger closed against its neighbour until they touch. A pose the hand model cannot make is skipped and counted, and each sweep must keep most of its poses.

**What is not covered.** The elbow of each arm closes to 19 deg. Links 1 and 2 are in different planes, 0.5 mm apart, and the elbow stands ahead of and above the finger it serves: that hand's own fingers cannot reach it, but a fingertip of the other hand could be nipped there with the force of S1. Keep the other hand off the arms while the glove is enabled. The hand model is capsules with typical dimensions, not the wearer's hand: do the fit check of `docs/calibration.md` with the power off.

## S4. Electrical

- 5 V only, from a 5 V 10 A desktop supply. No mains near the wearer.
- A 7.5 A blade fuse in the positive lead (10 A in execution mode). Thirteen servos at the worn cap draw 6.2 A.
- The power switch on the hub, on the forearm cuff, cuts servo power. The wearer reaches it with the other hand.
- Servo power does not pass through the controller board (`docs/wiring.md` W3).

## S5. Before wearing: every time

1. No jumper on D2. `uv run python -m app.main info --port PORT` prints `worn cap_ma=478`.
2. The 7.5 A fuse is fitted.
3. Enable on the bench with nothing in the glove, send a torque, pull the USB cable: every arm goes limp at once.
4. Put the glove on with the hub's switch off. Open and close the hand fully. Nothing touches a finger except the caps.
5. Switch on. Keep the other hand near the switch.

## Not yet proven on hardware

Everything above is computed or run against simulated servos. Before a person wears a powered glove, measure on the bench: the force at a cap at 478 mA (expected at most 11.3 N), the time from pulling the cable to limp joints (expected under 120 ms), and that a servo refuses a goal current above its Current Limit.
