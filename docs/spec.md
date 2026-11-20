# glove1 design brief

A wearable, 3D-printed hand interface that works in three modes with the same hardware, after TriMI (UCLA RoMeLa
and UC Berkeley, CoRL 2026 UMI Arena workshop, https://trimi-hand.github.io). TriMI's files are not released;
everything here is original work, and no files from it may be used.

## What it does

1. Direct demonstration. The operator wears it and handles objects through it. Every joint angle is logged at a
   fixed rate with timestamps, together with a wrist camera and a wrist pose from a tracker, so the recordings can
   train a policy.
2. Joint-level haptic teleoperation. Each joint of the operator's hand drives the matching joint of a robot hand.
   The robot's joint load comes back to the operator as torque on the same joint.
3. Robotic execution. The same mechanism runs a learned policy, mounted on a robot arm instead of worn.

## Requirements

- Four fingers, 13 actuated degrees of freedom: four in the thumb, three in each of the other three fingers.
- Every joint both measures its angle and drives it: backdrivable enough to wear without fighting the operator,
  strong enough to push back for haptics and to grasp in execution mode.
- Worn from a palm holder over the back of the hand and strapped at the wrist; adjustable for at least a medium
  and a large adult hand. Nothing may pinch a finger at any joint limit.
- Bill of materials at most USD 800, excluding the wrist tracker and the wrist camera. Prices checked and dated,
  estimates marked, as in hand1.
- One controller board, one USB link to a computer, one power input with a fuse and a switch the wearer can reach.
- Software: a recorder (joint angles, camera, tracker, all on one clock), a teleop bridge to hand1 first, with
  joint-to-joint mapping and force feedback, a policy runner, and a simulated glove so the software runs without
  hardware.
- A safety rule: torque fed back to a worn joint is capped well below what can hurt a finger, in firmware, not
  only in the host software, and a lost link releases every joint.

## Targets

- First robot hand: hand1 (totalkinematics/hand1). Its joint set differs (18 DoF), so the mapping is explicit.
- Later: TK1, once it has a hand beyond the SO-101 gripper.

## Deliverables (same layout as dog1 and hand1)

`cad/` parametric CadQuery source with every dimension in one parameters file, `stl/` generated prints,
`bom/` CSV and a totalling script, `firmware/`, `app/` (recorder, teleop, policy runner, simulator),
`docs/` (this spec, decisions.md, assembly, wiring, calibration, safety), and `tests/` (pytest acceptance suite:
BOM total under the ceiling, joint ranges clash-free, firmware torque cap, link-loss release, the mapping to hand1).

## Open questions for decisions.md

- The servo: small backdrivable smart servos with position and load readback (TriMI uses Dynamixel) against cost
  across 13 joints inside USD 800.
- Direct drive at each joint or tendons from the back of the hand, against mass on the wearer's fingers.
- Tracker and wrist camera to recommend (outside the ceiling).
- A second, TPU-skinned build for execution mode, as TriMI shows, or the same unit moved from glove to arm.
