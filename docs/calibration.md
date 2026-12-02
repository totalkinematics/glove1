# Calibration

Three things are set: the mechanism's home, the hand size, and the checks that the safety rules are alive. The controller stores nothing; the host keeps the home counts in a file and sends them at start.

## 1. Home (once, and after any crank or rod is moved)

Home is the pose in which every servo angle is zero: the medium hand's fingers straight and together, thumb at opposition 30, splay 20, MCP 10, IP 10 deg (decisions K3).

1. Nothing in the glove, hub switched on, no jumper on D2.
2. Hold each finger arm's ball at its home position with the dimensions of `docs/assembly.md` step 5. Hold the thumb arm's ball 63.9 mm radial of the middle knuckle line, 39.3 mm below the top of the plate and 62.5 mm behind its front edge. A printed gauge for this is not designed yet; use calipers.
3. Run `uv run python -m app.main home --home home.json --port PORT`. The controller takes the present counts as home and the app writes them to `home.json`.
4. The controller refuses a home more than 20 deg (228 counts) from mid travel on any joint. If it does, a horn is on the wrong spline: refit it (assembly step 2).

Pass `--home home.json` to every later command.

## 2. Hand size

Choose `--size M` or `--size L`: the hand model that turns servo angles into the wearer's joint angles. A hand between the two uses the nearer.

## 3. Fit check (each wearer, power off)

1. Wear the glove with the hub switched off. Run `uv run python -m app.main info --home home.json --size M --port PORT`: it prints the wearer's 13 joint angles as the glove reads them. Run it at each pose below.
2. Flat hand, fingers together: every finger's abduction, MCP and PIP should read within 5 deg of zero.
3. Fist: MCP near 90 deg and PIP near 100 deg.
4. If a finger reads wrong at both poses, its cap is misplaced: it belongs 5 mm past the PIP crease. If all fingers read wrong the same way, the deck has slid: the abduction servos belong over the knuckles.
5. Open and close slowly through the whole range and watch each arm. Nothing may touch a finger except its cap (safety S3).

## 4. Safety checks (before the first powered wear, and after any firmware change)

### Torque against current: a gate, on one servo before it is fitted

The caps rest on a model of how the XL330 turns its supply current into torque (safety S1). Measure it while the OpenRB-150 still runs its factory `usb_to_dynamixel` sketch, the USB bridge that DYNAMIXEL Wizard needs, with one servo on the hub:

1. Screw a PIP-row crank (`crank_c`) onto the horn: its ball is 19.0 mm from the servo's axis. Clamp the servo so the crank lies level with its ball on a kitchen scale, and tare the scale.
2. In DYNAMIXEL Wizard: Operating Mode 0 (current), Current Limit 1750, Torque Enable 1. Set Goal Current to 50, 100, 155, 250, 318 and 478 mA in turn and read the scale at each. Torque Enable 0.
3. The torque is the reading in kilograms × 9.81 × 0.019 m. The model gives 0.070 N·m at 155 mA, 0.100 N·m at 318 mA and 0.123 N·m (658 g) at 478 mA; the straight stall line would give a third of that at 155 mA.
4. **Gate:** at most **375 g at 155 mA** (0.07 N·m) and at most **536 g at 318 mA** (0.10 N·m). If either reads more, the servo gives more torque per milliampere than the model: do not wear the glove; put the measured curve into `servo_torque_nm` and `servo_current_ma` in `cad/parameters.py`, regenerate `firmware/config.h` and reflash. If both read less, the caps may be raised to the measured current for 0.07 and 0.10 N·m by the same route, with the readings written into decisions F1.
5. Torque Enable 0, Current Limit 155, Torque Enable 1, then ask for a Goal Current of 300 mA: the servo must refuse it (Wizard reports a Data Range Error).

### On the glove

On the bench, nothing in the glove:

| Check | Do | Expect |
|---|---|---|
| Mode | `info` | `worn cap_ma=155` |
| Cap | Enable, command 5000 mA on one joint, hold its link against a kitchen scale at a known arm | at most 0.07 N·m; at a cap, at most 11.3 N |
| Link loss | Enable, command a torque, pull the USB cable | every arm limp within 120 ms; reason `link` after reconnecting |
| Servo watchdog | Enable, command a torque, hold the controller in reset | every arm limp within about 100 ms |
| Range | Push a joint past its limit by hand while commanding a torque outward | no push outward beyond the limit |

## 5. Still to calibrate on hardware

- The position loop's gains (30 mA/deg and 0.6 mA per deg/s) are estimates.
- Torque against current is a model (safety S1) until the gate in section 4 measures it; the app's feedback currents use the same model.
- The tracker-to-deck and camera-to-deck transforms are not measured; recordings store raw poses and frames.
