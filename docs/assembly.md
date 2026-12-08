# Assembly

Print list and quantities: `stl/manifest.csv`. Bought parts: `bom/bom.csv`. Wiring: `docs/wiring.md`. Do step 0 before printing anything.

## 0. Measure the bought parts

These dimensions in `cad/parameters.py` are nominal: the XL330 drawing could not be read when the design was made. Measure one servo and one ball link, correct the numbers, then run `uv run python cad/build_all.py` and `uv run pytest`.

| Parameter | Nominal | Measure |
|---|---|---|
| `XL330.w, h, d` | 20 x 34 x 26 mm | the case |
| `XL330.shaft_from_end` | 9.5 mm | output axis to the near end of the 34 mm side |
| `XL330.horn_d`, `horn_t` | 16 mm, 3 mm | horn diameter; how far it stands above the case, which is as deep as a horn screw may reach below the part |
| `XL330.horn_pcd` | 11 mm | pitch circle of the horn's four screw holes |
| `BALL_LINK_D`, `BALL_STANDOFF` | 7 mm, 3 mm | ball-link body diameter; mounting-face to ball-centre standoff (all 16 studs share `BALL_STANDOFF`, with M2 threaded shank length `<= 2.5 mm` — trim any longer 3–5 mm stud shanks flush to 2.5 mm so all 16 mounting faces have 0.0 mm bare thread protrusion: 2.5 mm finger-cap fins, 3.0 mm cranks, and 5.0 mm bosses on `link1`, `idler`, and `thumb_swivel`) |
| `OPENRB_HOLES`, `PHB_HOLES` | 60 x 19.5 mm, 42 x 30 mm | mounting-hole spacing and diameter of the controller (66 x 25 mm, M2) and the hub (57 x 48 mm, M3; the hub ships with M3 plastic supporters and rivets, while `cuff` provides M3 heat-set insert bosses for M3x6 screws) |
| XL330 rear JST EH connector & X3P bend clearance | not yet modelled | connector location on the servo's rear face (`-Z_servo`), rear cable-channel exit, and plugged X3P cable bend radius. **Do not print `deck` or `thumb_carriage` before measuring this and adding cable-exit cutouts** (`GLOVE1-CAD-5`, `README.md`) |

## 1. Print

PETG, 0.4 mm nozzle, 0.2 mm layers, four perimeters. Flat plates (`link1`, `idler`, `coupler`, cranks) lie `-X` face down on the bed; `thumb_swivel` lies `-Y` (or `+Y`) side flat on the bed with no supports; stepped `link2` prints `+X` face down on bed supports under its 3 mm stepped coupler arm and `thumb_link2` prints `-X` beam face down on bed supports under its 1.5 mm stepped horn hub. Print `rack_cover` upside down, posts up, on supports from the bed: its camera tab stands 16 mm and its tracker boss 3.5 mm (plus integral 3.5 mm locating pin) above the roof, so the roof's top face is printed over them. Print finger caps (`saddle_{M,L}`) with the distal `+Z` end ring on the bed (`-Z` up) and `thumb_saddle_{M,L}` with the flat `+Y` IP-servo bed on the bed (`-Y` up), both with supports. `standin_hand_M` is TPU 95A, back of the hand on the bed, and is needed only for execution mode. A medium hand needs the `_M` parts, a large hand the `_L` parts; everything else is common.

### Print orientations

| Part(s) | Material | Orientation on build plate | Supports | Structural / fit note |
|---|---|---|---|---|
| `deck` | PETG | Bottom face (`-Y`, counterbores) on bed, pocket rims up | None | Front middle-abd rim sits flush on plate (`94.25 mm`); 0.2 + 0.2 mm sequential counterbore bridges need no support |
| `a_clamp` | PETG | Side face (`-Z` or `+Z`) flat on bed | None | Continuous XY perimeters through leg-to-bar corners (avoids Z-layer shear at legs) |
| `rack_cover` | PETG | Upside down (`+Y` camera tab/boss down, posts up) | Bed supports under roof and tracker boss | Camera tab stands 16 mm and tracker boss 3.5 mm (+ integral 3.5 mm locating pin) above roof |
| `carriage` | PETG | Side face (`-X` or `+X`) flat on bed | Bed supports under mast (`h = 8.25 mm`) and upper horn-plate half | Continuous XY perimeters through mast-to-plate neck (still blocked on stress: see `README.md`) |
| `link1`, `idler`, `coupler` | PETG | Flat (`-X` face) on bed | None | Continuous XY perimeters along bending span; `+X` stud bosses on `link1`/`idler` grow upward with zero overhangs |
| `link2` | PETG | Flat (`+X` main-beam face) on bed | Bed supports under stepped coupler arm (`h = 3.0 mm`) | 59 mm bending blade lies flat on plate with continuous XY perimeters; coupler arm steps 3.0 mm to `X = -1.75` |
| `crank_b`, `crank_c`, `crank_ip` | PETG | Flat (`-X` face) on bed | None | Round bore walls and strong crank arm |
| `thumb_carriage` | PETG | Base underside (`-Y`) flat on bed, lips up | None | Flat horn seat; clean stop lips and tie slots |
| `thumb_link1` | PETG | Flat (`-X` face) on bed, servo frame walls and side tie slots up | None | Continuous XY perimeters along arm; zero wall overhangs; 3.6 mm Z-span recessed channel bridges need no support |
| `thumb_link2` | PETG | Flat (`-X` beam face) on bed | Bed supports under stepped horn hub (`h = 1.5 mm`) | Thickened 4.0 mm beam seats 291 mm² flat on bed; 5.5 mm tip thrust collar (1.55 mm walls around `M2_CLEAR`) grows upward with zero overhangs |
| `thumb_swivel` | PETG | Side face (`-Y` or `+Y`) flat on bed | None | Pure 2D XZ L-profile (109 mm² bed contact, zero overhangs) with continuous XY perimeters around the L-corner and 5.0 mm tapped M2 stud boss |
| `saddle_M`, `saddle_L` | PETG | Distal `+Z` cap end ring (`Z = +19.0`) flat on bed (`-Z` up) | Bed supports under fin tip and 10 mm vertical strap-slot roofs | Seats 48-53 mm² end ring flat on bed with circular bore vertical |
| `thumb_saddle_M`, `thumb_saddle_L` | PETG | Flat IP-servo bed top face (`+Y`) on bed (`-Y` up) | Bed/tree supports under raised thumb cap and `+Z` swivel pivot boss | 1117-1203 mm² flat bed adhesion; recessed underside cable-tie channels face upward and print cleanly without support |
| `thumb_ip_link_M`, `thumb_ip_link_L` | PETG | Flat (`-X` face) on bed | None | Continuous XY perimeters through pin boss and strap tab; 10 mm Z-span strap slot bridges cleanly between end walls |
| `thumb_ip_coupler_M`, `thumb_ip_coupler_L` | PETG | Flat (`-X` or `+X` face) on bed | None | Continuous XY perimeters along link span |
| `cuff` | PETG | Underside (`-Y`) flat on bed, board bosses up | None | Smooth closed face against forearm |
| `arm_adapter` | PETG | Side face (`-X` or `+X`) flat on bed | Yes (bed supports under cantilevered tongue, flange, and gussets) | Continuous XY perimeters tie the tongue, gussets, and flange across the cantilever bending root without Z-delamination (do not print on the flange `-Z` face, which puts layer seams straight across the root) |
| `standin_hand_M` | TPU 95A | Back of hand (`+Y` dorsal face) flat on bed | None | Flexure webs print flat along XY (execution-mode redesign pending: see `README.md`) |

### Fastener and dowel lengths

| Joint | Qty | Fastener / dowel | Stack & engagement note |
|---|---|---|---|
| `a_clamp` to `deck` | 2 | **M2x6** socket-head screw (from below into 1.5 mm deck counterbore) | 1.5 mm remaining plate -> 4.5 mm into 5.0 mm blind hole (3.0 mm M2 insert); head protrudes 0.5 mm into 3 mm foam |
| `rack_cover` to `deck` (worn) | 4 | **M3x6** socket-head (or button-head) screw (from below into 1.5 mm deck counterbore) | 1.5 mm remaining plate -> 4.5 mm into 5.0 mm blind hole (4.0 mm M3 insert); socket head protrudes 1.5 mm into 3 mm foam (1.5 mm foam margin) |
| `arm_adapter` + `deck` to `rack_cover` (execution) | 4 | **M3x10** socket-head screw (from below `arm_adapter`, deck foam removed) | 3.5 mm adapter + 3.0 mm deck = 6.5 mm stack -> 3.5 mm into 4.0 mm M3 insert (1.5 mm bottom clearance) |
| `arm_adapter` flange to robot arm | 4 | **M6x12** socket-head screw | 6.0 mm flange -> 6.0 mm into ISO 9409-1-50-4-M6 robot flange threads |
| Carriages & thumb links to XL330 horns | 20 | **M2x6** horn screw + **2 x M2 flat washer** (0.3 mm each) | 2.5 mm plate + 0.6 mm washers -> 2.9 mm into 3.0 mm horn (clear of case) |
| Cranks & `thumb_carriage` to XL330 horns | 32 | **M2x6** horn screw + **1 x M2 flat washer** (0.3 mm) | 3.0 mm plate + 0.3 mm washer -> 2.7 mm into 3.0 mm horn (clear of case) |
| `OpenRB-150` on `cuff` | 4 | **M2x6** screw into M2 tapped PETG bosses | Blind bosses leave 1.5 mm closed floor against forearm |
| `U2D2 Power Hub` on `cuff` | 4 | **M3x6** screw into M3 heat-set inserts (4.0 mm) | Blind bosses leave 2.0 mm closed floor against forearm |
| VIVE Tracker on `rack_cover` | 1 | **1/4-20 x 3/8 in** button-head screw (from below) | 9.5 mm screw through 6.0 mm roof+boss stack -> 3.5 mm thread engagement (`<= ISO 1222 4.5 mm` max); integral Ø3.8 x 3.5 mm locating pin engages tracker socket |
| Shoulder, elbow, coupler, thumb IP pivots | 14 | **3 mm stainless dowel**: 10 mm (3x shoulder), 9 mm (3x elbow), 5 mm (6x finger coupler), 6 mm (2x thumb IP) | Press-fit in carriage shoulder; running fit elsewhere, retained with thin CA on one plate only (5 mm finger-coupler dowels engage >= 2.0 mm in both plates and keep >= 0.50 mm clearance to `link1` regardless of seating side) |
| Thumb 3-DoF spherical swivel (`thumb_swivel` + `thumb_link2` tip) | 2 | **M2x12** socket-head screw + **5 x M2 flat washer** (0.3 mm) + **2 x M2 hex nut** | Axis 1 (`thumb_swivel` on `thumb_saddle` `+Z` boss): M2x12 + 3 washers + 2 jammed M2 nuts (thin CA on nut threads only); Axis 3 (`thumb_link2` 5.5 mm tip collar): M2x12 + 2 thrust washers into M2 radial ball-link stem (free 360° axial spin) |
| All 16 ball-joint studs (`crank_b`, `crank_c`, `link1`, `idler`, `saddle_{M,L}`, `thumb_swivel`) | 16 | **M2 ball stud** (`BALL_STANDOFF = 3 mm`, shank `<= 2.5 mm`) | 6 cranks (3.0 mm plate), 3 `link1` + 3 `idler` + 1 `thumb_swivel` (5.0 mm bosses), 3 finger caps `saddle_{M,L}` (2.5 mm fin): trim any longer shank flush to 2.5 mm for 0.0 mm bare thread protrusion across all 16 faces |

Press M3 inserts into the four cover posts and the four power-hub bosses on `cuff`, and M2 inserts into the two legs of `a_clamp`. A cover post leaves 0.7 mm of plastic round its insert (an open decision, see the README): press each one slowly and square, and a post that splits means a new cover. Attach the deck's 3 mm foam pad to its underside with removable hook-and-loop strips rather than permanent glue so it comes off cleanly when `arm_adapter` bolts flush under the deck for execution mode. Line the caps and saddles with foam split to 1 mm, the ring finger's cap with foam split to 1.5 mm: the caps are made for the index and middle fingers, whose middle phalanx is 0.5 mm larger in radius than the ring finger's in both hand models.

## 2. Servos

1. Give each servo its id (`docs/wiring.md`, servo bus), with the OpenRB-150 as the USB bridge before the glove's sketch is flashed. Mark it on the case.
2. With DYNAMIXEL Wizard, turn every servo to 2048 counts (mid travel), then switch torque off. From here a horn is turned by hand only to line up its holes with the part that goes on it, and never more than 45 deg either way: a horn's four holes repeat every 90 deg, so one position always lies within 45 deg, and the controller refuses a home further than 50 deg from mid travel (`docs/calibration.md` section 1).
3. Seat the three abduction servos (ids 1, 4, 7) in their pockets over the knuckles, horn up, short end forward. Seat the swing servo (id 10) between its rails on the radial edge, horn outward. Screw `a_clamp` down over them with two **M2x6** screws from below into `deck`'s underside counterbores. *(Hold: `deck` currently seals the abduction servos' rear faces inside 5 mm solid rims with 0.25 mm clearance and zero cable-exit cutouts; update pockets after step-0 measurement of the XL330 JST EH plugs before printing `deck` — `GLOVE1-CAD-5`.)*
4. Leave the six rack servos (front row ids 2, 5, 8; back row 3, 6, 9) out of their pockets until their cranks are on (step 4): in each row the horns face each other, the cranks 13 mm or less apart, and no screwdriver reaches a crank's screws once its neighbour is in.

## 3. Finger arms (three)

1. Press a 3 mm dowel, cut to 10 mm, into the carriage's shoulder boss. Slide the idler on one side and link 1 on the other. They must turn freely.
2. Pin link 2 to link 1 at the elbow with a 9 mm dowel. Pin the coupler to the idler's arm and to link 2's arm with 5 mm dowels, seated inside the 5.5 mm stack (flush on `coupler`'s inboard `+X` face or centred — either way preserving >= 0.50 mm clearance to `link1`). Retain each dowel with a drop of cyanoacrylate on one plate only.
3. Screw a ball stud (`BALL_STANDOFF = 3 mm`, shank `<= 2.5 mm`, trim longer shanks flush to 2.5 mm) into the 5.0 mm tapped boss at the tip of link 1's drive arm (`+X` side), into the 5.0 mm tapped boss at the tip of the idler's arm (`-X` side, both pointing away from the mast), and into the inner (`-X`) fin face of each of the three finger caps (`saddle_M` / `saddle_L`, 2.5 mm fin, seated flush with 0.0 mm bare thread protrusion past the `+X` face so adjacent finger caps clear in all poses). Thread a 12 mm M2 stud into the tip of link 2 and a ball link onto it. The stud's hole runs along the 2.5 mm plate and leaves 0.4 mm of plastic either side (an open decision, see the README): hold the tip flat between the vise's jaws while the stud goes in, then clamp the link flat in the vise with 15 mm of its tip standing out and, with a luggage scale on the ball link, pull 30 N along the link and push 11 N across its face: twice what a stalled arm can put along a link 2, and the most the worn cap can put across one, which is where the thin walls are. Reprint a link whose tip whitens, splits or loosens. This pull checks a print; it is not a margin: the worn cap puts up to 10.8 N across a link 2, an execution cap 15.4 N and a stall 33 N, and the 0.4 mm walls and link 2's bending past its elbow hub are open (C24, README). Until the owner settles them, do not wear the glove with torque on.
4. Screw the carriage to the abduction servo's horn with the horn's M2x6 screws, two M2 flat washers (0.3 mm each) under each head: the carriage is 2.5 mm thick and the horn 3 mm, so a bare 6 mm screw would reach 0.5 mm past the horn into the case and drag the output. The carriage points straight along its finger's lane, with the horn turned to the nearest position where the holes line up (step 2.2).

## 4. Rack and pushrods

Make six pushrods from M2 threaded rod with a ball link on each end. Lengths are ball centre to ball centre:

| Finger | MCP rod (front row to link 1) | PIP rod (back row to idler) |
|---|---|---|
| Index | 67.0 mm | 91.5 mm |
| Middle | 70.1 mm | 94.6 mm |
| Ring | 65.0 mm | 89.5 mm |

Fit each crank on the bench, one rack servo at a time, before the servo goes into its pocket. With the servo at mid travel (step 2.2) and torque off, put a ball stud (`BALL_STANDOFF = 3 mm`, shank `<= 2.5 mm` — flush inside the 3.0 mm crank arm with 0.0 mm bare thread protrusion toward the servo case) in the tip of its crank (`crank_b` front row, `crank_c` back row), pointing away from the servo body, and screw the crank to the horn with the horn's M2x6 screws, one M2 flat washer (0.3 mm) under each head: the crank is 3 mm thick and the horn 3 mm, so a bare screw would end on the case. Turn the horn by hand only to the nearest position where its holes line up with the crank leaning as it does at home: upright is along the servo's long side towards its shaft end; the front-row cranks lean 13.5 deg (middle 19.8 deg) back from upright and the back-row cranks 15.3 deg (middle 7.4 deg) forward. Snap the rod's crank end onto the ball. Then stand the servo in its pocket, shaft end up, horn facing as the pocket allows, and snap the rod's other end onto its arm's ball. A crank put on a hole position out is 90 deg out, and the software home refuses it (`docs/calibration.md` section 1): take that servo out again to move it.

Fit `rack_cover` over the rack with four **M3x6** screws from below through `deck`'s underside counterbores (worn mode; do not use M3x8, which bottoms in the 5.0 mm post hole); its pads hold the six servos down. Execution mode swaps these for **M3x10** screws under `arm_adapter`. *(Hold: adjacent rack crank Ø7 mm ball links `index_B`/`middle_B` and `middle_C`/`ring_C` currently sit 7.00 mm apart with **0.00 mm** clearance during curl/fist, and `ring_B` clears `servo_middle_mcp` by 0.55 mm in the worst reachable pose; hold printing `deck`/`rack_cover` until rack X spacing is widened — `GLOVE1-CAD-4`.)*

## 5. Home

The home pose of each finger arm puts its ball at these dimensions (medium hand, measured from the top face of the deck plate and its front edge):

| Arm | Ball centre above the plate | Ball centre ahead of the front edge |
|---|---|---|
| Index | 2.8 mm | 24.3 mm |
| Middle | 2.8 mm | 31.2 mm |
| Ring | 2.8 mm | 22.3 mm |

The elbows then stand 32 to 40 mm above the plate and 81 to 86 mm ahead of its edge. If an arm is off by more than 2 mm with its ball held at these dimensions, a rod is the wrong length: adjust it (a crank one hole position out is 90 deg out, not 2 mm). Final home is taken in software, one arm at a time (`docs/calibration.md` section 1).

## 6. Thumb arm

Each thumb part goes on its horn with the arm at the thumb's home pose (`docs/calibration.md` section 1), at the nearest hole position (step 2.2).

1. Screw `thumb_carriage` to the swing servo's horn, one washer under each head as in step 4: its bed is 3 mm thick. Lay the shoulder servo (id 11) on its bed, horn towards the arm, and tie it down lengthwise with two 200 mm cable ties threaded through the front (`-Z`) and rear (`+Z`) bed slots behind the horn face (passing the flat bottom runs through the gap under the mounted carriage, where clearance is 1.80 mm to `servo_thumb_yaw` and 0.80 mm to `deck`). Position both cable-tie locking heads/buckles on the **top (`+Y`) face** over the shoulder servo with tails trimmed flush — never underneath `thumb_carriage`, where a locking head fouls `servo_thumb_yaw` and jams against `deck`.
2. Screw `thumb_link1` to the shoulder horn, with two M2 flat washers under each screw head as in step 3.4 (it is 2.5 mm thick there too). Seat the elbow servo (id 12) in the frame at its far end, horn through the plate, and tie it down with two 200 mm cable ties routed as flat planar XY loops through the two recessed `-X` channels and `±Y` side slots inside the servo's body span (`Z = 44.5` and `53.5 mm`, clear of the horn and `thumb_link2`). Position both locking heads/buckles on the **outer rear (`+X`) face** of the elbow servo with tails trimmed flush so only the flat 1.2 mm strap sits inside the recessed `-X` channels. On `thumb_link2`'s 5.5 mm tip thrust collar, slip an **M2x12** socket-head screw + one 0.3 mm DIN 125 M2 washer into the open screw-head window, push it forward (`+Z`) through the `2.4 mm` clearance bore and a second 0.3 mm thrust washer, and thread the 16th M2 radial ball link onto the screw so the ball centre sits at `64.0 mm` from the elbow with `~0.2 mm` free axial play (retain the ball-link thread with a drop of thin CA on the thread only, leaving the screw free to spin 360° in the thrust collar). Screw `thumb_link2` to the elbow horn with two washers under each screw head as for `thumb_link1`.
3. On the thumb saddle: tie the IP servo (id 13) lengthwise to the bed, long end towards the thumb tip, horn on the back of the thumb, using two 200 mm cable ties threaded through the `-Z` and `+Z` bed slots and seated flat inside the two 1.3 mm recessed underside channels (both ties sit outside the servo's flat footprint and clear the IP horn, `crank_ip`, `thumb_ip_link`, and its 10 mm tip strap down to `thumb_ip = -3 deg`). Position both locking heads/buckles on the **top (`+Y`) face** of the IP servo with tails trimmed flush — never inside the 1.3 mm underside channels, where a buckle would protrude below the bed toward `thumb_ip_link`. Screw `crank_ip` to its horn, one washer as in step 4. Pin `thumb_ip_coupler` to the crank and to `thumb_ip_link` with 6 mm dowels, retaining each dowel with a drop of cyanoacrylate on one plate only (as in step 3.2). Mount `thumb_swivel` on `thumb_saddle`'s `+Z` pivot boss using an **M2x12** socket-head screw from `-Z`, three 0.3 mm DIN 125 M2 washers (under head, between `thumb_swivel` and `thumb_saddle`, and under nut), and two jammed M2 hex nuts on the `+Z` side (thin CA on the nut threads only, leaving `thumb_swivel` free to pivot smoothly around `+Z`). Screw the 16th M2 ball stud (`BALL_STANDOFF = 3 mm`, shank `<= 2.5 mm`, into `thumb_swivel`'s 5.0 mm tapped boss) pointing toward the ball centre.

## 7. Wear

1. Thread a 20 mm strap through each pair of deck slots (wrist, palm) and two through the cuff. Thread 10 mm one-wrap through each finger cap's slots and over its dorsal crown, through the thumb saddle's cap slots and across its 4 mm dorsal crown tunnel under the IP servo bed, and through the tip link's slot.
2. Mount the OpenRB-150 controller on `cuff`'s four M2 bosses with M2x6 screws and the U2D2 Power Hub on `cuff`'s four M3 insert bosses with M3x6 screws. Wire as `docs/wiring.md`.
3. Put the deck on the back of the hand with the abduction servos over the knuckles. Strap the wrist, then the palm (the strap comes up through the thumb web). Strap the cuff on the forearm.
4. Strap each cap on the middle phalanx, 5 mm past the PIP crease, fin towards the knuckle. Snap each arm's ball link onto its cap. Do the same for the thumb saddle on the proximal phalanx and the tip link over the thumb tip; close the thumb tip link's 10 mm one-wrap on the palmar side of the thumb so extra overlap bulk stays off the dorsal tab (the raised IP-servo bed still clears a 3 mm two-layer overlap by >= 0.58 mm down to `thumb_ip = -3 deg`).
5. Bolt the tracker to the rack cover with a 1/4-20 x 3/8 in button-head screw from below, engaging the integral Ø3.8 x 3.5 mm locating pin in the tracker's socket, and check that it sits flat on its boss. Do not bolt the camera to the tab: with its two threads at mid-height (assumed: its drawing was not read) it hangs 8.5 mm below the cover there, in the path of the index and middle fingers' back-row pushrods (an open decision, see the README).

## Execution mode

Take the glove off. Remove the deck's 3 mm foam pad so `arm_adapter` sits flush against the deck's underside. Put `arm_adapter` under the deck and fasten it with four **M3x10** screws through `arm_adapter` (3.5 mm) and `deck` (3.0 mm) into the cover-post M3 inserts — do not reuse the shorter worn-mode M3x6 cover-post screws, which cannot reach the inserts through the 6.5 mm stack. Bolt `arm_adapter`'s flange to the robot arm with four M6x12 screws on the 50 mm circle. **Execution-mode hold on `standin_hand_M` (`GLOVE1-CAD-10`):** do not print or strap `standin_hand_M` yet — its flat dorsal thumb puts `thumb_yaw` at +36.1 deg (19.1 deg past the +17 deg firmware limit) and its square-prism fingers (corner radius 11.3 mm) cannot seat inside circular `saddle_M` caps (`r_in` = 9.0 mm); wait for the owner's `standin_hand_M` redesign. Fit the D2 jumper; the 3 A fuse stays. Remove the jumper and refit the deck foam and worn-mode M3x6 screws before anyone wears the glove again.
