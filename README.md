# Baseball Mechanics Analyzer

Three analyses in one local web app: pitching mechanics, pitch tracking and swing mechanics.


**Pitching mechanics:** upload a phone video of one pitch and get back a skeleton overlay, the four key positions (peak knee
height, foot plant, max layback, release), 26 mechanics metrics with percentiles against 411 pitches from
100 Driveline pitchers, the kinematic sequence, model estimates of velocity and elbow torque, and a
coaching summary (rule-based, or written by Claude if an API key is set).

**Pitch tracking** measures the ball instead of the body: from a slow-motion clip filmed
from just behind the pitcher, aimed at the catcher (as PitchLab films), it gives release and plate velocity, induced vertical and horizontal break, release point,
plate location, and spin (rate, axis, efficiency and gyro from the seams; tilt and active spin from the
movement). See [Pitch tracking](#pitch-tracking-velocity-movement-and-spin).

**Swing mechanics:** upload a phone video of one swing for the hitting counterpart of the pitching analysis,
compared with 677 swings from 98 Driveline hitters. See [Swing mechanics](#swing-mechanics).

Everything runs locally: pose estimation is MediaPipe on the CPU, and the web app is FastAPI plus plain
HTML/JS. The only network call is the optional Claude report, which sends numbers, never the video.

## The interface

One app with three tabs (Pitching mechanics, Pitch tracking, Swing mechanics) and the reference pages. The
look follows the Hallmark *Console* theme: a graphite ground (a light paper version when the system is in
light mode), hairline sections instead of stacked boxes, and measured values (readings, frames, timings,
chart ticks) in a monospaced face. Two colours keep fixed meanings: **amber is a person** (the primary
button, the active tab, the video playhead, an event you edited) and **cool blue is the instrument** (an
event the analysis detected, chart series, where a metric falls on its distribution). On a result page the
headline figure (estimated velocity, bat speed or release speed) is set large at the top of the readings.

The theme names Host Grotesk and Atkinson Hyperlegible Mono but does not load them, so the app makes no font
requests; the system sans and monospace stand in. The styles are `pitchlab/static/tokens.css` (colours, type,
spacing), `base.css` (resets and accessibility defaults) and `app.css` (the screens); `app.css` opens with the
Hallmark stamp, and `.hallmark/log.json` records the redesign.

**First visit:** a one-minute tour explains the three tools, how to film and what to fill in; the first finished result
opens a second one on how to read it. Each shows once per browser (localStorage `bma-tour-intro`, `bma-tour-results`); the
header's **Tour** button replays the one for the page you are on.

**Recommended drills:** pitching and swing results end with drills for every number outside the middle half of the lab
group on the side that is usually a fault. Each gets three, then a drill that already appeared further up is removed and named
instead. Numbers rated low are included after the reliable ones, under a "Low confidence" warning. When an area rests on an
event that was estimated, or on foot plant below 100 fps, it says to check that event first. The 290 drills in
`pitchlab/drill_library.json` all come from Driveline Baseball or Tread Athletics, reworded, with a link to where each is taught
and whether the source names that purpose (`stated`) or it was inferred. For the few numbers with under three drills, the
rest are borrowed from the closest related fault and say so. The matching is in `pitchlab/drills.py`; it runs when a result
is opened, so older analyses have it too. Neither organisation is affiliated with this project, and nothing here measures
whether a drill changes a metric.

## Run it

```powershell
.\run.ps1                      # http://127.0.0.1:8091
```

First-time setup, if `.venv` or `assets\` is missing:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart mediapipe==1.2.3 numpy scipy pandas scikit-learn joblib imageio-ffmpeg anthropic pytest httpx
.\.venv\Scripts\python.exe scripts\fetch_assets.py        # Driveline data (sha256-checked) + pose models, ~75 MB
.\.venv\Scripts\python.exe scripts\build_reference.py     # calibration, validation, reference, models (~5 min)
.\.venv\Scripts\python.exe scripts\swing_fetch_assets.py      # Driveline hitting data (sha256-checked), ~290 MB unpacked
.\.venv\Scripts\python.exe scripts\swing_build_reference.py   # hitting reference and models (5-9 min)
```

Optional: copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` to enable the Claude report
(model `claude-opus-5-5`, server-side refusal fallback enabled). Each report is generated only when you
click the button and is billed to that key.

## Docker (tailnet)

```powershell
docker compose up -d --build                      # container "pitching-analyzer" on 127.0.0.1:3202
tailscale serve --bg --https=8444 http://127.0.0.1:3202   # once; persists across reboots
```

Tailnet devices then use `https://<your-machine>.<your-tailnet>.ts.net:8444`. The container listens on
localhost only; it is not on the LAN and there is no Funnel. Analyses live in the `pitchlab_data`
volume, separate from the local `data\` folder used by `run.ps1`. Optional settings go in `.env`
(`PITCHLAB_PASSWORD` turns on a login prompt, `ANTHROPIC_API_KEY` enables Claude reports). Run
`docker compose up -d` again after changing it. `docker build --target test .` runs the test suite in the
Linux image. To stop sharing: `tailscale serve --https=8444 off`.

## Filming (pitching mechanics)

- Slow motion: 240 fps if possible, 120 fps minimum. At 30/60 fps the arm at release is a blur.
- Tripod; no zooming or panning. Foot plant, stride and momentum are measured against the still image.
- Side-on from the arm side (third-base side for a right-hander), camera square to the mound-home line,
  about hip height. Straight behind also works but loses stride length and momentum.
- Whole body in frame from leg lift through follow-through; one pitch per clip.
- If a slow-motion clip was exported to play slowed down, enter the real capture rate (e.g. 240) on upload.

## How it works

1. **Pose:** MediaPipe Pose Landmarker (full / heavy / lite) gives 2D image landmarks and pelvis-centred 3D
   landmarks for every frame.
2. **Tracking repair** (`tracking.py`, `motion_prior.py`), because at 30-60 fps the pose model loses the fastest limbs or
   puts them on another limb with high confidence:
   - *Extra passes.* If limbs are missing, collapsed or jumping around the delivery, the heavy pose model is run twice
     more over that stretch, on a brightened crop around the pitcher, forwards and backwards. The passes fail on
     different frames.
   - *Motion prior.* A statistical model of the whole body's movement (mean motion plus 40 principal components, learned
     from the Driveline pitches) is fitted to everything that was tracked. It finds the pitch in the clip, the throwing
     hand and the camera angle, picks the pass and left/right labelling that is a body making this motion, and drops
     positions no pitching body could be in, whatever confidence the pose model gave them.
   - *Reconstruction.* What is still missing is filled with the motion the prior expects, corrected by how this pitcher
     differs from it in the frames next to the gap. Positions that were seen are not replaced by the prior.
     Reconstructed limbs are **dashed** in the overlay and in the charts. Throwing-arm metrics are not reported from
     them, and body metrics that rest mostly on them are rated low.
   - The prior plays at the pitcher's own tempo (0.55 to 1.25 of the lab athletes'), and an arm that is clearly seen and
     moves smoothly is kept however unusual its slot. An extra pass that locked on to a bystander is ignored.
   - Clips the prior does not recognise fall back to swap repair and straight-line bridging of short gaps.

   Joints are then low-pass filtered (12 Hz body, 18 Hz arms).
3. **Lab frame:** the stride at foot plant sets the direction to home. A square camera keeps the image axis
   instead; left-handers are mirrored so every formula assumes a right-hander. A camera more than 20 degrees off square
   is analysed as angled, with a note.
4. **Events:** when the camera is square to the arm side and sees the arm, release is when the throwing hand passes 0.40 leg lengths in front of the shoulder interpolated between frames. From any other angle, or
   when the arm is blurred, release is timed by the motion prior from the whole body, and marked *estimated* if the arm was
   not seen. Peak knee
   height is the highest knee point before that. Foot plant is the first frame after peak knee height at
   which the lead ankle is slow and has arrived where it sits planted at release. In side-on video the
   lead heel and toe are used too: the same test on them finds the touch-down (heel or toe, whichever
   lands first), and foot plant is Driveline's median 19 ms from first contact to full weight after it,
   if that comes first - MediaPipe's ankle point sits on the lower shin and keeps creeping forward while
   the shin rolls over the planted foot. Max layback is the peak
   external rotation between foot plant and release (skipping frames where the elbow is bent less than
   30 degrees: the rotation angle is taken from the forearm and is undefined with a straight arm), or 31 ms
   before release (Driveline median) when the arm is blurred through layback - layback angles are then not
   reported.
5. **Metrics** are geometric definitions (`pitchlab/metrics.py`), identical for video and for the
   Driveline data.
6. **Reference** (`scripts/build_reference.py`): the same code runs on Driveline's 360 Hz joint centres
   after simulating phone video. That means resampling to 240/120/60/30 fps, per-frame plus slowly drifting
   joint noise, an arm blurred out for 15-120 ms around release and reconstructed by a prior that has not seen that
   athlete, pelvis-centring, the app's filter, and a perspective camera at a random tripod position
   for the image tracks. A clip is ranked against pitches simulated at its own frame rate. Percentiles, confidence ratings, event calibration and the models all come from
   these simulated clips.

## Accuracy (measured on the Driveline data)

**Validity** is this app's definition at Driveline's own events, compared with Driveline's published
marker-based value. **Reliability** is the same metric from simulated video with the app's own event
detection, compared with the clean value. Metrics with validity ≥ 0.7 are shown on Driveline's scale
(linear mean/SD mapping). Low-confidence metrics are displayed but never drive coaching findings.

| Metric | Validity r | Reliability r (240 / 120 / 60 / 30 fps) | Confidence at 240 fps |
|---|---|---|---|
| Stride length | 0.87 | 0.96 / 0.96 / 0.94 / 0.94 | high |
| Stride direction | 0.98 | 0.89 / 0.92 / 0.87 / 0.84 | high |
| Lead knee flexion at foot plant | – | 0.82 / 0.84 / 0.74 / 0.72 | high |
| Lead knee flexion at release | – | 0.98 / 0.96 / 0.94 / 0.91 | high |
| Lead knee extension, contact to release | 0.97 | 0.87 / 0.87 / 0.79 / 0.73 | high |
| Peak pelvis speed toward home | 0.66 | 0.95 / 0.92 / 0.90 / 0.89 | medium |
| Pelvis rotation at foot plant | 0.81 | 0.48 / 0.47 / 0.37 / 0.25 | low |
| Torso rotation at foot plant | 0.75 | 0.54 / 0.49 / 0.38 / 0.27 | low |
| Hip-shoulder separation at foot plant | 0.83 | 0.81 / 0.79 / 0.73 / 0.54 | high |
| Peak hip-shoulder separation | 0.82 | 0.95 / 0.92 / 0.90 / 0.83 | high |
| Trunk forward tilt at foot plant | 0.83 | 0.66 / 0.68 / 0.60 / 0.40 | medium |
| Trunk forward tilt at release | 0.91 | 0.97 / 0.95 / 0.91 / 0.84 | high |
| Trunk side tilt at release | 0.81 | 0.92 / 0.88 / 0.80 / 0.71 | high |
| Shoulder abduction at foot plant | 0.86 | 0.84 / 0.78 / 0.71 / 0.68 | high |
| Shoulder horizontal abduction at foot plant | 0.91 | 0.84 / 0.80 / 0.71 / 0.60 | high |
| Shoulder external rotation at foot plant | 0.80 | 0.53 / 0.48 / 0.36 / 0.32 | low |
| Elbow flexion at foot plant | 0.96 | 0.80 / 0.83 / 0.73 / 0.63 | medium |
| Max shoulder external rotation (layback) | 0.82 | 0.89 / 0.80 / 0.80 / 0.49 | high |
| Elbow flexion at max layback | 0.99 | 0.72 / 0.64 / 0.50 / 0.35 | medium |
| Arm slot | 0.92 | 0.97 / 0.97 / 0.93 / 0.75 | high |
| Peak pelvis rotation speed | 0.93 | 0.81 / 0.73 / 0.69 / 0.61 | high |
| Peak torso rotation speed | 0.52 | 0.91 / 0.85 / 0.81 / 0.72 | low |
| Peak elbow extension speed | 0.94 | 0.56 / 0.36 / 0.41 / 0.22 | low |
| Peak shoulder internal rotation speed | 0.58 | 0.43 / 0.14 / 0.08 / -0.09 | low |
| Pelvis-to-torso peak timing | 0.31 | 0.66 / 0.55 / 0.52 / 0.46 | low |
| Foot plant to release | – | 0.30 / 0.37 / 0.22 / 0.15 | low |

Event timing on simulated side-on video, median / 90th-percentile absolute error (the throwing arm blurred out of tracking around
release in 10% / 35% / 70% / 90% of clips at 240 / 120 / 60 / 30 fps):

| Event | 240 fps | 120 fps | 60 fps | 30 fps |
|---|---|---|---|---|
| Release | 2.8 / 8 ms | 2.8 / 11 ms | 5.6 / 17 ms | 8.4 / 19 ms |
| Max layback | 2.8 / 8 ms | 5.5 / 14 ms | 5.6 / 17 ms | 11.1 / 22 ms |
| Foot plant | 11.1 / 39 ms | 13.9 / 42 ms | 19.4 / 58 ms | 30.6 / 81 ms |
| Peak knee height | 7.0 / 21 ms | 8.4 / 25 ms | 11.1 / 28 ms | 13.9 / 36 ms |

Badly degraded 60 fps clips, before and after the tracking repair (81 pitches through a virtual camera; from 35 ms before release
to 120 ms after it the throwing hand was unusable, put on the glove with high confidence, or the whole pitcher was lost; the
priors had not seen the athletes):

| | Before | After |
|---|---|---|
| Throwing-wrist error in the overlay (leg lengths, median) | 0.57 | 0.08 |
| Release, median / 90th percentile | 33 / 75 ms | 6 / 17 ms |
| Max layback, median / 90th percentile | 25 / 47 ms | 6 / 19 ms |
| Stride length, r with the clean clip | 0.42 | 0.98 |
| Hip-shoulder separation at foot plant, r | 0.55 | 0.86 |

With 2.5 s of standing before such a delivery and the hand set to auto (59 pitches), release landed within 50 ms in 37% of clips
before and 100% after; the throwing hand was right in 69% and 100%. From cameras that are not square to the arm side, release
timing went from 11-54 ms off (median, by angle; 3-11 ms from straight behind) to 4-8 ms.

Models (5-fold cross-validation grouped by athlete, scored on simulated 240 fps clips):

| Target | Inputs | MAE | R² | Guessing the mean | Height + weight only |
|---|---|---|---|---|---|
| Pitch velocity | video metrics | 3.3 mph | 0.20 (hidden in app) | 3.8 mph | – |
| Pitch velocity | video metrics + height/weight | 3.1 mph | 0.32 | 3.8 mph | 3.7 mph |
| Elbow varus torque | video metrics | 15.6 N·m | -0.06 (hidden in app) | 15.6 N·m | – |
| Elbow varus torque | video metrics + height/weight | 10.7 N·m | 0.46 | 15.6 N·m | 11.8 N·m |

Predictions with cross-validated R² below 0.25 are not shown as numbers, nor any prediction below 45 fps. Values outside
anything the reference pitchers produce are withheld as tracking failures.

## Limitations

- All accuracy numbers above come from **simulated** video built from lab data. Real phone footage adds
  motion blur, occlusion and pose-model bias (MediaPipe's 3D depth in particular) that the simulation only
  approximates, so treat the ratings as best case.
- The reference group is 100 pitchers, mostly college (314 of 411 pitches), 70-94 mph. Youth pitchers sit
  outside it.
- Foot plant from the heel/toe touch-down is checked on real clips only (two so far, both within a frame of
  the foot going flat): the Driveline data has no foot markers, so the simulation cannot measure it. The
  19 ms from contact to full weight is Driveline's median; half of its pitchers take 14-28 ms.
- Reconstructed positions are what pitchers typically do between the frames that were seen, not a measurement of this
  pitcher. On the one real clip checked by hand (night, 60 fps), the reconstructed wrist was typically about 0.11 leg
  lengths from the visible hand (median over 15 frames), and up to 0.47 in the single fastest frame. Filming at
  120-240 fps in daylight measures it instead.
- The prior covers 0.40 s before release to 0.16 s after it. Beyond that the overlay follows the best pose pass.
- A slow-motion clip with normal-speed parts (a ramp) must be trimmed to the slowed part before entering a capture rate.
- Elbow torque is a model estimate driven mostly by body size, not a measurement. It is not a medical or
  injury-risk assessment.
- One pitcher in frame works best. With several people, the largest person in the first detection is
  tracked.

## Pitch tracking (velocity, movement and spin)

### Filming

- **Just behind the pitcher (recommended, PitchLab's set-up):** tripod 3-6 ft behind the rubber and 1-2 ft
  to the throwing-arm side, about chest high, upright (portrait) or landscape, aimed at the catcher so
  **home plate is in the picture**. The ball is large and sharp as it leaves the hand, which is where the
  spin is read, and the release is usually seen.
- **Keep filming until the ball is in the glove.** From behind, the ball flies straight away from the lens
  and is too small to size over its far half; the catch fixes the far end of the
  flight, the release the near end. Measure how far behind the back tip of the plate the glove or net is and enter it
  (*Behind the plate*); without it 2 +- 2 ft is assumed. Choose *No catcher* if nothing stops the ball at the plate.
- **Beside the release** (tripod 5-8 ft to the arm side, level with the rubber, aimed down the line) also works about as well.
- **Measure where the camera stands** with a tape: lens height above the ground, how far ahead of the front
  edge of the rubber along the line to home (negative behind it), and how far to the side of the
  mound-plate line. From up close the rubber is usually out of the picture and the plate is a thin sliver
  (about 40 x 3 px from behind the pitcher), too small to place the camera on its own, so these three
  numbers stand in for the rubber.
- **Behind home plate** (on the line to the mound, 10-15 ft back, 4-6 ft high) also works with no tape:
  mark the plate and the rubber instead. Spin is then read near the plate, where the ball is smaller.
- Home plate (and, behind the plate, the rubber) must be visible in at least one frame. No zoom, panning
  or tripod movement during the clip.
- **240 fps** and **1080p**. Seam spin needs 240 fps and the ball at least ~14 px across; at 120 fps you get
  velocity and movement, and the spin axis and active spin from the movement only. At 720p the plate is only ~25 px wide; its outline is still
  matched, with a focal-length error of about 1% instead of 0.6%. A 60 fps clip is accepted: on synthetic clips the ball was
  found in 18 of 18, without seam spin.
- Daylight and a fast shutter: the ball has to stand out from what is behind it.
- One pitch per clip; at most 10 s at 240 fps (trim on upload otherwise).

### Using it

1. **Pitch tracking -> New pitch**: upload the clip with the pitching distance (60 ft 6 in, 54, 50 or 46),
   throwing hand, what is behind the plate (a catcher, a glove or net at a measured distance, or nothing) and, optionally,
   zone height, pitcher height and altitude.
2. **Mark the field**: click the five corners of home plate (any order) on the people-removed background
   or on any frame, zoomed in, and enter the taped camera position (height, ahead of the rubber, to the
   side). Filmed from behind the plate, click the two front corners of the rubber instead (the tape is then
   optional). *Check marks* solves the camera and draws the plate, rubber and strike zone over the picture;
   check that the reported camera position matches the tape. Marks from an earlier clip filmed from the
   same tripod position can be copied instead. Any change to the marks, tape, distance, mound or catcher has to be checked
   again before *Analyze pitch* is available; the values on this page are the ones the analysis uses.
3. **Analyze pitch** (20-60 s): tracer video, numbers with one-SD uncertainties, strike-zone plot, and the
   seam fit (each ball crop with the fitted seam drawn on its stitches) for checking the spin by eye.
4. If the release is marked *not seen*, step the tracer to the frame where the ball leaves the hand and use
   **Set release here**: that turns the measurement into time of flight over a known distance. A frame that
   cannot be the release is refused and the result is kept.

### How it works (`pitchlab/flight/`)

1. **Camera** (`geometry.py`): focal length and pose from the marks (every assignment of clicks to corners
   is tried) and, when given, the taped camera position as a prior (height +-1.5 in, ground position +-3 in),
   then refined coarse-to-fine until the rendered outlines of the plate (and rubber) line up with the
   picture - hundreds of edge pixels instead of a few clicks, which matters because a 1 px error on a
   far object 40 px wide is a 2.5% error in every speed. The outline model is the exact
   area of the thin plate, blurred by the picture's own sharpness. Outlines under 20 px are not refined, and a fit
   whose marks miss by more than 3 px RMS is refused.
2. **Ball** (`detect.py`, `blob.py`, `track.py`, `measure.py`): blobs that differ from the static background
   inside the projected pitching corridor; chains of them that move smoothly; the chain that fits as a pitch
   (30-110 mph toward the plate, from the mound, through the zone area; anything motionless is rejected).
   Every frame is then re-measured where the fit predicts the ball: centre and size from half-level
   crossings of its outer edge on 48 radial lines and a circle fit (shading-, seam- and blur-tolerant); balls under about
   11 px are centred with a shaded disc of the expected size. Brightness changes are corrected by the median of per-pixel
   ratios, which a moving pitcher does not disturb, and two pieces of a flight separated by the pitcher's body are joined.
   A result that is not a possible pitch is refused, never shown.
3. **Flight** (`trajectory.py`): the nine-parameter constant-acceleration model (PITCHf/x) fitted through
   the calibrated camera. One camera cannot tell a pitch from a scaled copy of it about the lens, so the
   scale comes from the release distance (pitching distance minus extension) when the ball is seen leaving
   the hand, from the ball's apparent size (with a shared systematic factor, prior 0.97 +- 5%), and from drag.
   Filmed from behind the release, the far end is anchored the same way at the catch: when the track stops
   inside the picture, before the video does, within 7 ft of the glove by the unanchored fit, its last point
   is taken as just short of the glove: at the measured distance +- 0.5 ft, or 2 +- 2 ft behind the plate's back tip.
   Movement is TrackMan-style: release to the front of the plate, relative to a spinless pitch. Tilt and an
   active-spin estimate come from the Magnus acceleration (Nathan's 2008 lift model, about +-20%).
   Uncertainties combine the fit covariance with refits for 32 calibration samples and the uncertainty of the release time
   (the ball is first measured about 10 ms plus half a frame after it leaves the hand) or of an assumed extension.
4. **Spin** (`spin.py`): each large, sharp ball image becomes a seam map (darkness against a fitted shading
   surface, plus redness); 6000 orientations of a 3D seam curve are scored against it; frame-to-frame
   relative rotations (with the seam's 180-degree symmetries) vote for an angular velocity, refined jointly
   over up to 20 frames with the camera's view direction for each frame. Fits rated low are not shown.

### Accuracy (synthetic clips only)

There is no real footage with radar or tracking-unit truth in this repository, so every number below comes
from synthetic clips (`tests/flight_synth.py`: drag-and-Magnus flight, a ray-traced seamed ball whose seam shape and
stitching differ from the estimator's, a moving pitcher, sensor noise, H.264 4:2:0). They are a best case for the method,
not a field validation. The final check set was 54 clips not used for tuning: 18 per camera position at 240, 120 and
60 fps, both hands, five pitch types, 46 to 60.5 ft, random light, blur, drag, extension and catch depth (0.5-3.5 ft), with
clicks off by 0.8 px, tape height by 1 in and tape ground position by 2 in (one SD).

| Errors on 54 synthetic clips (1080p) | Behind the pitcher (plate + tape) | Beside the release (plate + tape) | Behind home plate (plate + rubber) |
|---|---|---|---|
| Focal length, RMS | 0.6% | 0.6% | 0.1% |
| Release velocity, median / RMS | 1.2 / 1.3 mph | 0.7 / 1.1 mph | 0.7 / 1.4 mph |
| IVB / HB, RMS | 1.4 / 0.7 in | 0.8 / 0.6 in | 1.4 / 0.5 in |
| Plate location side / height, RMS | 0.3 / 0.9 in | 0.5 / 0.7 in | 0.3 / 1.0 in |
| Extension, RMS | 0.7 ft | 0.7 ft | 0.5 ft |
| Seam spin at 240 fps, worst rate / axis error shown | 0.8% / 2 degrees (4 of 6 shown) | 0.5% / 4 degrees (6 of 6) | 1.2% / 5 degrees (6 of 6) |

All 54 gave a result; version 0.1 gave one for 43, with a velocity RMS of 3.1 mph on those against 1.3 now. Velocity errors were
within one stated SD in 80% of the clips and within two in all of them. By frame rate the velocity RMS was 1.7 mph at 240 fps, 1.0 at
120 and 0.8 at 60.

Velocity and spin figures from other apps (PitchLab included) are estimates too, so a side-by-side on real pitches shows
agreement, not error. A camera raised well behind the pitcher (5 m back, 2.6 m up) is not recommended: +1.2, +0.8 and
+4.2 mph on three test clips, with extension off by up to 4 ft, and about +10 mph on one tuning clip.

### Limitations

- Not validated on real footage. Real clips add rolling shutter (a few milliseconds of skew between the
  top and the bottom of the frame), lens distortion, autofocus and exposure changes, scuffed or printed
  balls, and backgrounds the ball blends into.
- Indoor facilities add LED flicker at 240 fps and other balls in flight in neighbouring tunnels; the
  tracker keeps the one chain that flies from the mound through the zone, but none of this is simulated.
- The ball's apparent size runs a few percent small when its lower half is in shadow; 3% is assumed, and without a seen
  release the velocity rests on that size, hence the wider uncertainty.
- Seam spin needs 240 fps (unambiguous below a quarter turn per frame: 3600 rpm at 240 fps) and a close,
  sharp ball; logos and dirt on the ball are not modelled.
- From behind the pitcher, the speed leans on where the glove takes the ball (2 +- 2 ft behind the plate unless measured, about
  1 mph per foot). A pitch that gets past the catcher and is lost within about 7 ft of that point, or a net whose distance was
  not entered, shifts it; the result says when the catch was used. With *No catcher* it rests on the ball's size alone.
- Filmed from behind home plate, a ball that stays in line with the pitcher's arm for the first moments may be picked up late
  without a warning; one test clip read 7 mph fast that way. If the release frame looks late, use **Set release here**.
- From the release, the camera's scale rests on the taped position and a small, foreshortened plate: the focal length is good
  to about 0.6% at 1080p and 1% at 720p, and a tape error of a few inches still moves the result.
- Air density comes from the altitude entered (sea level by default); temperature and humidity are ignored.

## Swing mechanics

Upload a phone video of one swing (**Swing mechanics -> New swing**) and get back a skeleton overlay, the four
key positions (leg lift, load, foot plant, contact), 25 mechanics metrics with percentiles against 677 swings
from 98 Driveline hitters, the kinematic sequence, hand speed, model estimates of bat speed and exit velocity,
and a coaching summary. It uses the same pose model, filtering and job queue as the pitching analysis; events,
metrics, models and coaching rules are the swing's own (`pitchlab/swing/`), with its own reference bundle
built from Driveline's hitting data (`assets/swing/`).

### Filming

- Slow motion: 240 fps if possible, 120 fps minimum. At 30/60 fps the hands blur through contact.
- Tripod; no zooming or panning. The stride, foot plant and forward move are measured against the still image.
- Side-on from the open side: facing the hitter's chest from across the plate (first-base side for a
  right-handed hitter, third-base side for a left-hander), camera square to the pitcher-plate line, about
  waist height. Straight behind the catcher also works but loses stride length and the forward move.
- Whole body in frame from the stance through the follow-through; one swing per clip. Netting or people
  between the camera and the hitter confuse the pose model.
- If a slow-motion clip was exported to play slowed down, enter the real capture rate (e.g. 240) on upload.

### How it works

1. **Pose:** MediaPipe Pose Landmarker (full / heavy / lite) gives 2D image landmarks and pelvis-centred 3D
   landmarks for every frame.
2. **Tracking repair:** the same extra passes, motion prior and reconstruction as for pitching (see above), with a prior learned
   from the Driveline swings. Without it, left/right swaps are repaired (both hands sit on the bat, so arms are judged by the
   elbows) and short gaps bridged. Joints are low-pass filtered (12 Hz body, 18 Hz arms).
3. **Batting side:** a right-handed hitter turns counter-clockwise seen from above, a left-hander clockwise;
   hips and shoulders turn about 100 degrees each, which the 3D pose shows whichever way the camera faces. The
   striding foot decides if the turn is unclear. A setting that contradicts a clear turn is overridden (the
   pose model may have mirrored the body), as the pitching analysis does with the throwing arm.
4. **Lab frame:** the stride at foot plant sets the direction to the pitcher. A square camera keeps the image
   axis instead; left-handers are mirrored so every formula assumes a right-hander.
5. **Events:**
   - *Contact* is the weighted mean of three timings: the motion prior's, the peak hand speed (about 60 ms before contact) and
     the peak shoulder-rotation speed (about 40 ms before), each plus its calibrated offset. The hands are timed in the image
     when the camera is square side-on and in 3D from any other angle. Hands that were blurred are left out, and contact is
     marked *estimated*.
   - *Foot plant*: the front foot is down flat - after the stride, the lead ankle is slow and back at its
     planted height (side-on) or position (behind).
   - *Load*: the maximum hip coil (most closed pelvis rotation) before foot plant.
   - *Leg lift*: the highest lead-knee point, when the knee then drops at least 0.06 leg lengths.
6. **Metrics** are geometric definitions (`pitchlab/swing/metrics.py`), identical for video and for the Driveline data.
7. **Reference** (`scripts/swing_build_reference.py`): the same code runs on Driveline's 360 Hz joint centres after
   simulating phone video: resampling to 240/120/60/30 fps, per-frame plus slowly drifting joint noise,
   pelvis-centring, the app's filter, hands blurred out around contact and reconstructed by a prior that has not seen that hitter, and a perspective camera at a random tripod
   position. Percentiles, confidence ratings, event calibration and the models all come from these clips.

### What the Driveline data showed

Three findings from the lab data shaped the event definitions:

- Driveline's POI angles labelled `hs` are taken at the maximum hip coil: pelvis rotation at our load event
  matches `pelvis_angle_hs_z` with r = 0.99 (means -25.3 vs -25.1 deg). The load metrics are validated there.
- Driveline's POI foot-plant ("launch position") values are taken at an instant that matches neither the
  published `fp_100_time` force-plate event (pelvis rotation r = 0.35) nor a foot-flat definition (r = 0.69),
  whereas slow-changing quantities agree well (rear elbow r = 0.88). Foot-plant metrics therefore carry no
  validity check and are rated on reliability alone.
- The force-plate instant (100% body weight on the front plate) cannot be seen on video: some hitters land and
  shift their weight 100-270 ms later with the foot still. Detecting it from video gave 23 ms median error and
  pelvis-rotation-at-foot-plant reliability of r = 0.09, so foot plant is defined kinematically instead (front
  foot down flat, a median 11 ms before `fp_100`).

### Accuracy (measured on the Driveline data)

**Validity** is this app's definition at the true events, compared with Driveline's published marker-based
value where Driveline measures the same thing at the same instant ("–" = no such value). **Reliability** is the
same metric from simulated side-on video with the app's own event detection, compared with the clean value.
Confidence combines both (high: reliability and validity ≥ 0.8; medium: ≥ 0.6). Low-confidence metrics are
displayed but never drive coaching findings. Values are always shown as measured, never rescaled onto
Driveline's scale: a rescale makes a table value disagree with the time-series chart next to it, and would put
related metrics (for example peak separation and separation at foot plant) on different scales. The
validation page lists both means where the scales differ.

| Metric | Validity r | Reliability r (240 / 120 / 60 / 30 fps) | Confidence at 240 fps |
|---|---|---|---|
| Stride length | – | 0.98 / 0.97 / 0.95 / 0.94 | high |
| Stride direction | – | 0.96 / 0.95 / 0.92 / 0.89 | high |
| Peak lead knee bend in the stride | 1.00 | 0.99 / 0.99 / 0.98 / 0.97 | high |
| Lead knee flexion at foot plant | – | 0.85 / 0.80 / 0.72 / 0.62 | high |
| Lead knee flexion at contact | – | 0.94 / 0.91 / 0.88 / 0.81 | high |
| Lead knee extension, foot plant to contact | – | 0.88 / 0.83 / 0.75 / 0.63 | high |
| Forward move: peak pelvis speed | 0.69 | 0.88 / 0.84 / 0.82 / 0.81 | medium |
| Hip coil at load | 0.99 | 0.98 / 0.96 / 0.93 / 0.92 | high |
| Shoulder coil at load | 0.75 | 0.94 / 0.91 / 0.89 / 0.85 | medium |
| Pelvis rotation at foot plant | – | 0.63 / 0.56 / 0.47 / 0.35 | medium |
| Shoulder rotation at foot plant | – | 0.74 / 0.66 / 0.44 / 0.32 | medium |
| Hip-shoulder separation at foot plant | – | 0.70 / 0.64 / 0.62 / 0.53 | medium |
| Peak hip-shoulder separation | 0.72 | 0.95 / 0.93 / 0.89 / 0.84 | medium |
| Pelvis rotation at contact | – | 0.94 / 0.93 / 0.90 / 0.85 | high |
| Forward tilt at load | 0.81 | 0.98 / 0.97 / 0.95 / 0.94 | high |
| Peak side bend | 0.90 | 0.99 / 0.98 / 0.97 / 0.95 | high |
| Rear elbow flexion at foot plant | – | 0.84 / 0.76 / 0.71 / 0.56 | high |
| Rear elbow height at foot plant | – | 0.78 / 0.73 / 0.65 / 0.56 | medium |
| Lead elbow flexion at contact | – | 0.91 / 0.88 / 0.82 / 0.80 | high |
| Peak pelvis rotation speed | 0.96 | 0.79 / 0.71 / 0.68 / 0.63 | medium |
| Peak shoulder rotation speed | 0.53 | 0.88 / 0.82 / 0.80 / 0.78 | low |
| Peak lead arm speed | 0.94 | 0.80 / 0.76 / 0.73 / 0.79 | high |
| Peak hand speed | 0.66 | 0.85 / 0.81 / 0.76 / 0.77 | medium |
| Pelvis-to-shoulder peak timing | – | 0.51 / 0.42 / 0.40 / 0.29 | low |
| Foot plant to contact | – | 0.50 / 0.50 / 0.36 / 0.32 | low |

Peak shoulder rotation speed is low because the shoulder joints ride on the shoulder blades: the shoulder line
turns faster than Driveline's thorax segment (mean 1,210 vs 915 deg/s). Peak hand speed is compared with
Driveline's Blast-style hand speed, which is absolute rather than relative to the pelvis.

Event timing on simulated side-on video, median / 90th-percentile absolute error (the hands blurred out of tracking
around contact in a share of clips that grows as the frame rate drops):

| Event | 240 fps | 120 fps | 60 fps | 30 fps |
|---|---|---|---|---|
| Contact | 4.2 / 12 ms | 5.6 / 14 ms | 8.3 / 17 ms | 8.3 / 19 ms |
| Foot plant | 13.9 / 50 ms | 13.9 / 53 ms | 19.4 / 69 ms | 26.4 / 81 ms |
| Load (max hip coil) | 19.4 / 96 ms | 25.0 / 114 ms | 27.8 / 136 ms | 33.3 / 186 ms |
| Leg lift | 23.6 / 65 ms | 25.0 / 75 ms | 25.0 / 81 ms | 30.6 / 94 ms |

From behind the catcher, contact times to 5.6 / 14 ms at 240 fps and 8.3 / 17 ms at 60; foot plant is weaker there
(p90 81-94 ms), so ratings and percentiles are kept per camera view as well as per frame rate.

With the hands lost from 100 ms before contact to 40 ms after it, contact is timed from the body (49 hitters the prior had not
seen): median / 90th percentile 11 / 22 ms at 30 fps, 8 / 22 at 60 and 6 / 17 at 120. It used to land in the follow-through,
167-189 ms late, without a warning.

The load error has a long tail because the hips
often sit near maximum coil for a while; the values measured there change little, as the reliability of the
load metrics shows.

Models (5-fold cross-validation grouped by athlete, scored on simulated 240 fps clips):

| Target | Inputs | MAE | R² | Guessing the mean | Height + weight only |
|---|---|---|---|---|---|
| Bat speed at contact | video metrics | 4.0 mph | -0.09 (hidden in app) | 3.8 mph | – |
| Bat speed at contact | video metrics + height/weight | 3.3 mph | 0.28 | 3.8 mph | 3.5 mph |
| Exit velocity | video metrics | 6.0 mph | -0.04 (hidden in app) | 5.8 mph | – |
| Exit velocity | video metrics + height/weight | 5.4 mph | 0.12 (hidden in app) | 5.8 mph | 5.7 mph |

Predictions with cross-validated R² below 0.25 are not shown as numbers.

### Limitations

- All accuracy numbers above come from **simulated** video built from lab data. Real phone footage adds motion
  blur, occlusion (the bat, cage netting) and pose-model bias (MediaPipe's 3D depth in particular) that the
  simulation only approximates, so treat the ratings as best case. The full pipeline has not yet been run on
  real swing footage: the tests render Driveline swings into MediaPipe-format landmarks, and the one real
  pose-model run in the suite is a clip with no person in it.
- From behind the catcher, contact timing leans on MediaPipe's depth estimate for the hands and shoulders,
  which is noisier on real footage than in the simulation. Film side-on when you can.
- A camera 12-20 degrees off square is corrected for (those ratings drop a level); beyond 20 degrees rotation angles are
  not reported.
- A slow-motion clip uploaded without its capture frame rate is refused when the hands move at less than half a hitter's
  usual speed; 60 fps footage played at 30 is close enough to a slow swing that it is mostly only warned about.
- Peak hand speed is measured relative to the pelvis and converted to mph with the height you enter; it is not
  a bat-sensor reading. The bat itself is not tracked.
- The reference group is 98 hitters, mostly college (517 of 677 swings), hitting machine pitches at about
  65 mph from 40 ft. Youth hitters and game swings sit outside it.
- Bat speed and exit velocity estimates are weak: the mechanics add little to height and weight, and exit
  velocity depends on contact quality that body motion cannot show. Estimates with cross-validated R² below
  0.25 are not shown as numbers.
- One hitter in frame works best. With several people, the largest person in the first detection is tracked.

## Data licence

The Driveline OpenBiomechanics data is CC BY-NC-SA 4.0, with additional exclusions for professional sports
organisations and financial-analysis firms (https://openbiomechanics.org/#terms). This project uses it for
non-commercial analysis. Anything built on the reference bundle or the models inherits those terms.
MediaPipe models are Apache-2.0.

## Layout

```
pitchlab/            analysis package + FastAPI server (server.py) + static web UI (static/)
  pose.py            MediaPipe landmarker over a video
  tracking.py        extra pose passes, choice between them, reconstruction of lost limbs (pitching and swing)
  motion_prior.py    the statistical model of a delivery / swing behind it
  preprocess.py      swap repair, handedness, camera angle, lab frame
  storage.py         crash-safe JSON files, one lock per analysis
  events.py          release / peak knee height / foot plant / max layback
  kinematics.py      angle and rotation time series
  metrics.py         the 26 metric definitions
  driveline.py       Driveline loader + phone-video simulation
  reference.py       percentiles, display mapping, confidence
  model.py           velocity / elbow-torque models
  coaching.py        rule findings + Claude report
  drills.py, drill_library.json  which number gets which drills, and the sourced drill library
  pipeline.py, jobs.py, render.py, video_io.py
  flight/            pitch tracking: geometry (camera), detect/blob/track/measure (ball), trajectory, spin,
                     render (tracer, seam strip), pipeline, jobs, api (routes under /api/flights)
  static/flight.js   pitch-tracking pages (list, upload, field marking, results)
  swing/             swing mechanics: preprocess, events, kinematics, metrics, driveline, reference, model,
                     coaching, render, pipeline, jobs, api (routes under /api/swings)
  static/swing.js    swing pages (list, upload, results, hitting reference)
  static/drills.js, tour.js   the drills section and the first-visit tour
  static/tokens.css, base.css, app.css   the Console theme's tokens, the base rules, the screens
scripts/             fetch_assets.py, build_reference.py (pitching); swing_fetch_assets.py, swing_build_reference.py
tests/               pytest suite (synthetic skeletons, virtual-camera Driveline clips, API, rendering;
                     flight_synth.py renders synthetic ball-flight clips for test_flight.py;
                     test_swing_*.py and swing_synthetic.py cover the swing analysis)
assets/              downloaded data, models and the built reference (gitignored)
data/analyses/       uploads and results, one folder per analysis (gitignored)
data/flights/        pitch-tracking uploads and results, one folder per pitch (gitignored)
data/swings/         swing uploads and results, one folder per swing (gitignored)
assets/swing/        Driveline hitting data and the hitting reference (gitignored except manifest.json)
```

## Tests

```powershell
$env:PYTHONUTF8 = '1'; .\.venv\Scripts\python.exe -m pytest
```

The camera tests render Driveline pitches through a virtual camera into MediaPipe-format landmarks and
check that the video path reproduces the lab metrics. That covers right- and left-handers, side and behind
views, angled cameras, a wrong handedness setting, and slow-motion capture rates; the swing tests do the same
with Driveline swings (left- and right-handed hitters, a wrong batting side, depth noise on the hands). The Claude call is tested
against a fake client, so it makes no API requests.
