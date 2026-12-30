# Pitching mechanics: methods and results

[Back to the README](../README.md)

## Filming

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
(linear mean/SD mapping). Low-confidence metrics are displayed but never drive coaching findings. They can still lead to a recommended drill, which then carries a warning.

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
