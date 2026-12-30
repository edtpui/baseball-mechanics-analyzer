# Swing mechanics: methods and results

[Back to the README](../README.md)

Upload a phone video of one swing (**Swing mechanics -> New swing**) and get back a skeleton overlay, the four
key positions (leg lift, load, foot plant, contact), 25 mechanics metrics with percentiles against 677 swings
from 98 Driveline hitters, the kinematic sequence, hand speed, model estimates of bat speed and exit velocity,
and a coaching summary. It uses the same pose model, filtering and job queue as the pitching analysis; events,
metrics, models and coaching rules are the swing's own (`pitchlab/swing/`), with its own reference bundle
built from Driveline's hitting data (`assets/swing/`).

## Filming

- Slow motion: 240 fps if possible, 120 fps minimum. At 30/60 fps the hands blur through contact.
- Tripod; no zooming or panning. The stride, foot plant and forward move are measured against the still image.
- Side-on from the open side: facing the hitter's chest from across the plate (first-base side for a
  right-handed hitter, third-base side for a left-hander), camera square to the pitcher-plate line, about
  waist height. Straight behind the catcher also works but loses stride length and the forward move.
- Whole body in frame from the stance through the follow-through; one swing per clip. Netting or people
  between the camera and the hitter confuse the pose model.
- If a slow-motion clip was exported to play slowed down, enter the real capture rate (e.g. 240) on upload.

## How it works

1. **Pose:** MediaPipe Pose Landmarker (full / heavy / lite) gives 2D image landmarks and pelvis-centred 3D
   landmarks for every frame.
2. **Tracking repair:** the same extra passes, motion prior and reconstruction as for [pitching](pitching-mechanics.md#how-it-works), with a prior learned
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

## What the Driveline data showed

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

## Accuracy (measured on the Driveline data)

**Validity** is this app's definition at the true events, compared with Driveline's published marker-based
value where Driveline measures the same thing at the same instant ("–" = no such value). **Reliability** is the
same metric from simulated side-on video with the app's own event detection, compared with the clean value.
Confidence combines both (high: reliability and validity ≥ 0.8; medium: ≥ 0.6). Low-confidence metrics are
displayed but never drive coaching findings. They can still lead to a recommended drill, which then carries a warning. Values are always shown as measured, never rescaled onto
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

## Limitations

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
