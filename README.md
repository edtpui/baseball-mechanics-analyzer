# Baseball Mechanics Analyzer

**Markerless pitching, swing and ball-flight analysis from a single phone video, calibrated against laboratory motion capture.**

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY-NC-SA 4.0](https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-lightgrey.svg)](#data-and-licences)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)

[Results](#results) · [Methods](#methods) · [Limitations](#limitations) · [Getting started](#getting-started) · [Reproducing the results](#reproducing-the-results) · [Citation](#citation)

## Abstract

Marker-based motion capture is the reference method for measuring how a pitcher or hitter moves, but few players have access to
it. This project asks how much of that measurement survives when the only instrument is one phone camera, and reports the answer
metric by metric.

Three analyses share one local web application. *Pitching mechanics* and *swing mechanics* estimate pose with MediaPipe, repair
lost or misplaced limbs with a statistical motion prior learned from motion capture, detect the key events and compute 26 and 25
kinematic metrics; for swings the bat itself is followed and reconstructed in 3D. *Pitch tracking* calibrates the camera from home plate, follows the ball and reads its spin from the seams.
The mechanics analyses are calibrated on the Driveline OpenBiomechanics datasets (411 pitches from 100 pitchers and 677 swings
from 98 hitters) by passing the laboratory data through a simulated phone camera and the same code that processes real clips.

In simulated 240 fps side-on video, ball release is located with a median error of 2.8 ms and bat-ball contact with 4.2 ms. Of
the 51 metrics, 27 are rated high confidence, 13 medium and 11 low; the pitching arm speeds, body rotation at foot plant and
the timing between segments are the weakest. **These results come from simulated and synthetic video. The system has not been validated against
motion capture or radar on real footage, and the work has not been peer reviewed.**

## Contributions

- **A measured confidence for every metric.** Each is compared with the published marker-based value where one exists
  (validity) and with itself after simulated filming at 240, 120, 60 and 30 fps (reliability). The app shows the resulting rating
  beside the number.
- **Reconstruction of limbs lost to motion blur.** A motion prior (mean delivery or swing plus principal components) rejects
  impossible positions, chooses between pose passes and fills gaps. Reconstructed limbs are drawn dashed, and pitching metrics of the
  throwing arm are not reported from them.
- **The bat in 3D from one camera.** The barrel is followed through the blur and lifted to 3D with a motion model learned from
  bat markers: bat speed, attack angle, swing plane, swing length and seven more, each with its uncertainty.
- **Ball flight and seam spin from one camera**, with a stated uncertainty on every estimate.
- **Selective reporting.** Models with a cross-validated R² below 0.25, implausible values and low-rated spin fits are
  withheld rather than displayed.
- **Sourced training suggestions.** Metrics outside the typical range are matched to a library of 290 drills published by Driveline
  Baseball and Tread Athletics, each linked to its source.

## Results

### Event detection

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/event-timing-dark.svg">
  <img alt="Median absolute event timing error at 30, 60, 120 and 240 fps. Pitching release falls from 8 ms to 3 ms, foot plant from 31 to 11. Swing contact falls from 8 ms to 4 ms, foot plant from 26 to 14." src="docs/figures/event-timing-light.svg">
</picture>

**Figure 1.** Median absolute timing error on simulated side-on video. Release and contact are located within about 8 ms even at
30 fps. Foot plant and the swing's load are harder to time.

### Metric reliability

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reliability-dark.svg">
  <img alt="Correlation of each pitching and swing metric from simulated video with its clean laboratory value, at 60 and 240 fps. The same values are tabulated in the methods documents." src="docs/figures/reliability-light.svg">
</picture>

**Figure 2.** Agreement of each metric from simulated video with its value from the clean motion-capture data. Reliability is only
half of the rating: a metric can be repeatable and still differ from the laboratory's definition, as peak torso rotation speed
does (reliability 0.91, validity 0.52).

### Reconstruction of lost limbs

81 pitches were rendered at 60 fps with the throwing hand unusable, misplaced or the whole pitcher lost around release. The
prior had not seen these athletes.

| | Without repair | With repair |
|---|---|---|
| Throwing-wrist error in the overlay (median, leg lengths) | 0.57 | **0.08** |
| Release timing error (median / 90th percentile) | 33 / 75 ms | **6 / 17 ms** |
| Stride length, r with the clean clip | 0.42 | **0.98** |
| Hip-shoulder separation at foot plant, r | 0.55 | **0.86** |

### Bat path

120 lab swings filmed by a simulated phone, hitters the motion model had not seen, 240 fps, side-on.

| | Typical error | 90th percentile |
|---|---|---|
| Moment of contact | 1.2 ms | 3.2 ms |
| Bat speed | 2.0 mph | 5.0 mph |
| Attack angle | 1.6° | 3.7° |
| Vertical bat angle | 2.2° | 5.8° |
| Swing length | 0.2 ft | 0.5 ft |

On the one real clip checked by hand, the end of the barrel was off by a median of 2 cm.

### Ball flight

54 synthetic clips held out from tuning, 18 per camera position, at 60, 120 and 240 fps.

| RMS error | Behind the pitcher | Beside the release | Behind home plate |
|---|---|---|---|
| Release velocity | 1.3 mph | 1.1 mph | 1.4 mph |
| Induced vertical / horizontal break | 1.4 / 0.7 in | 0.8 / 0.6 in | 1.4 / 0.5 in |
| Plate location, side / height | 0.3 / 0.9 in | 0.5 / 0.7 in | 0.3 / 1.0 in |

Velocity errors fell within one stated standard deviation in 80% of clips and within two in all of them.

### Performance models

Five-fold cross-validation grouped by athlete, on simulated 240 fps clips, using video metrics with height and weight.

| Target | MAE | R² | MAE, height and weight only | Shown in the app |
|---|---|---|---|---|
| Pitch velocity | 3.1 mph | 0.32 | 3.7 mph | yes |
| Elbow varus torque | 10.7 N·m | 0.46 | 11.8 N·m | yes |
| Bat speed (when the bat was not followed) | 3.3 mph | 0.28 | 3.5 mph | yes |
| Exit velocity | 5.4 mph | 0.12 | 5.7 mph | no |

Mechanics add little to body size here. That is a negative result, and the reason these estimates should be read as rough.

Full tables, event definitions and further experiments: [pitching mechanics](docs/pitching-mechanics.md),
[pitch tracking](docs/pitch-tracking.md), [swing mechanics](docs/swing-mechanics.md).

## Methods

```mermaid
flowchart LR
  V[Phone video] --> P[Pose estimation<br/>MediaPipe]
  P --> R[Tracking repair<br/>motion prior]
  R --> E[Event detection]
  E --> M[Kinematic metrics]
  M --> O[Percentiles, confidence,<br/>coaching notes and drills]
  L[Driveline<br/>motion capture] --> S[Simulated<br/>phone video]
  S --> C[Calibration, reference<br/>and confidence]
  L --> R
  C --> E
  C --> O
```

1. **Pose estimation.** MediaPipe Pose Landmarker (BlazePose [2]) gives 2D and pelvis-centred 3D landmarks for every frame.
2. **Tracking repair.** Where limbs are lost, extra passes are run on a brightened crop, and the motion prior selects between
   them and reconstructs what is still missing.
3. **Events.** Pitching: peak knee height, foot plant, maximum layback and release. Swing: leg lift, load, foot plant and contact.
4. **Metrics.** Geometric definitions that are identical for video and laboratory data.
5. **Calibration.** The 360 Hz laboratory joint centres are resampled to phone frame rates, given drifting noise and
   blurred-out limbs, projected through a camera at a random tripod position and analysed by the same code. Percentiles, confidence
   ratings and event timing are derived from these clips.
6. **Ball flight.** Camera pose is solved from home plate and taped distances. A nine-parameter constant-acceleration trajectory is
   fitted through it, active spin is estimated from the movement with the lift model of Nathan [3], and seam spin by matching a 3D seam
   curve to each ball image.

## Limitations

- **No field validation.** Simulation only approximates blur, occlusion, lens distortion and pose-model bias, so every accuracy
  figure is a best case. Two real pitching clips have been checked by hand. The swing pipeline has been run on one real
  clip, without a bat sensor to compare with, and pitch tracking has not been compared with radar.
- **Reference population.** The athletes are mostly college players. Youth players, and game swings, sit outside the reference
  group.
- **Frame rate matters.** At 30 and 60 fps, fast segments are partly reconstructed: what pitchers typically do, not a
  measurement of this one.
- **Not medical advice.** Elbow torque is a model estimate driven mostly by body size. It is not an injury-risk assessment.
- **Drills are not outcomes.** Nothing here measures whether a drill changes a metric.

Each methods document lists the limitations specific to that analysis.

## Getting started

The app runs locally. Video never leaves the machine; the only network call is an optional written report, which sends numbers
to the Anthropic API when a key is set and the button is pressed.

The data and models are not in the repository. These steps download them (about 75 MB for pitching and 290 MB unpacked for hitting)
and build the reference bundles, which takes roughly 15 to 25 minutes. Commands are for Windows PowerShell and Python 3.14.

```powershell
git clone https://github.com/edtpui/baseball-mechanics-analyzer.git
cd baseball-mechanics-analyzer
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest httpx
.\.venv\Scripts\python.exe scripts\fetch_assets.py
.\.venv\Scripts\python.exe scripts\build_reference.py
.\.venv\Scripts\python.exe scripts\swing_fetch_assets.py
.\.venv\Scripts\python.exe scripts\swing_build_reference.py
.\.venv\Scripts\python.exe scripts\bat_build_reference.py
.\run.ps1                      # http://127.0.0.1:8091
```

With the assets built, `docker compose up -d --build` serves the same app on `127.0.0.1:3202`. See the
[development notes](docs/development.md) for Docker, optional settings, the interface and the code layout.

**Filming, in short:** slow motion (240 fps if possible), a tripod, no zoom or panning, the whole body in frame, one pitch or swing per
clip, and the camera side-on at hip to waist height. Pitch tracking uses a different position. Full protocols:
[pitching](docs/pitching-mechanics.md#filming), [pitch tracking](docs/pitch-tracking.md#filming),
[swing](docs/swing-mechanics.md#filming).

## Reproducing the results

| Result | Source |
|---|---|
| Pitching validity, reliability, event timing and models | `scripts/build_reference.py` |
| Swing validity, reliability, event timing and models | `scripts/swing_build_reference.py` |
| Bat path errors | `scripts/bat_build_reference.py` |
| Figures 1 and 2 | `scripts/make_figures.py` (needs `matplotlib`) |
| Synthetic ball-flight clips | `tests/flight_synth.py`, used by `tests/test_flight.py` |

Downloads are checked against SHA-256 hashes, and the reference builds use a fixed random seed. The one-off comparisons (limb repair and
the 54-clip ball-flight set) were run during development and are reported here, but have no single script in the repository.

```powershell
$env:PYTHONUTF8 = '1'; .\.venv\Scripts\python.exe -m pytest
```

## Data and licences

- **Code:** [MIT](LICENSE).
- **Motion-capture data:** Driveline OpenBiomechanics [1], CC BY-NC-SA 4.0 with additional exclusions for professional sports
  organisations and financial-analysis firms ([terms](https://openbiomechanics.org/#terms)). It is not redistributed here. Reference
  bundles and models built from it inherit those terms, so the working app is for non-commercial use.
- **Pose models:** MediaPipe, Apache-2.0.
- **Drills:** described in this project's own words and linked to Driveline Baseball or Tread Athletics. Neither is
  affiliated with this project.

## Citation

GitHub's *Cite this repository* button reads [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{pui_baseball_mechanics_analyzer_2026,
  author  = {Pui, Ethan},
  title   = {Baseball Mechanics Analyzer: markerless pitching, swing and ball-flight analysis from phone video},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/edtpui/baseball-mechanics-analyzer}
}
```

Please also cite the OpenBiomechanics Project if you use results derived from its data.

## References

1. Driveline Baseball Research and Development, and K. Boddy. *The OpenBiomechanics Project (OBP)*. Dataset.
   <https://github.com/drivelineresearch/openbiomechanics>
2. V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang and M. Grundmann. *BlazePose: On-device Real-time Body Pose
   tracking*. 2020. [arXiv:2006.10204](https://arxiv.org/abs/2006.10204)
3. A. M. Nathan. *The effect of spin on the flight of a baseball*. American Journal of Physics 76(2), 119-124, 2008.
   [doi:10.1119/1.2805242](https://doi.org/10.1119/1.2805242)
