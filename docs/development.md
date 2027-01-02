# Development notes

[Back to the README](../README.md)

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

## Docker (tailnet)

```powershell
docker compose up -d --build                      # container "baseball-mechanics-analyzer" on 127.0.0.1:3202
tailscale serve --bg --https=8444 http://127.0.0.1:3202   # once; persists across reboots
```

Tailnet devices then use `https://<your-machine>.<your-tailnet>.ts.net:8444`. The container listens on
localhost only; it is not on the LAN and there is no Funnel. Analyses live in the `pitchlab_data`
volume, separate from the local `data\` folder used by `run.ps1`. Optional settings go in `.env`
(`PITCHLAB_PASSWORD` turns on a login prompt, `ANTHROPIC_API_KEY` enables Claude reports). Run
`docker compose up -d` again after changing it. `docker build --target test .` runs the test suite in the
Linux image. To stop sharing: `tailscale serve --https=8444 off`.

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
  swing/bat*.py      the bat: bat_detect (in the picture), bat (3D motion model and fit), bat_metrics, bat_track (from clip to
                     result)
  swing/             swing mechanics: preprocess, events, kinematics, metrics, driveline, reference, model,
                     coaching, render, pipeline, jobs, api (routes under /api/swings)
  static/swing.js    swing pages (list, upload, results, hitting reference)
  static/bat.js      the bat section of a swing result: path views, table, marking the bat by hand
  static/drills.js, tour.js   the drills section and the first-visit tour
  static/tokens.css, base.css, app.css   the Console theme's tokens, the base rules, the screens
scripts/             fetch_assets.py, build_reference.py (pitching); swing_fetch_assets.py, swing_build_reference.py,
                     bat_build_reference.py;
                     make_figures.py (README figures, needs matplotlib)
docs/                methods, results and limitations per analysis, this page, the figures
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
