# Pitch tracking: methods and results

[Back to the README](../README.md)

Release and plate velocity, movement, release point, plate location and spin of one pitch, from one calibrated camera.

## Filming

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

## Using it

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

## How it works (`pitchlab/flight/`)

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

## Accuracy (synthetic clips only)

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

## Limitations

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
