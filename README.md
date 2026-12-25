# Planar Visual Odometry (ORB + RANSAC)

A frame-to-frame visual odometry pipeline that estimates a camera's 2D
trajectory purely from the images it sees of a textured surface - no GPS,
no IMU, just feature matching and geometry. This is the same core technique
behind optical-flow-based robot floor odometry and the planar special case
of monocular visual odometry used in drones and ground robots.

## Pipeline

For each consecutive pair of frames:

1. **Detect features** - ORB keypoints + binary descriptors
   (`cv2.ORB_create`), run on both frames.
2. **Match features** - brute-force Hamming-distance matching
   (`cv2.BFMatcher`), filtered with Lowe's ratio test (keep a match only if
   the best candidate is clearly better than the second-best, which is the
   standard way to reject ambiguous/incorrect matches).
3. **Estimate motion** - fit a 2D similarity transform (rotation +
   translation + uniform scale) between the matched point sets with
   `cv2.estimateAffinePartial2D` inside a RANSAC loop, so a handful of wrong
   matches can't corrupt the estimate.
4. **Compose poses** - each frame-to-frame transform is a *relative* motion
   estimate; the full trajectory is reconstructed by chaining
   (matrix-multiplying) these relative transforms starting from a single
   known reference pose - exactly how real VO systems accumulate motion, and
   exactly why VO drifts over long sequences (errors compound) and is
   normally fused with GPS/IMU in practice (see the companion
   [`ekf-gps-imu-fusion`](https://github.com/Munirmohammed/ekf-gps-imu-fusion)
   project for that fusion step).

See `src/vo.py` for the implementation and the pose-composition math.

## The synthetic world

Rather than filming real video, `src/scene.py` generates one large textured
"world" image (random blobs/corners, which gives ORB plenty of distinctive
features to lock onto), and `src/camera_path.py` flies a virtual camera over
it along a known curved path, cropping+rotating a window out of the world
image at every step to produce the frame the camera "sees" - this is the
standard way to get ground-truth-labeled data for testing a VO pipeline
without needing a real camera rig or a labeled public dataset.

## Example output

![VO trajectory vs ground truth](output/trajectory.png)

A sample frame the virtual camera "saw" (what ORB runs feature detection on):

![Sample frame](output/sample_frame_000.png)

On an 80-frame run: mean of ~138 RANSAC inlier matches per frame pair,
trajectory RMSE of ~3px against ground truth, and ~1.6px of final drift -
over a path spanning hundreds of pixels, so the accumulated error stays a
small fraction of the total distance traveled.

## Running it

```bash
pip install -r requirements.txt
python src/main.py
```

Prints the mean number of RANSAC inlier matches per frame pair and the
trajectory RMSE against ground truth, and saves:
- `output/trajectory.png` - ground truth vs. estimated path
- `output/sample_frame_000.png`, `output/sample_frame_040.png` - example
  frames the virtual camera "saw," so you can see what the ORB detector is
  actually working with.

```bash
python tests/test_vo.py
```

checks the estimated trajectory stays within a sane bound of ground truth
and that enough inlier matches are found per frame (a regression check for
"did feature tracking silently break").

## Limitations (and why they matter)

- This is **planar** VO (camera stays roughly over a flat textured surface,
  motion modeled as a 2D similarity transform) - real 6-DOF monocular VO over
  general 3D scenes needs the essential/fundamental matrix and triangulation
  instead of a 2D affine fit. Planar VO is still a real, deployed technique
  (e.g. downward-facing odometry on drones/robots over a floor or field) and
  is the right starting point for understanding pose composition and drift
  before tackling full 3D VO.
- Pure VO's error compounds over time (visible as the estimated path slowly
  diverging from ground truth) - this is precisely the real-world motivation
  for fusing VO/odometry with an absolute sensor like GPS, which is what the
  Kalman filter in the companion repo demonstrates.
