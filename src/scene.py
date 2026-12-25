"""Synthetic textured ground-plane scene for the visual odometry demo.

Real downward/forward-looking visual odometry (e.g. optical-flow floor
sensors on cleaning robots, or simplified planar drone odometry) works by
tracking distinctive texture features on a roughly planar surface frame to
frame. Here we synthesize one large textured "world" image once, then let a
virtual moving camera crop+rotate small windows out of it to produce a video
sequence with known ground-truth motion.
"""
import numpy as np
import cv2


def make_textured_world(size=1200, seed=0):
    rng = np.random.default_rng(seed)
    world = rng.integers(60, 200, size=(size, size), dtype=np.uint8)
    world = cv2.GaussianBlur(world, (0, 0), 1.0)

    # Scatter sharp circular blobs so ORB has strong corner-like features
    # (plain smoothed noise alone is too low-contrast for reliable matching).
    for _ in range(400):
        cx, cy = rng.integers(20, size - 20, size=2)
        r = rng.integers(3, 9)
        color = int(rng.integers(0, 256))
        cv2.circle(world, (int(cx), int(cy)), int(r), color, -1)

    world = cv2.GaussianBlur(world, (3, 3), 0.5)
    return world
