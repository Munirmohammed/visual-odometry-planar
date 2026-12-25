import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from scene import make_textured_world
from camera_path import generate_ground_truth_path, extract_frame
from vo import run_visual_odometry


def test_vo_tracks_short_path_within_tolerance():
    world_size, frame_size, n_frames = 1200, 200, 40
    world = make_textured_world(size=world_size, seed=7)
    path = generate_ground_truth_path(n_frames=n_frames, world_size=world_size,
                                       frame_size=frame_size, seed=7)
    frames = [extract_frame(world, pose, frame_size) for pose in path]

    est_positions, inlier_counts = run_visual_odometry(frames, frame_size, path[0])

    gt_xy = path[:, :2]
    rmse = np.sqrt(np.mean(np.sum((gt_xy - est_positions) ** 2, axis=1)))

    assert rmse < frame_size / 2, f"VO drifted too far: RMSE={rmse:.1f}px"
    assert np.mean(inlier_counts) > 10, "too few inlier matches - feature tracking is not working"


if __name__ == "__main__":
    test_vo_tracks_short_path_within_tolerance()
    print("All tests passed.")
