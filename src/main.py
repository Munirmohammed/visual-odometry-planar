"""Run the planar visual odometry demo end-to-end and plot the results."""
import os
import sys

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from scene import make_textured_world
from camera_path import generate_ground_truth_path, extract_frame
from vo import run_visual_odometry


def run():
    world_size = 1200
    frame_size = 200
    n_frames = 80

    world = make_textured_world(size=world_size, seed=0)
    path = generate_ground_truth_path(n_frames=n_frames, world_size=world_size,
                                       frame_size=frame_size, seed=0)
    frames = [extract_frame(world, pose, frame_size) for pose in path]

    est_positions, inlier_counts = run_visual_odometry(frames, frame_size, path[0])

    gt_xy = path[:, :2]
    rmse = float(np.sqrt(np.mean(np.sum((gt_xy - est_positions) ** 2, axis=1))))
    final_drift = float(np.linalg.norm(gt_xy[-1] - est_positions[-1]))
    mean_inliers = float(np.mean(inlier_counts)) if inlier_counts else 0.0

    print(f"Frames: {n_frames}")
    print(f"Mean RANSAC inlier matches per frame pair: {mean_inliers:.1f}")
    print(f"Trajectory RMSE vs ground truth: {rmse:.2f} px")
    print(f"Final-frame drift: {final_drift:.2f} px")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "output")
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(7, 7))
    plt.plot(gt_xy[:, 0], gt_xy[:, 1], "k-", label="Ground truth", linewidth=2)
    plt.plot(est_positions[:, 0], est_positions[:, 1], "b--", label="VO estimate", linewidth=1.5)
    plt.scatter(gt_xy[0, 0], gt_xy[0, 1], c="green", s=60, label="Start", zorder=5)
    plt.legend()
    plt.axis("equal")
    plt.title(f"Planar visual odometry (ORB + RANSAC affine)\nRMSE={rmse:.1f}px  final drift={final_drift:.1f}px")
    plt.xlabel("x (px, world frame)")
    plt.ylabel("y (px, world frame)")
    traj_path = os.path.join(out_dir, "trajectory.png")
    plt.savefig(traj_path, dpi=120)
    print(f"Saved trajectory plot to {traj_path}")

    # Save a couple of sample frames so the README can show what the
    # "camera" actually sees.
    cv2.imwrite(os.path.join(out_dir, "sample_frame_000.png"), frames[0])
    cv2.imwrite(os.path.join(out_dir, "sample_frame_040.png"), frames[40])
    print("Saved sample frames to output/")

    assert rmse < frame_size, "VO trajectory should stay roughly on-track, not diverge wildly"


if __name__ == "__main__":
    run()
