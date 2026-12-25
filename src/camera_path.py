"""Ground-truth camera trajectory and frame extraction from the textured world."""
import numpy as np
import cv2


def generate_ground_truth_path(n_frames=80, world_size=1200, frame_size=200, seed=0):
    """Return an (n_frames, 3) array of [x, y, theta_deg] camera poses that stay
    inside the world image, following a smooth curved path with a steady
    heading drift so frame-to-frame rotation is nontrivial too."""
    rng = np.random.default_rng(seed)
    margin = frame_size
    t = np.linspace(0, 4 * np.pi, n_frames)

    cx = world_size / 2 + (world_size / 2 - margin) * 0.5 * np.sin(t / 2)
    cy = world_size / 2 + (world_size / 2 - margin) * 0.5 * np.cos(t / 3)
    theta = np.degrees(0.3 * np.sin(t / 2.5))

    path = np.stack([cx, cy, theta], axis=1)
    return path


def extract_frame(world, pose, frame_size=200):
    """Crop+rotate a frame_size x frame_size window centered at (x, y) with
    heading theta_deg out of the world image, simulating the camera's view."""
    x, y, theta_deg = pose
    M = cv2.getRotationMatrix2D((float(x), float(y)), float(theta_deg), 1.0)
    # Shift so the rotated crop lands centered in the output frame.
    M[0, 2] += frame_size / 2 - x
    M[1, 2] += frame_size / 2 - y
    frame = cv2.warpAffine(world, M, (frame_size, frame_size), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT)
    return frame
