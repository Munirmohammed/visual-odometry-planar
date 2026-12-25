"""Frame-to-frame planar visual odometry: ORB features + matching + similarity
transform estimation, with relative poses chained into an absolute trajectory.
"""
import numpy as np
import cv2


def to_3x3(affine_2x3):
    M = np.eye(3)
    M[:2, :] = affine_2x3
    return M


def estimate_relative_transform(orb, matcher, frame_a, frame_b, ratio=0.75):
    """Return the 3x3 homogeneous affine transform mapping points in frame_a's
    pixel coordinates to frame_b's pixel coordinates, estimated from ORB
    feature matches between the two frames."""
    kp_a, des_a = orb.detectAndCompute(frame_a, None)
    kp_b, des_b = orb.detectAndCompute(frame_b, None)
    if des_a is None or des_b is None or len(kp_a) < 6 or len(kp_b) < 6:
        return None, 0

    matches = matcher.knnMatch(des_a, des_b, k=2)
    good = []
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)

    if len(good) < 6:
        return None, len(good)

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])

    T, inliers = cv2.estimateAffinePartial2D(pts_a, pts_b, method=cv2.RANSAC,
                                              ransacReprojThreshold=3.0)
    if T is None:
        return None, len(good)
    return to_3x3(T), int(inliers.sum()) if inliers is not None else len(good)


def initial_world_transform(pose0, frame_size):
    """The true frame_0-pixel -> world transform, used only to seed VO with a
    known starting pose - exactly how a real system would seed dead-reckoning
    from one external fix (e.g. a single GPS lock or a known start point)
    before relying purely on frame-to-frame visual tracking afterward."""
    x, y, theta_deg = pose0
    M = cv2.getRotationMatrix2D((float(x), float(y)), float(theta_deg), 1.0)
    M[0, 2] += frame_size / 2 - x
    M[1, 2] += frame_size / 2 - y
    return np.linalg.inv(to_3x3(M))


def run_visual_odometry(frames, frame_size, pose0):
    orb = cv2.ORB_create(nfeatures=800)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    center = np.array([frame_size / 2, frame_size / 2, 1.0])

    # A_k maps frame_k pixel coords -> world coords. Seeded with the true
    # initial pose (the one external fix VO is allowed), then propagated
    # purely from frame-to-frame visual matches afterward - all drift in the
    # rest of the trajectory is genuine accumulated VO error.
    A = initial_world_transform(pose0, frame_size)
    estimated_positions = [ (A @ center)[:2].copy() ]
    inlier_counts = []

    for k in range(len(frames) - 1):
        T, n_inliers = estimate_relative_transform(orb, matcher, frames[k], frames[k + 1])
        inlier_counts.append(n_inliers)
        if T is None:
            # Tracking lost for this pair: carry the last known pose forward
            # rather than crashing, same as a real VO system would flag a
            # dropped frame.
            estimated_positions.append(estimated_positions[-1].copy())
            continue
        T_inv = np.linalg.inv(T)
        A = A @ T_inv
        estimated_positions.append((A @ center)[:2].copy())

    return np.array(estimated_positions), inlier_counts
