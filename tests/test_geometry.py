import cv2
import numpy as np
import pytest

from camera_lab.geometry import project_points

K = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1]], dtype=float)
T2 = np.array([0.0, 0.0, 2.0])
R90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)


def test_identity_rotation_single_point() -> None:
    uv = project_points(np.array([[0.5, 0.2, 0.0]]), K, np.eye(3), T2)
    assert uv.shape == (1, 2)
    np.testing.assert_allclose(uv, [[890.0, 460.0]])


def test_rotation_many_points() -> None:
    points = np.array([[0.5, 0.2, 0.0], [0.1, 0.0, 0.0]])
    uv = project_points(points, K, R90, T2)
    assert uv.shape == (2, 2)
    np.testing.assert_allclose(uv, [[540.0, 610.0], [640.0, 410.0]])


def test_depth_ambiguity() -> None:
    # B = 2 x A: same ray through the optical centre, so the same pixel
    points = np.array([[0.5, 0.2, 2.0], [1.0, 0.4, 4.0]])
    uv = project_points(points, K, np.eye(3), np.zeros(3))
    np.testing.assert_allclose(uv[0], uv[1])
    np.testing.assert_allclose(uv[0], [890.0, 460.0])


def test_point_behind_camera_raises() -> None:
    # board point Z = -3, plus t's 2 -> camera Z = -1
    with pytest.raises(ValueError, match="behind"):
        project_points(np.array([[0.0, 0.0, -3.0]]), K, np.eye(3), T2)


def test_wrong_shape_raises() -> None:
    with pytest.raises(ValueError, match="shape"):
        project_points(np.array([[1.0, 2.0]]), K, np.eye(3), T2)


def test_matches_opencv_project_points() -> None:
    rng = np.random.default_rng(seed=0)  # fixed seed = same "random" points every run
    points = rng.uniform(-0.5, 0.5, size=(100, 3))  # 100 points in a 1 m cube
    rvec = np.array([0.1, -0.2, 0.3])  # some arbitrary rotation
    tvec = np.array([0.1, -0.05, 3.0])  # 3 m in front: every Z stays > 0
    R, _ = cv2.Rodrigues(rvec)

    ours = project_points(points, K, np.asarray(R, dtype=np.float64), tvec)
    theirs, _ = cv2.projectPoints(
        points, rvec, tvec, K, np.zeros(5)
    )  # zeros = no lens distortion

    np.testing.assert_allclose(ours, np.asarray(theirs).reshape(-1, 2), atol=1e-9)


def test_k1_distortion_matches_hand_calculation() -> None:
    dist = np.array([-0.2, 0.0, 0.0, 0.0, 0.0])
    points = np.array(
        [[0.25, 0.1, 1.0], [0.6, 0.35, 1.0]]
    )  # Z = 1, so x, y are already normalised
    uv = project_points(points, K, np.eye(3), np.zeros(3), dist)
    np.testing.assert_allclose(uv, [[886.375, 458.55], [1182.1, 676.225]])


def test_distortion_matches_opencv() -> None:
    rng = np.random.default_rng(seed=1)
    points = rng.uniform(-0.5, 0.5, size=(100, 3))
    rvec = np.array([0.1, -0.2, 0.3])
    tvec = np.array([0.1, -0.05, 3.0])
    dist = np.array([-0.2, 0.05, 0.001, -0.002, 0.01])  # k1, k2, p1, p2, k3
    R, _ = cv2.Rodrigues(rvec)

    ours = project_points(points, K, np.asarray(R, dtype=np.float64), tvec, dist)
    theirs, _ = cv2.projectPoints(points, rvec, tvec, K, dist)

    np.testing.assert_allclose(ours, np.asarray(theirs).reshape(-1, 2), atol=1e-9)
