import numpy as np
from numpy.typing import NDArray


def project_points(
    points: NDArray[np.float64],
    K: NDArray[np.float64],
    R: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Project (N, 3) world points to (N, 2) pixels with a pinhole camera.

    Stage 1: p_cam = R @ p + t   (world -> camera space)
    Stage 2: uv = K @ p_cam, divided by Z   (camera space -> pixels)
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")

    # Stage 1: rotate and move every row at once
    p_cam = points @ R.T + t

    # A point with Z <= 0 is behind the camera: dividing would flip it
    if np.any(p_cam[:, 2] <= 0):
        raise ValueError("Some points are behind the camera (Z <= 0)")

    # Stage 2: apply K, then divide each row by its own Z
    uvw = p_cam @ K.T
    uv = uvw[:, :2] / uvw[:, 2:3]  # 2:3 keeps an (N, 1) column for row-wise divide
    return np.asarray(uv, dtype=np.float64)
