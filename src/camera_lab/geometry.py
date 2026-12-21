import numpy as np
from numpy.typing import NDArray


def project_points(
    points: NDArray[np.float64],
    K: NDArray[np.float64],
    R: NDArray[np.float64],
    t: NDArray[np.float64],
    dist: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Project (N, 3) world points to (N, 2) pixels with a pinhole camera.

    Stage 1: p_cam = R @ p + t   (world -> camera space)
    Stage 2: divide by Z, apply lens distortion (optional), then K   (-> pixels)
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")

    # Stage 1: rotate and move every row at once
    p_cam = points @ R.T + t

    # A point with Z <= 0 is behind the camera: dividing would flip it
    if np.any(p_cam[:, 2] <= 0):
        raise ValueError("Some points are behind the camera (Z <= 0)")

    # Normalised coordinates: divide by Z first (each is shape (N,))
    x = p_cam[:, 0] / p_cam[:, 2]
    y = p_cam[:, 1] / p_cam[:, 2]

    if dist is not None:
        k1, k2, p1, p2, k3 = dist
        r2 = x**2 + y**2
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        x_d = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
        y_d = y * radial + p1 * (r2 + 2 * y**2) + 2 * p2 * x * y
        x, y = x_d, y_d

    # Apply K: u = fx*x + cx, v = fy*y + cy
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]
    return np.column_stack([u, v])  # glue two (N,) columns into (N, 2)
