"""Transform helpers: rotations, 4x4 poses, inversion, planar reduction.

Conventions:
    T_a_b maps points from frame b into frame a: p_a = R @ p_b + t.
    Columns of R are frame b's axes expressed in frame a; t is b's origin in a.
    Composition: T_a_c = T_a_b @ T_b_c.
    pose_to_transform uses R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    Units: meters, radians.
    Functions return new arrays and never modify their inputs.
"""

import math

import numpy as np


def wrap_angle(a):
    """Wrap an angle to (-pi, pi]."""
    w = (a + math.pi) % (2 * math.pi) - math.pi  # [-pi, pi)
    return math.pi if w == -math.pi else w


def rot_x(angle):
    """3x3 rotation about x by angle (rad)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, c, -s],
                     [0.0, s, c]])


def rot_y(angle):
    """3x3 rotation about y by angle (rad)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]])


def rot_z(angle):
    """3x3 rotation about z by angle (rad)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]])


def make_transform(R, t):
    """4x4 transform from a 3x3 rotation and a 3-vector translation."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def pose_to_transform(x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    """4x4 transform from position and roll/pitch/yaw (R = Rz @ Ry @ Rx)."""
    R = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
    return make_transform(R, [x, y, z])


def invert(T):
    """Inverse of a rigid 4x4 transform."""
    R = T[:3, :3]
    t = T[:3, 3]
    return make_transform(R.T, -R.T @ t)


def transform_points(T, pts):
    """Apply T to points. Accepts shape (3,) or (N, 3); returns the same shape."""
    pts = np.asarray(pts, dtype=float)
    out = np.atleast_2d(pts) @ T[:3, :3].T + T[:3, 3]
    return out[0] if pts.ndim == 1 else out


def to_planar(T):
    """(x, y, yaw) of a 4x4 transform, yaw wrapped to (-pi, pi]."""
    yaw = math.atan2(T[1, 0], T[0, 0])
    return float(T[0, 3]), float(T[1, 3]), wrap_angle(yaw)


# Camera optical frame (OpenCV): x right in the image, y down, z out of the lens.
# Columns are the optical axes expressed in a chassis-style body frame
# (x forward, y left, z up): x_opt = -y_body, y_opt = -z_body, z_opt = +x_body.
R_BODY_OPTICAL = np.array([[0.0, 0.0, 1.0],
                           [-1.0, 0.0, 0.0],
                           [0.0, -1.0, 0.0]])


def camera_mount_transform(x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    """T_chassis_cam for a camera mounted on the chassis.

    Position and angles use chassis conventions: positive yaw looks left,
    positive pitch looks down, roll is about the lens axis. The returned
    transform's frame is the OpenCV optical frame.
    """
    T_chassis_body = pose_to_transform(x, y, z, roll, pitch, yaw)
    return T_chassis_body @ make_transform(R_BODY_OPTICAL, [0.0, 0.0, 0.0])


def jacobian(fun, x, r0, eps=1e-6):
    """d fun / d x by forward differences, or None if fun is invalid near x."""
    J = np.empty((r0.size, x.size))
    for k in range(x.size):
        step = np.zeros(x.size)
        step[k] = eps
        rk = fun(x + step)
        if rk is None:
            return None
        J[:, k] = (rk - r0) / eps
    return J


def least_squares(fun, x0, max_iters=30):
    """Levenberg-Marquardt: minimize |fun(x)|^2.

    fun(x) returns a 1-D residual array, or None if x is invalid (e.g. a point behind a camera).
    Returns (x, residuals, jacobian at x). jacobian is None if it could not be evaluated.
    """
    x = np.asarray(x0, dtype=float)
    r = fun(x)
    if r is None:
        return x, None, None
    cost, lam = r @ r, 1e-3
    for _ in range(max_iters):
        J = jacobian(fun, x, r)
        if J is None:
            return x, r, None
        A, g = J.T @ J, J.T @ r
        improved = False
        while lam < 1e8:
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            rc = fun(x + step)
            if rc is not None and rc @ rc < cost:
                x, r, cost = x + step, rc, rc @ rc
                lam = max(lam / 10, 1e-12)
                improved = True
                break
            lam *= 10
        if not improved or np.abs(step).max() < 1e-7:   # 0.1 um / 0.1 urad: converged
            break
    return x, r, jacobian(fun, x, r)
