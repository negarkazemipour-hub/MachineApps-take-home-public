"""
Coordinate Transformations
=========================

Transform coordinates between camera frame and robot base frame.

Refer to the README for camera mounting specifications.
"""

import numpy as np

# Camera mounting parameters (info retrieved from README)
CAMERA_POSITION_MM = np.array([500.0, 300.0, 800.0])
CAMERA_ROLL_DEG = 15.0
CAMERA_PITCH_DEG = -10.0
CAMERA_YAW_DEG = 45.0


def build_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Build a 3x3 rotation matrix from Roll-Pitch-Yaw (Euler) angles.
    
    Readme uses ZYX intrinsic rotation convention (applied in order: Z, then Y, then X).
    
    Args:
        roll: Rotation about X-axis in radians
        pitch: Rotation about Y-axis in radians
        yaw: Rotation about Z-axis in radians
    
    Returns:
        3x3 rotation matrix for camera_to_robot transformation
    """
    # Assumption: the angles are already in radians when passed to this function
    r, p, y = roll, pitch, yaw
    
    # Build rotation matrices for each axis
    # Rotation about Z (yaw)
    Rz = np.array([
        [np.cos(y), -np.sin(y), 0],
        [np.sin(y), np.cos(y), 0],
        [0, 0, 1]
    ])
    
    # Rotation about Y (pitch)
    Ry = np.array([
        [np.cos(p), 0, np.sin(p)],
        [0, 1, 0],
        [-np.sin(p), 0, np.cos(p)]
    ])
    
    # Rotation about X (roll)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(r), -np.sin(r)],
        [0, np.sin(r), np.cos(r)]
    ])
    
    R = Rx @ Ry @ Rz
    return R


def camera_to_robot(point_camera: np.ndarray) -> np.ndarray:
    """
    Transform a point from camera frame to robot base frame.
    
    p_robot = R @ p_camera + t
    
    Args:
        point_camera: [x, y, z] coordinates in camera frame (mm)
    
    Returns:
        [x, y, z] coordinates in robot base frame (mm)
    """
    # Build rotation matrix from camera mounting angles provided from readme file
    roll_rad = np.radians(CAMERA_ROLL_DEG)
    pitch_rad = np.radians(CAMERA_PITCH_DEG)
    yaw_rad = np.radians(CAMERA_YAW_DEG)
    
    R = build_rotation_matrix(roll_rad, pitch_rad, yaw_rad)
    
    point_robot = R @ point_camera + CAMERA_POSITION_MM
    
    return point_robot


def robot_to_camera(point_robot: np.ndarray) -> np.ndarray:
    """
    Transform a point from robot base frame to camera frame.
    
    p_camera = R^T @ (p_robot - t)
    
    Args:
        point_robot: [x, y, z] coordinates in robot base frame (mm)
    
    Returns:
        [x, y, z] coordinates in camera frame (mm)
    """
    # Build rotation matrix from camera mounting angles
    roll_rad = np.radians(CAMERA_ROLL_DEG)
    pitch_rad = np.radians(CAMERA_PITCH_DEG)
    yaw_rad = np.radians(CAMERA_YAW_DEG)
    
    R = build_rotation_matrix(roll_rad, pitch_rad, yaw_rad)
    
    # Apply inverse transformation: p_camera = R^T @ (p_robot - t)
    point_camera = R.T @ (point_robot - CAMERA_POSITION_MM)
    
    return point_camera


def build_homogeneous_transform(
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """
    Build a 4x4 homogeneous transformation matrix.
    
    Args:
        rotation: 3x3 rotation matrix
        translation: 3x1 or (3,) translation vector
    
    Returns:
        4x4 homogeneous transformation matrix
    """
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation.flatten()
    return T
