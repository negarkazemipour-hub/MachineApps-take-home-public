"""
Unit tests for coordinate transformations.

Run with: pytest tests/test_transforms.py -v
"""

import numpy as np
import pytest
from backend.transforms.coordinate import (
    build_rotation_matrix,
    camera_to_robot,
    robot_to_camera,
    build_homogeneous_transform,
    CAMERA_POSITION_MM,
    CAMERA_ROLL_DEG,
    CAMERA_PITCH_DEG,
    CAMERA_YAW_DEG,
)


class TestRotationMatrix:
    """Test rotation matrix construction."""
    
    def test_identity_rotation(self):
        """Test that zero angles produce identity matrix."""
        R = build_rotation_matrix(0, 0, 0)
        np.testing.assert_array_almost_equal(R, np.eye(3), decimal=6)
    
    def test_rotation_matrix_is_orthogonal(self):
        """Test that rotation matrix is orthogonal: R^T @ R = I."""
        roll = np.radians(15)
        pitch = np.radians(-10)
        yaw = np.radians(45)
        
        R = build_rotation_matrix(roll, pitch, yaw)
        
        # Check R^T @ R = I
        product = R.T @ R
        np.testing.assert_array_almost_equal(product, np.eye(3), decimal=6)
    
    def test_rotation_matrix_determinant_is_one(self):
        """Test that det(R) = 1 (proper rotation, not reflection)."""
        roll = np.radians(15)
        pitch = np.radians(-10)
        yaw = np.radians(45)
        
        R = build_rotation_matrix(roll, pitch, yaw)
        det = np.linalg.det(R)
        
        np.testing.assert_almost_equal(det, 1.0, decimal=6)
    
    def test_camera_mounting_rotation(self):
        """Test the actual camera mounting rotation."""
        roll_rad = np.radians(CAMERA_ROLL_DEG)
        pitch_rad = np.radians(CAMERA_PITCH_DEG)
        yaw_rad = np.radians(CAMERA_YAW_DEG)
        
        R = build_rotation_matrix(roll_rad, pitch_rad, yaw_rad)
        
        # Verify valid rotation matrix
        assert R.shape == (3, 3)
        np.testing.assert_array_almost_equal(R.T @ R, np.eye(3), decimal=6)


class TestCameraToRobotTransform:
    """Test camera frame to robot frame transformation."""
    
    def test_identity_transform_at_camera_origin(self):
        """Test that a point at camera origin transforms correctly."""
        point_cam = np.array([0.0, 0.0, 0.0])
        point_robot = camera_to_robot(point_cam)
        
        # Should be at camera position in robot frame
        np.testing.assert_array_almost_equal(
            point_robot, 
            CAMERA_POSITION_MM, 
            decimal=6
        )
    
    def test_transform_forward_along_camera_z(self):
        """Test point along camera Z-axis (forward in camera frame)."""
        distance = 100.0
        point_cam = np.array([0.0, 0.0, distance])
        point_robot = camera_to_robot(point_cam)
        
        # Point should be ahead of camera position in robot frame
        # (direction depends on camera orientation)
        assert point_robot.shape == (3,)
        assert np.all(np.isfinite(point_robot))
    
    def test_symmetry_forward_backward(self):
        """Test that opposite points in camera frame map to opposite robot frame points."""
        point_cam_forward = np.array([0.0, 0.0, 100.0])
        point_cam_backward = np.array([0.0, 0.0, -100.0])
        
        p_robot_fwd = camera_to_robot(point_cam_forward)
        p_robot_bwd = camera_to_robot(point_cam_backward)
        
        # Difference from camera position should be opposite
        diff_fwd = p_robot_fwd - CAMERA_POSITION_MM
        diff_bwd = p_robot_bwd - CAMERA_POSITION_MM
        
        np.testing.assert_array_almost_equal(diff_fwd, -diff_bwd, decimal=6)
    
    def test_known_vision_detections(self):
        """Test with known vision system detections from camera_detections.json."""
        detections = [
            [50.0, -30.0, 0.0],
            [120.0, 45.0, 0.0],
            [-25.0, 80.0, 0.0],
            [90.0, -60.0, 0.0],
        ]
        
        # All detections should transform to valid robot frame coordinates
        for det in detections:
            point_cam = np.array(det)
            point_robot = camera_to_robot(point_cam)
            
            # Should be a valid 3D point
            assert point_robot.shape == (3,)
            assert np.all(np.isfinite(point_robot))


class TestRobotToCameraTransform:
    """Test robot frame to camera frame transformation."""
    
    def test_inverse_transform(self):
        """Test that robot_to_camera is the inverse of camera_to_robot."""
        point_cam_original = np.array([50.0, -30.0, 10.0])
        
        # Transform forward and back
        point_robot = camera_to_robot(point_cam_original)
        point_cam_recovered = robot_to_camera(point_robot)
        
        np.testing.assert_array_almost_equal(
            point_cam_recovered, 
            point_cam_original, 
            decimal=5
        )
    
    def test_camera_position_transforms_to_origin(self):
        """Test that camera position in robot frame transforms back to origin in camera frame."""
        point_robot = CAMERA_POSITION_MM.copy()
        point_cam = robot_to_camera(point_robot)
        
        np.testing.assert_array_almost_equal(point_cam, [0, 0, 0], decimal=5)
    
    def test_round_trip_multiple_points(self):
        """Test round-trip transformation for multiple points."""
        test_points = [
            [0, 0, 0],
            [100, 0, 0],
            [0, 100, 0],
            [0, 0, 100],
            [50, -30, 10],
            [-25, 80, 0],
        ]
        
        for point_cam in test_points:
            p_cam = np.array(point_cam, dtype=float)
            p_r = camera_to_robot(p_cam)
            p_cam_recovered = robot_to_camera(p_r)
            
            np.testing.assert_array_almost_equal(
                p_cam_recovered, 
                p_cam, 
                decimal=5,
                err_msg=f"Round-trip failed for point {point_cam}"
            )


class TestHomogeneousTransform:
    """Test homogeneous transformation matrix constructs."""
    
    def test_homogeneous_matrix_shape(self):
        """Test that homogeneous matrix is 4x4."""
        R = np.eye(3)
        t = np.array([1, 2, 3])
        
        T = build_homogeneous_transform(R, t)
        
        assert T.shape == (4, 4)
    
    def test_homogeneous_matrix_structure(self):
        """Test the structure of homogeneous matrix."""
        R = np.eye(3)
        t = np.array([100, 200, 300])
        
        T = build_homogeneous_transform(R, t)
        
        # Check rotation block
        np.testing.assert_array_equal(T[:3, :3], R)
        
        # Check translation block
        np.testing.assert_array_equal(T[:3, 3], t)
        
        # Check bottom row
        np.testing.assert_array_equal(T[3, :], [0, 0, 0, 1])
    
    def test_homogeneous_matrix_with_non_identity_rotation(self):
        """Test homogeneous matrix with actual rotation."""
        roll_rad = np.radians(15)
        pitch_rad = np.radians(-10)
        yaw_rad = np.radians(45)
        
        R = build_rotation_matrix(roll_rad, pitch_rad, yaw_rad)
        t = np.array([500, 300, 800])
        
        T = build_homogeneous_transform(R, t)
        
        # Verify structure
        np.testing.assert_array_equal(T[:3, :3], R)
        np.testing.assert_array_equal(T[:3, 3], t)
        np.testing.assert_array_equal(T[3, :], [0, 0, 0, 1])


class TestTransformationProperties:
    """Test mathematical properties of transformations."""
    
    def test_camera_parameters_used(self):
        """Verify that camera parameters are correctly used in transformations."""
        # Zero point at camera frame should map to camera position in robot frame
        point_cam = np.array([0, 0, 0])
        point_robot = camera_to_robot(point_cam)
        
        expected = CAMERA_POSITION_MM
        np.testing.assert_array_almost_equal(point_robot, expected, decimal=6)
    
    def test_linearity_of_transformation(self):
        """Test that transformation preserves linear relationships (within floating point)."""
        p1_cam = np.array([10.0, 20.0, 30.0])
        p2_cam = np.array([40.0, 50.0, 60.0])
        alpha = 0.3
        
        p_blend_cam = alpha * p1_cam + (1 - alpha) * p2_cam
        
        p1_robot = camera_to_robot(p1_cam)
        p2_robot = camera_to_robot(p2_cam)
        p_blend_robot = camera_to_robot(p_blend_cam)
        
        p_blend_expected = alpha * p1_robot + (1 - alpha) * p2_robot
        
        np.testing.assert_array_almost_equal(
            p_blend_robot, 
            p_blend_expected, 
            decimal=5
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
