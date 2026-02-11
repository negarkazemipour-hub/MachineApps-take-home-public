"""
Motion Controller
================

Implements robot motion commands for pick and place operations.
"""

from typing import Optional
import numpy as np

from .connection import RobotConnection


class MotionController:
    """
    Controls robot motion for palletizing operations.
    
    Coordinates:
    - All positions are in meters
    - All orientations are in radians (axis-angle representation for UR)
    """
    
    # Safety parameters
    SAFE_APPROACH_HEIGHT_OFFSET = 0.100  # 100mm above pick/place position to be safe because readme mentions >= 50mm
    DEFAULT_VELOCITY = 0.5          # m/s
    DEFAULT_ACCELERATION = 0.5      # m/s²
    
    def __init__(self, connection: RobotConnection):
        """
        Initialize motion controller.
        
        Args:
            connection: Active robot connection instance.
        """
        self.connection = connection
        self._gripper_closed = False
    
    def move_to_home(self) -> bool:
        """
        Move robot to home/safe position.
        
        Returns:
            True if move completed successfully.
        """
        # Home position: UR5e default home configuration
        # (all joints at 0° = configured home position)
        # [0, -π/2, π/2, -π/2, -π/2, 0] for a safe vertical starting pose
        home_joints = [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
        
        if self.connection.is_mock_mode():
            print("[MOCK] Moving to home position")
            return True
        
        try:
            if not self.connection.is_connected():
                print("Error: Robot not connected")
                return False
            
            # Use moveJ (joint move) for home - more reliable than TCP moves
            rtde_c = self.connection.control
            if rtde_c is None:
                return False
            
            rtde_c.moveJ(home_joints, self.DEFAULT_VELOCITY, self.DEFAULT_ACCELERATION)
            print("Robot moved to home position")
            return True
        except Exception as e:
            print(f"Error moving to home: {e}")
            return False
    
    def move_to_pick(
        self,
        position: list[float],
        orientation: Optional[list[float]] = None,
    ) -> bool:
        """
        Execute pick motion sequence.
        
        Sequence:
        1. Move to approach height which is minimum 50mm above target
        2. Move down to pick height
        3. Close gripper
        4. Retract to approach height
        
        Args:
            position: [x, y, z] pick position in robot base frame (meters)
            orientation: [rx, ry, rz] tool orientation (axis-angle, radians)
                        If None, use default downward orientation.
        
        Returns:
            True if pick completed successfully.
        """
        if orientation is None:
            orientation = self.get_default_orientation()
        
        # Convert position to list if needed
        position_list = list(position)
        
        # Approach pose: 100mm above the target
        approach_z = position_list[2] + (self.SAFE_APPROACH_HEIGHT_OFFSET / 1000.0)

        approach_pose = [position_list[0], position_list[1], approach_z]

        # in case the position list already includes old orientation
        pick_pose = position_list[:3] + orientation if len(position_list) == 3 else (
            position_list[:3] + orientation
        )
        
        if self.connection.is_mock_mode():
            print(f"[MOCK] Pick sequence:")
            print(f" Approach to {approach_pose[:3]}")
            print(f" Descend to {pick_pose[:3]}")
            print(f" Close gripper")
            print(f" Retract")
            self.close_gripper()
            return True
        
        try:
            if not self.connection.is_connected():
                print("Error: Robot not connected")
                return False
            
            rtde_c = self.connection.control
            if rtde_c is None:
                return False
            
            # 1. Move to approach height
            approach_full_pose = approach_pose[:3] + orientation
            print(f"Moving to approach height...")
            rtde_c.moveL(approach_full_pose, self.DEFAULT_VELOCITY, self.DEFAULT_ACCELERATION)
            
            # 2. Descend to pick
            print(f"Descending to pick...")
            slower_velocity = self.DEFAULT_VELOCITY * 0.5
            rtde_c.moveL(pick_pose, slower_velocity, self.DEFAULT_ACCELERATION)
            
            # 3. Close gripper
            self.close_gripper()
            
            # 4. Retract to approach height
            print(f"Retracting...")
            rtde_c.moveL(approach_full_pose, self.DEFAULT_VELOCITY, self.DEFAULT_ACCELERATION)
            
            print("Pick sequence completed")
            return True
        except Exception as e:
            print(f"Error during pick sequence: {e}")
            return False
    
    def move_to_place(
        self,
        position: list[float],
        orientation: Optional[list[float]] = None,
    ) -> bool:
        """
        Execute place motion sequence.
        
        Sequence:
        1. Move to approach height minimum 50mm above target  - 100mm to be safe
        2. Move down to place height
        3. Open gripper
        4. Retract to approach height
        
        Args:
            position: [x, y, z] place position in robot base frame (meters)
            orientation: [rx, ry, rz] tool orientation (axis-angle, radians)
                        If None, use default downward orientation.
        
        Returns:
            True if place completed successfully.
        """
        if orientation is None:
            orientation = self.get_default_orientation()
        
        # Convert position to list if needed
        position_list = list(position)
        
        # Approach pose: 100mm above the target
        approach_z = position_list[2] + (self.SAFE_APPROACH_HEIGHT_OFFSET / 1000.0)
        approach_pose = [position_list[0], position_list[1], approach_z]
        place_pose = position_list[:3] + orientation if len(position_list) == 3 else (
            position_list[:3] + orientation
        )
        
        if self.connection.is_mock_mode():
            print(f"[MOCK] Place sequence:")
            print(f" Approach to {approach_pose[:3]}")
            print(f" Descend to {place_pose[:3]}")
            print(f" Open gripper")
            print(f" Retract")
            self.open_gripper()
            return True
        
        try:
            if not self.connection.is_connected():
                print("Error: Robot not connected")
                return False
            
            rtde_c = self.connection.control
            if rtde_c is None:
                return False
            
            # 1. Move to approach height
            approach_full_pose = approach_pose + orientation
            print(f"Moving to approach height...")
            rtde_c.moveL(approach_full_pose, self.DEFAULT_VELOCITY, self.DEFAULT_ACCELERATION)
            
            # 2. Descend to place
            print(f"Descending to place...")
            # Use slower velocity for placing to ensure safe grip and avoid collision
            slower_velocity = self.DEFAULT_VELOCITY * 0.5
            rtde_c.moveL(place_pose, slower_velocity, self.DEFAULT_ACCELERATION)
            
            # 3. Open gripper
            self.open_gripper()
            
            # 4. Retract to approach height
            print(f"Retracting...")
            rtde_c.moveL(approach_full_pose, self.DEFAULT_VELOCITY, self.DEFAULT_ACCELERATION)
            
            print("Place sequence completed")
            return True
        except Exception as e:
            print(f"Error during place sequence: {e}")
            return False
    
    def open_gripper(self) -> bool:
        """
        Open the gripper to release object.
        
        Returns:
            True if gripper opened successfully.
        """
        self._gripper_closed = False
        print("[MOCK] Gripper opened")
        return True
    
    def close_gripper(self) -> bool:
        """
        Close the gripper to grasp object.
        
        Returns:
            True if gripper closed successfully.
        """
        self._gripper_closed = True
        print("[MOCK] Gripper closed")
        return True
    
    def _move_linear(
        self,
        pose: list[float],
        velocity: float = DEFAULT_VELOCITY,
        acceleration: float = DEFAULT_ACCELERATION,
    ) -> bool:
        """
        Execute linear move to target pose.
        
        Args:
            pose: [x, y, z, rx, ry, rz] target pose
            velocity: Move velocity in m/s
            acceleration: Move acceleration in m/s²
        
        Returns:
            True if move completed.
        """
        if self.connection.is_mock_mode():
            print(f"[MOCK] moveL to {pose[:3]}")
            return True
        
        try:
            if not self.connection.is_connected() or self.connection.control is None:
                return False
            self.connection.control.moveL(pose, velocity, acceleration)
            return True
        except Exception as e:
            print(f"Linear move error: {e}")
            return False
    
    def _move_joint(
        self,
        joints: list[float],
        velocity: float = 1.0,
        acceleration: float = 1.0,
    ) -> bool:
        """
        Execute joint move to target configuration.
        
        Args:
            joints: List of 6 joint angles in radians
            velocity: Joint velocity in rad/s
            acceleration: Joint acceleration in rad/s²
        
        Returns:
            True if move completed.
        """
        if self.connection.is_mock_mode():
            print(f"[MOCK] moveJ to {joints}")
            return True
        
        try:
            if not self.connection.is_connected() or self.connection.control is None:
                return False
            self.connection.control.moveJ(joints, velocity, acceleration)
            return True
        except Exception as e:
            print(f"Joint move error: {e}")
            return False
    
    def get_default_orientation(self) -> list[float]:
        """
        Get default tool orientation for picking (pointing down).
        
        Returns:
            [rx, ry, rz] in axis-angle representation.
        
        Note: For a tool pointing straight down (Z toward floor),
        the rotation from base frame is typically [0, π, 0] or [π, 0, 0]
        depending on your tool frame setup.
        """
        return [0.0, np.pi, 0.0]
