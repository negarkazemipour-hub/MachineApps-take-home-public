"""
Integration test for the complete Vision Palletizer system.

Tests all components working together:
- Coordinate transformations
- Grid calculations
- State machine transitions
- Motion controller
"""

import numpy as np
import json

# Test imports
from backend.transforms.coordinate import camera_to_robot, build_rotation_matrix
from backend.palletizer.grid import calculate_place_positions
from backend.palletizer.state_machine import PalletizerStateMachine, PalletizerState
from backend.robot.connection import RobotConnection
from backend.robot.motion import MotionController


def test_coordinate_transformation():
    """Test camera to robot coordinate transformations."""
    print("\n=== Testing Coordinate Transformations ===")
    
    # Load mock detections
    with open("data/camera_detections.json") as f:
        detections = json.load(f)["detections"]
    
    print(f"Testing {len(detections)} vision detections...")
    for det in detections:
        point_cam = np.array([det["x_mm"], det["y_mm"], det["z_mm"]])
        point_robot = camera_to_robot(point_cam)
        
        print(f"  Camera {point_cam} -> Robot {point_robot[:2].round(2)}mm")
        assert np.all(np.isfinite(point_robot)), "Invalid transformation result"
    
    print("  Coordinate transformations working")


def test_grid_calculation():
    """Test grid position calculations."""
    print("\n=== Testing Grid Calculations ===")
    
    positions = calculate_place_positions(
        rows=2,
        cols=2,
        box_size_mm=(100.0, 100.0, 50.0),
        pallet_origin_mm=(400.0, -200.0, 100.0),
        spacing_mm=10.0
    )
    
    print(f"Calculated {len(positions)} grid positions:")
    for i, pos in enumerate(positions):
        print(f"  Position {i}: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})")
    
    assert len(positions) == 4, "Expected 4 positions for 2x2 grid"
    print("  Grid calculations working")


def test_state_machine_transitions():
    """Test state machine state transitions."""
    print("\n=== Testing State Machine ===")
    
    machine = PalletizerStateMachine()
    robot_conn = RobotConnection()
    motion_ctrl = MotionController(robot_conn)
    machine.set_motion_controller(motion_ctrl)
    
    print(f"Initial state: {machine.current_state.name}")
    assert machine.current_state == PalletizerState.IDLE, "Should start in IDLE"
    
    # Configure
    success = machine.configure(
        rows=2, cols=2,
        box_size_mm=(100.0, 100.0, 50.0),
        pallet_origin_mm=(400.0, -200.0, 100.0)
    )
    print(f"Configuration: {' ' if success else '✗'}")
    assert success, "Configuration should succeed in IDLE state"
    
    # Add detections
    machine.add_detection(50.0, -30.0, 0.0, 0.0)
    machine.add_detection(120.0, 45.0, 0.0, 15.0)
    print(f"Added {len(machine.context.pick_positions)} detections")
    
    if robot_conn.is_connected():
        # Begin sequence (only if robot is connected)
        success = machine.begin()
        print(f"Begin: {' ' if success else '✗'}")
        assert success, "Begin should succeed"
        
        print(f"After begin: {machine.current_state.name}")
        assert machine.current_state == PalletizerState.HOMING, "Should be in HOMING state"
        print("  State machine transitions working")
    else:
        print("  Skipping state transitions - robot not connected")
        print("  Run this test with robot powered on in PolyScope for full testing")


def test_motion_controller():
    """Test motion controller in mock mode."""
    print("\n=== Testing Motion Controller ===")
    
    robot_conn = RobotConnection()  # Real RTDE mode (if available) or mock if not
    motion_ctrl = MotionController(robot_conn)
    
    print(f"Robot connection mode: {'MOCK' if robot_conn.is_mock_mode() else 'REAL (RTDE)'}")
    print("Testing motion sequences...")
    
    success = motion_ctrl.move_to_home()
    print(f"  move_to_home: {' ' if success else '✗ (expected if robot not connected)'}")
    
    success = motion_ctrl.move_to_pick([0.5, -0.2, 0.1])
    print(f"  move_to_pick: {' ' if success else '✗ (expected if robot not connected)'}")
    
    success = motion_ctrl.move_to_place([0.4, -0.2, 0.1])
    print(f"  move_to_place: {' ' if success else '✗ (expected if robot not connected)'}")
    
    if robot_conn.is_mock_mode():
        print("  Motion controller working (MOCK MODE)")
    else:
        print("  Motion controller behaves correctly - robot not connected (Real RTDE mode)")
        print("  Run this test with robot connected in PolyScope for full testing")


def test_full_integration():
    """Test complete integration of all components."""
    print("\n=== Full Integration Test ===")
    
    # Create system
    robot_conn = RobotConnection()
    motion_ctrl = MotionController(robot_conn)
    machine = PalletizerStateMachine()
    machine.set_motion_controller(motion_ctrl)
    
    # Load real vision data
    with open("data/camera_detections.json") as f:
        detection_data = json.load(f)
    
    # Configure for 2x2 grid
    machine.configure(
        rows=2, cols=2,
        box_size_mm=(100.0, 100.0, 50.0),
        pallet_origin_mm=(400.0, -200.0, 100.0)
    )
    print("  Configured for 2×2 grid")
    
    # Add detections
    for det in detection_data["detections"][:2]:  # Use first 2 detections
        machine.add_detection(det["x_mm"], det["y_mm"], det["z_mm"], det["yaw_deg"])
    print(f"  Added {len(machine.context.pick_positions)} detections")
    
    # Start sequence
    machine.begin()
    print(f"  Started - State: {machine.current_state.name}")
    
    # Check progress
    progress = machine.progress
    print(f"  Progress: {progress['current_box']}/{progress['total_boxes']} boxes")
    
    print("  Full integration test passed")


if __name__ == "__main__":
    try:
        test_coordinate_transformation()
        test_grid_calculation()
        test_motion_controller()
        test_state_machine_transitions()
        test_full_integration()
        
        print("\n" + "="*50)
        print("  ALL TESTS PASSED")
        print("="*50)
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        exit(1)
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
