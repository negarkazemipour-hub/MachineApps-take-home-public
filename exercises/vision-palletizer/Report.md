# Vision Palletizer Assignment Report

## Overview
This report documents the implementation of a backend system for vision-based palletizing with a Universal Robot UR5e. The solution includes coordinate transformations, grid calculation, robot motion control, a state machine, a REST API, and testing, as required by the assignment.

## Implemented Features

### 1. Coordinate Transformations
- **File:** `backend/transforms/coordinate.py`
- Converts 3D points from the camera frame to the robot base frame using ZYX Euler angles and translation, as specified in the assignment.
- Functions: `build_rotation_matrix`, `camera_to_robot`, `robot_to_camera`, `build_homogeneous_transform`.
The above functions are completed.

### 2. Palletizing Grid Calculation
- **File:** `backend/palletizer/grid.py`
- Calculates N×M center of the grid positions for placing boxes on a pallet, with configurable box size, spacing, and origin.
- Row-major order, supports any rectangular grid, converts to meters for robot use.
- Assumed there will be 1 spacing distance between boxes.

### 3. Robot Motion Control
- **File:** `backend/robot/motion.py`
- Implements safe pick-and-place sequences: approach, descend, grip/release, retract.
- Methods: `move_to_home`, `move_to_pick`, `move_to_place`, gripper control (mocked).
- Safety: 100mm approach height, slow descent, mock mode for testing.

### 4. State Machine
- **File:** `backend/palletizer/state_machine.py`
- Uses `vention-state-machine` to manage the palletizing lifecycle: IDLE → HOMING → PICKING → PLACING → IDLE, with FAULT and recovery.
- Handles configuration, detection, progress tracking, and error management.

### 5. REST API
- **File:** `backend/api/routes.py`
- FastAPI endpoints for configuring, starting, stopping, resetting, and monitoring the palletizer.
- Endpoints for simulating vision detections and debugging transformations.

### 6. Testing
- **Files:** `backend/tests/test_transforms.py`, `test_grid.py`, `test_state_machine.py`, `integration_test.py`
- Unit tests for transformations, grid, and state machine; integration test for full workflow.

## Design Decisions
- ZYX Euler angles for camera orientation, as required.
- All coordinates in mm unless converted to meters for robot.
- State machine pattern for robust logic.
- RESTful API with Pydantic validation and debug endpoints.
- Mock mode for development without hardware.


## Acceptance Criteria Coverage
- [x] Camera-to-robot transformation
- [x] Grid calculation from parameters
- [x] Row-by-row filling
- [x] Home position on startup
- [x] Pick and place sequences with approach/retract
- [x] Approach height ≥ 50mm (uses 100mm)
- [x] State machine lifecycle
- [x] FAULT state and recovery
- [x] REST API for all operations
- [x] Unit and integration tests

## To Run the Tests
Run the following command.
- pytest exercises/vision-palletizer/backend/tests/

![Had to enable this for sending request, even though still get the request for enabling remote control on the robot](image.png)
