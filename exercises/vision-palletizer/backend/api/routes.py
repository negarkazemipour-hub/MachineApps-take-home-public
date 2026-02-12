"""
Palletizer API Routes
====================

FastAPI routes for palletizer control.
"""

import json
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import numpy as np

# Import palletizer components using absolute package imports.
try:
    from ..palletizer.state_machine import PalletizerStateMachine
    from ..palletizer.grid import calculate_place_positions
    from ..robot.motion import MotionController
    from ..transforms.coordinate import camera_to_robot
except Exception:
    from palletizer.state_machine import PalletizerStateMachine
    from palletizer.grid import calculate_place_positions
    from robot.motion import MotionController
    from transforms.coordinate import camera_to_robot

router = APIRouter()

# Global state machine and motion controller instances
_palletizer_machine: Optional[PalletizerStateMachine] = None
_motion_controller: Optional[MotionController] = None


def initialize_palletizer(robot_connection) -> None:
    """Initialize the palletizer subsystem with robot connection."""
    global _palletizer_machine, _motion_controller
    _palletizer_machine = PalletizerStateMachine()
    _motion_controller = MotionController(robot_connection)
    _palletizer_machine.set_motion_controller(_motion_controller)


def get_palletizer() -> PalletizerStateMachine:
    """Get the global palletizer state machine."""
    if _palletizer_machine is None:
        raise HTTPException(status_code=500, detail="Palletizer not initialized")
    return _palletizer_machine


# ============================================================================
# Request/Response Models
# ============================================================================

class PalletConfig(BaseModel):
    """Configuration for palletizing operation."""
    
    rows: int = Field(..., ge=1, le=10, description="Number of rows in the grid")
    cols: int = Field(..., ge=1, le=10, description="Number of columns in the grid")
    box_width_mm: float = Field(..., gt=0, description="Box width in mm (X direction)")
    box_depth_mm: float = Field(..., gt=0, description="Box depth in mm (Y direction)")
    box_height_mm: float = Field(..., gt=0, description="Box height in mm (Z direction)")
    pallet_origin_x_mm: float = Field(..., description="Pallet origin X in mm")
    pallet_origin_y_mm: float = Field(..., description="Pallet origin Y in mm")
    pallet_origin_z_mm: float = Field(..., description="Pallet origin Z in mm")
    
    class Config:
        json_schema_extra = {
            "example": {
                "rows": 2,
                "cols": 2,
                "box_width_mm": 100.0,
                "box_depth_mm": 100.0,
                "box_height_mm": 50.0,
                "pallet_origin_x_mm": 400.0,
                "pallet_origin_y_mm": -200.0,
                "pallet_origin_z_mm": 100.0,
            }
        }


class VisionDetection(BaseModel):
    """Simulated vision detection of a box."""
    
    x_mm: float = Field(..., description="Box X position in camera frame (mm)")
    y_mm: float = Field(..., description="Box Y position in camera frame (mm)")
    z_mm: float = Field(..., description="Box Z position in camera frame (mm)")
    yaw_deg: Optional[float] = Field(0.0, description="Box rotation about Z (degrees)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "x_mm": 50.0,
                "y_mm": -30.0,
                "z_mm": 0.0,
                "yaw_deg": 15.0,
            }
        }


class StatusResponse(BaseModel):
    """Palletizer status response."""
    
    state: str = Field(..., description="Current state machine state")
    current_box: int = Field(..., description="Current box index (0-based)")
    total_boxes: int = Field(..., description="Total boxes to palletize")
    error: Optional[str] = Field(None, description="Error message if in FAULT state")


class ConfigResponse(BaseModel):
    """Configuration response."""
    
    success: bool
    message: str
    grid_size: Optional[str] = None


class CommandResponse(BaseModel):
    """Generic command response."""
    
    success: bool
    message: str


class TransformResponse(BaseModel):
    """Coordinate transformation debug response."""
    
    camera_frame: dict
    robot_frame: dict


class PositionsResponse(BaseModel):
    """Calculated positions response."""
    
    total_positions: int
    positions: list = Field(description="List of (x, y, z) place positions in meters")


# ============================================================================
# API Endpoints
# ============================================================================

@router.post("/configure", response_model=ConfigResponse)
async def configure_palletizer(config: PalletConfig):
    """
    Configure the palletizing operation.
    
    Sets up the grid dimensions, box size, and pallet origin.
    Can only be called when the palletizer is in IDLE state.
    """
    try:
        palletizer = get_palletizer()
        
        box_size_mm = (config.box_width_mm, config.box_depth_mm, config.box_height_mm)
        pallet_origin_mm = (config.pallet_origin_x_mm, config.pallet_origin_y_mm, config.pallet_origin_z_mm)
        
        if palletizer.configure(config.rows, config.cols, box_size_mm, pallet_origin_mm):
            grid_size = f"{config.rows}×{config.cols}"
            return ConfigResponse(
                success=True,
                message=f"Palletizer configured: {grid_size} grid with {config.rows * config.cols} positions",
                grid_size=grid_size,
            )
        else:
            return ConfigResponse(
                success=False,
                message="Cannot configure palletizer - not in IDLE state"
            )
    except Exception as e:
        return ConfigResponse(success=False, message=f"Configuration failed: {str(e)}")


@router.post("/start", response_model=CommandResponse)
async def start_palletizer():
    """
    Start the palletizing sequence.
    
    Begins the pick-and-place cycle.
    """
    try:
        palletizer = get_palletizer()
        
        # Check if detections are loaded
        if len(palletizer.context.pick_positions) == 0:
            return CommandResponse(
                success=False,
                message="No detections loaded. Use /vision/detect to add detections."
            )
        
        if palletizer.begin():
            return CommandResponse(
                success=True,
                message=f"Palletizing started. Picking {len(palletizer.context.pick_positions)} boxes"
            )
        else:
            return CommandResponse(
                success=False,
                message="Failed to start palletizing - check state and configuration"
            )
    except Exception as e:
        return CommandResponse(success=False, message=f"Start failed: {str(e)}")


@router.post("/stop", response_model=CommandResponse)
async def stop_palletizer():
    """
    Stop the palletizing sequence.
    
    Gracefully stops the operation and returns to IDLE state.
    """
    try:
        palletizer = get_palletizer()
        
        if palletizer.stop():
            return CommandResponse(success=True, message="Palletizing stopped")
        else:
            return CommandResponse(success=False, message="Failed to stop palletizing")
    except Exception as e:
        return CommandResponse(success=False, message=f"Stop failed: {str(e)}")


@router.post("/reset", response_model=CommandResponse)
async def reset_palletizer():
    """
    Reset from FAULT state.
    
    Clears the fault and returns to IDLE state.
    """
    try:
        palletizer = get_palletizer()
        
        if palletizer.reset():
            return CommandResponse(success=True, message="Palletizer reset to IDLE")
        else:
            return CommandResponse(success=False, message="Failed to reset palletizer")
    except Exception as e:
        return CommandResponse(success=False, message=f"Reset failed: {str(e)}")


@router.get("/status", response_model=StatusResponse)
async def get_status():
    """
    Get current palletizer status.
    
    Returns the current state, progress, and any error messages.
    """
    try:
        palletizer = get_palletizer()
        progress = palletizer.progress
        
        return StatusResponse(
            state=progress["state"],
            current_box=progress["current_box"],
            total_boxes=progress["total_boxes"],
            error=progress["error"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Status check failed: {str(e)}")


@router.post("/vision/detect", response_model=CommandResponse)
async def simulate_vision_detection(detection: VisionDetection):
    """
    Simulate a vision detection event.
    
    In a real system, this would come from the vision system.
    For this exercise, use this endpoint to simulate box detections.
    
    The coordinates are in the camera frame and must be transformed
    to the robot frame before use.
    """
    try:
        palletizer = get_palletizer()
        
        if palletizer.current_state.name != "IDLE":
            return CommandResponse(
                success=False,
                message="Can only add detections in IDLE state"
            )
        
        palletizer.add_detection(detection.x_mm, detection.y_mm, detection.z_mm, detection.yaw_deg)
        
        return CommandResponse(
            success=True,
            message=f"Detection added: ({detection.x_mm}, {detection.y_mm}, {detection.z_mm}) with yaw {detection.yaw_deg}°"
        )
    except Exception as e:
        return CommandResponse(success=False, message=f"Detection failed: {str(e)}")


# ============================================================================
# Helper/Debug Endpoints (Optional)
# ============================================================================

@router.get("/debug/positions", response_model=PositionsResponse)
async def get_calculated_positions():
    """
    Debug endpoint: Get all calculated place positions.
    
    Useful for verifying grid calculations without running the full sequence.
    """
    try:
        palletizer = get_palletizer()
        
        positions = [
            {"x": p[0], "y": p[1], "z": p[2]} 
            for p in palletizer.context.place_positions
        ]
        
        return PositionsResponse(
            total_positions=len(positions),
            positions=positions
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get positions: {str(e)}")


@router.post("/debug/transform", response_model=TransformResponse)
async def test_transform(detection: VisionDetection):
    """
    Debug endpoint: Test coordinate transformation.
    
    Transforms the input coordinates and returns both camera and robot frame values.
    Useful for verifying transformation math.
    """
    try:
        # Original camera frame
        point_cam = np.array([detection.x_mm, detection.y_mm, detection.z_mm])
        
        # Transform to robot frame
        point_robot = camera_to_robot(point_cam)
        
        return TransformResponse(
            camera_frame={
                "x_mm": detection.x_mm,
                "y_mm": detection.y_mm,
                "z_mm": detection.z_mm,
                "yaw_deg": detection.yaw_deg or 0.0,
            },
            robot_frame={
                "x_mm": float(point_robot[0]),
                "y_mm": float(point_robot[1]),
                "z_mm": float(point_robot[2]),
                "x_m": float(point_robot[0] / 1000.0),
                "y_m": float(point_robot[1] / 1000.0),
                "z_m": float(point_robot[2] / 1000.0),
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transform failed: {str(e)}")
