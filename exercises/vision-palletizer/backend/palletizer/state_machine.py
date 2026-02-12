"""
Palletizer State Machine

Manages the lifecycle of palletizing operations using vention-state-machine.
Documentation: https://docs.vention.io/docs/state-machine
"""

from enum import Enum, auto
from typing import Optional
from dataclasses import dataclass, field

from state_machine.core import StateMachine, BaseTriggers
from state_machine.defs import StateGroup, State, Trigger
from state_machine.decorators import on_enter_state, on_state_change

import numpy as np
try:
    from ..transforms.coordinate import camera_to_robot
except Exception:
    from transforms.coordinate import camera_to_robot
try:
    from .grid import calculate_place_positions
except Exception:
    from palletizer.grid import calculate_place_positions


class PalletizerState(Enum):
    """Palletizer operation states."""
    IDLE = auto()
    HOMING = auto()
    PICKING = auto()
    PLACING = auto()
    FAULT = auto()


class Running(StateGroup):
    """Active operation states."""
    homing: State = State()
    picking: State = State()
    placing: State = State()


class States:
    running = Running()


class Triggers:
    """Named events that initiate transitions."""
    finished_homing = Trigger("finished_homing")
    finished_picking = Trigger("finished_picking")
    finished_placing = Trigger("finished_placing")
    cycle_complete = Trigger("cycle_complete")
    stop = Trigger("stop")


TRANSITIONS = [
    Trigger("start").transition("ready", States.running.homing),
    Triggers.finished_homing.transition(States.running.homing, States.running.picking),
    Triggers.finished_picking.transition(States.running.picking, States.running.placing),
    Triggers.finished_placing.transition(States.running.placing, States.running.picking),
    Triggers.cycle_complete.transition(States.running.placing, "ready"),
    Triggers.stop.transition(States.running.homing, "ready"),
    Triggers.stop.transition(States.running.picking, "ready"),
    Triggers.stop.transition(States.running.placing, "ready"),
]


@dataclass
class PalletizerContext:
    """Shared context for state machine operations."""
    rows: int = 2
    cols: int = 2
    box_size_mm: tuple[float, float, float] = (100.0, 100.0, 50.0)
    pallet_origin_mm: tuple[float, float, float] = (400.0, -200.0, 100.0)
    current_box_index: int = 0
    total_boxes: int = 0
    # Vision-detected positions in camera frame (acceptance criterion #1)
    pick_positions: list[tuple[float, float, float, float]] = field(default_factory=list)
    # Transformed to robot frame for motion control (acceptance criterion #1)
    pick_positions_robot: list[tuple[float, float, float]] = field(default_factory=list)
    # Pre-calculated grid positions in robot frame (acceptance criterion #2, #3)
    place_positions: list[tuple[float, float, float]] = field(default_factory=list)
    error_message: str = ""


class PalletizerStateMachine(StateMachine):
    """
    State machine for palletizing operations.
    
    Usage:
        machine = PalletizerStateMachine()
        machine.configure(rows=2, cols=2, ...)
        machine.set_motion_controller(controller)
        machine.add_detection(x, y, z, yaw)  # From vision system
        machine.begin()  # Start the cycle
    """
    
    def __init__(self):
        super().__init__(
            states=States,
            transitions=TRANSITIONS,
            enable_last_state_recovery=False,
        )
        self.context = PalletizerContext()
        # Injected by API/main to control robot motion
        self._motion_controller = None
    
    def set_motion_controller(self, controller) -> None:
        """Dependency injection: Set the motion controller for robot operations."""        
        self._motion_controller = controller
    
    @property
    def current_state(self) -> PalletizerState:
        """Get current state. Note: library uses format 'Running_homing' not 'running.homing'."""
        state_str = self.state
        mapping = {
            "ready": PalletizerState.IDLE,
            "fault": PalletizerState.FAULT,
            "Running_homing": PalletizerState.HOMING,
            "Running_picking": PalletizerState.PICKING,
            "Running_placing": PalletizerState.PLACING,
        }
        return mapping.get(state_str, PalletizerState.IDLE)
    
    @property
    def progress(self) -> dict:
        """Get current progress: state, current_box, total_boxes, error."""
        return {
            "state": self.current_state.name,
            "current_box": self.context.current_box_index,
            "total_boxes": self.context.total_boxes,
            "error": self.context.error_message if self.context.error_message else None,
        }
    
    def configure(
        self,
        rows: int,
        cols: int,
        box_size_mm: tuple[float, float, float],
        pallet_origin_mm: tuple[float, float, float],
    ) -> bool:
        """Configure palletizing parameters. Only valid in IDLE state."""
        if self.current_state != PalletizerState.IDLE:
            return False
        
        self.context.rows = rows
        self.context.cols = cols
        self.context.box_size_mm = box_size_mm
        self.context.pallet_origin_mm = pallet_origin_mm
        self.context.total_boxes = rows * cols
        self.context.current_box_index = 0
        
        # Pre calculate all grid positions (acceptance criterion #2, #3)
        self.context.place_positions = calculate_place_positions(
            rows, cols, box_size_mm, pallet_origin_mm
        )
        
        # Convert mm to meters (RTDE interface expects SI units)
        self.context.place_positions = [
            tuple(p / 1000.0 for p in pos) for pos in self.context.place_positions
        ]
        
        return True
    
    def add_detection(self, x_mm: float, y_mm: float, z_mm: float, yaw_deg: float = 0.0) -> bool:
        """Add a detected pick position from vision system."""
        self.context.pick_positions.append((x_mm, y_mm, z_mm, yaw_deg))
        
        # Transform from camera frame to robot frame (acceptance criterion #1)
        point_cam = np.array([x_mm, y_mm, z_mm])
        point_robot = camera_to_robot(point_cam)
        self.context.pick_positions_robot.append(tuple(point_robot / 1000.0))
        
        return True
    
    # added the exception handling and check the state where there no boxes to pick
    def begin(self) -> bool:
        """Start the palletizing sequence."""
        if self.current_state != PalletizerState.IDLE:
            return False
        # Acceptance criterion #3: Only start if boxes have been detected and configured
        if self.context.total_boxes == 0:
            return False
        try:
            self.trigger("start")
            return True
        except Exception as e:
            print(f"Error starting palletizer: {e}")
            return False
    
    def stop(self) -> bool:
        """Stop the palletizing sequence and return to IDLE."""
        if self.current_state == PalletizerState.IDLE:
            return True
        try:
            # Trigger transition to ready (IDLE) state from any running state
            self.trigger("stop")
            return True
        except Exception as e:
            print(f"Error stopping palletizer: {e}")
            return False
    
    def reset(self) -> bool:
        """Reset from FAULT state to IDLE (acceptance criterion #8)."""
        try:
            # Use library's RESET trigger to transition from fault to ready
            self.trigger(BaseTriggers.RESET.value)
            self.context.error_message = ""
            return True
        except Exception as e:
            print(f"Error resetting: {e}")
            return False
    
    def fault(self, message: str) -> bool:
        """Transition to FAULT state with an error message."""
        self.context.error_message = message
        try:
            self.trigger(BaseTriggers.TO_FAULT.value)
            return True
        except Exception as e:
            print(f"Error transitioning to fault: {e}")
            return False

    # State Entry Callbacks - Implement your business logic here
    
    @on_enter_state(States.running.homing)
    def on_enter_homing(self, _):
        """
        Initialize homing sequence:
        1. Command robot to move to home position
        2. Wait for motion to complete
        3. Call self.trigger('finished_homing') when done
        """
        if self._motion_controller is None:
            print("Error: Motion controller not set")
            self.fault("Motion controller not initialized")
            return
        
        try:
            # Move to home position (acceptance criterion #4)
            if self._motion_controller.move_to_home():
                print("Homing complete")
                self.trigger("finished_homing")
            else:
                self.fault("Failed to move to home position")
        except Exception as e:
            print(f"Error during homing: {e}")
            self.fault(f"Homing failed: {str(e)}")
    
    @on_enter_state(States.running.picking)
    def on_enter_picking(self, _):
        """
        Execute pick sequence:
        1. Get next pick position from vision detections
        2. Pick the object
        3. Call self.trigger('finished_picking') when done
        """
        if self._motion_controller is None:
            self.fault("Motion controller not set")
            return
        
        if self.context.current_box_index >= len(self.context.pick_positions_robot):
            # No more picks - transition to placing phase
            self.trigger("finished_picking")
            return
        
        try:
            # Get next pick position
            pick_pos = self.context.pick_positions_robot[self.context.current_box_index]
            print(f"Picking box {self.context.current_box_index}: {pick_pos}")
            
            # Execute pick
            if self._motion_controller.move_to_pick(list(pick_pos)):
                print(f"Pick {self.context.current_box_index} complete")
                self.trigger("finished_picking")
            else:
                self.fault(f"Failed to pick box {self.context.current_box_index}")
        except Exception as e:
            print(f"Error during picking: {e}")
            self.fault(f"Pick failed: {str(e)}")
    
    @on_enter_state(States.running.placing)
    def on_enter_placing(self, _):
        """
        Execute place sequence:
        1. Get next place position from grid
        2. Place the object
        3. Increment current_box_index
        4. Call self.trigger('cycle_complete') if all done, else self.trigger('finished_placing')
        """
        if self._motion_controller is None:
            self.fault("Motion controller not set")
            return
        
        if self.context.current_box_index >= len(self.context.place_positions):
            # All boxes placed - cycle complete, reset index for next cycle
            self.trigger("cycle_complete")
            self.context.current_box_index = 0
            return
        
        try:
            # Get next place position
            place_pos = self.context.place_positions[self.context.current_box_index]
            print(f"Placing box at position {self.context.current_box_index}: {place_pos}")
            
            # Execute place
            if self._motion_controller.move_to_place(list(place_pos)):
                print(f" Place {self.context.current_box_index} complete")
                self.context.current_box_index += 1
                
                # Check if all boxes placed
                if self.context.current_box_index >= len(self.context.place_positions):
                    print("All boxes placed!")
                    self.trigger("cycle_complete")
                else:
                    # Continue with next pick
                    self.trigger("finished_placing")
            else:
                self.fault(f"Failed to place box {self.context.current_box_index}")
        except Exception as e:
            print(f"Error during placing: {e}")
            self.fault(f"Place failed: {str(e)}")
    
    @on_state_change
    def on_any_state_change(self, old_state: str, new_state: str, trigger: str):
        """Called on every state transition. Useful for logging."""
        print(f"State transition: {old_state} --{trigger}--> {new_state}")

