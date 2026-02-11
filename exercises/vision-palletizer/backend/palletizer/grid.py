"""
Palletizing Grid Calculations
============================

Calculate place positions for boxes in an N×M grid pattern.
"""

from typing import List, Tuple


def calculate_place_positions(
    rows: int,
    cols: int,
    box_size_mm: Tuple[float, float, float],
    pallet_origin_mm: Tuple[float, float, float],
    spacing_mm: float = 10.0,
) -> List[Tuple[float, float, float]]:
    """
    Calculate TCP positions for placing boxes in a grid pattern.

    Assumption:
    Grid fills row-by-row starting from the pallet origin:
    - Along X-axis: box_width + spacing
    - Along Y-axis: box_depth + spacing
    - Z remains constant = pallet height

    
    Args:
        rows: Number of rows (N) - along Y-axis
        cols: Number of columns (M) - along X-axis
        box_size_mm: (width, depth, height) of each box in mm
        pallet_origin_mm: (x, y, z) position of the first box (bottom-left)
        spacing_mm: Gap between adjacent boxes (default 10mm)
    
    Returns:
        List of (x, y, z) TCP target positions, ordered for row-by-row filling.
    """
    positions = []
    
    box_width, box_depth, box_height = box_size_mm
    origin_x, origin_y, origin_z = pallet_origin_mm
    
    dx = box_width + spacing_mm
    dy = box_depth + spacing_mm
    
    # Fill grid row-by-row (Y rows, then X columns within each row)
    for row in range(rows):
        for col in range(cols):
            # Calculate TCP position (center of the placement area)
            x = origin_x + col * dx
            y = origin_y + row * dy
            z = origin_z
            
            positions.append((x, y, z))
    
    return positions

