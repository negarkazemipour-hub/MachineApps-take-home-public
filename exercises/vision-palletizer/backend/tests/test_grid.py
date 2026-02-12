"""
Unit tests for grid position calculations.

Run with: pytest tests/test_grid.py -v
"""

import pytest
from backend.palletizer.grid import calculate_place_positions


class TestGridCalculations:
    """Test palletizing grid position calculations."""
    
    def test_single_box_grid(self):
        """Test grid with single box (1x1)."""
        positions = calculate_place_positions(
            rows=1,
            cols=1,
            box_size_mm=(100.0, 100.0, 50.0),
            pallet_origin_mm=(400.0, -200.0, 100.0),
            spacing_mm=10.0,
        )
        
        assert len(positions) == 1
        assert positions[0] == (400.0, -200.0, 100.0)
    
    def test_two_by_two_grid(self):
        """Test 2x2 grid layout."""
        positions = calculate_place_positions(
            rows=2,
            cols=2,
            box_size_mm=(100.0, 100.0, 50.0),
            pallet_origin_mm=(400.0, -200.0, 100.0),
            spacing_mm=10.0,
        )
        
        assert len(positions) == 4
        
        # Origin
        assert positions[0] == (400.0, -200.0, 100.0)
        
        # First row spacing (columns): X increases
        assert positions[1] == (400.0 + 110.0, -200.0, 100.0)
        
        # Second row (Y increases)
        assert positions[2] == (400.0, -200.0 + 110.0, 100.0)
        assert positions[3] == (400.0 + 110.0, -200.0 + 110.0, 100.0)
    
    def test_row_major_ordering(self):
        """Test that positions are ordered row-by-row (Y first, X within row)."""
        positions = calculate_place_positions(
            rows=2,
            cols=3,
            box_size_mm=(80.0, 120.0, 60.0),
            pallet_origin_mm=(500.0, -300.0, 150.0),
            spacing_mm=5.0,
        )
        
        # Should have 6 positions
        assert len(positions) == 6
        
        # Extract X and Y coordinates
        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]
        
        # First row (Y constant)
        assert ys[0] == ys[1] == ys[2]  # First 3 at same Y
        
        # Second row (Y increases)
        assert ys[3] == ys[4] == ys[5]  # Last 3 at same Y
        assert ys[3] > ys[0]  # Second row Y is larger
        
        # Within each row, X increases
        assert xs[0] < xs[1] < xs[2]  # First row
        assert xs[3] < xs[4] < xs[5]  # Second row
    
    def test_spacing_calculation(self):
        """Test that spacing is correctly applied."""
        box_width = 100.0
        box_depth = 100.0
        spacing = 20.0
        expected_x_step = box_width + spacing  # 120.0
        expected_y_step = box_depth + spacing  # 120.0
        
        positions = calculate_place_positions(
            rows=3,
            cols=3,
            box_size_mm=(box_width, box_depth, 50.0),
            pallet_origin_mm=(0.0, 0.0, 0.0),
            spacing_mm=spacing,
        )
        
        # Check X spacing within first row
        assert positions[1][0] - positions[0][0] == expected_x_step
        assert positions[2][0] - positions[1][0] == expected_x_step
        
        # Check Y spacing between rows
        assert positions[3][1] - positions[0][1] == expected_y_step
        assert positions[6][1] - positions[3][1] == expected_y_step
    
    def test_z_coordinate_constant(self):
        """Test that Z coordinate remains constant across grid."""
        origin_z = 250.0
        positions = calculate_place_positions(
            rows=3,
            cols=3,
            box_size_mm=(100.0, 100.0, 50.0),
            pallet_origin_mm=(400.0, -200.0, origin_z),
            spacing_mm=10.0,
        )
        
        # All Z values should equal origin Z
        for pos in positions:
            assert pos[2] == origin_z
    
    def test_zero_spacing(self):
        """Test grid with zero spacing (boxes touching)."""
        positions = calculate_place_positions(
            rows=2,
            cols=2,
            box_size_mm=(50.0, 60.0, 40.0),
            pallet_origin_mm=(100.0, 200.0, 50.0),
            spacing_mm=0.0,
        )
        
        # With zero spacing, step equals box size
        assert positions[1][0] - positions[0][0] == 50.0  # box_width
        assert positions[2][1] - positions[0][1] == 60.0  # box_depth
    
    def test_large_spacing(self):
        """Test grid with large spacing."""
        positions = calculate_place_positions(
            rows=2,
            cols=2,
            box_size_mm=(50.0, 50.0, 40.0),
            pallet_origin_mm=(0.0, 0.0, 0.0),
            spacing_mm=100.0,
        )
        
        # Step = 50 + 100 = 150
        assert positions[1][0] - positions[0][0] == 150.0
        assert positions[2][1] - positions[0][1] == 150.0
    
    def test_rectangular_grid_3x4(self):
        """Test non-square grid (3 rows, 4 cols)."""
        positions = calculate_place_positions(
            rows=3,
            cols=4,
            box_size_mm=(100.0, 100.0, 50.0),
            pallet_origin_mm=(400.0, -200.0, 100.0),
            spacing_mm=10.0,
        )
        
        assert len(positions) == 12
        
        # Check row structure
        # Row 0: indices 0, 1, 2, 3
        # Row 1: indices 4, 5, 6, 7
        # Row 2: indices 8, 9, 10, 11
        
        # Verify row 0 Y values
        for i in range(4):
            assert positions[i][1] == -200.0
        
        # Verify row 1 Y values (one step down)
        for i in range(4, 8):
            assert positions[i][1] == -200.0 + 110.0
        
        # Verify row 2 Y values (two steps down)
        for i in range(8, 12):
            assert positions[i][1] == -200.0 + 220.0
    
    def test_position_tuples(self):
        """Test that positions are returned as tuples."""
        positions = calculate_place_positions(
            rows=2,
            cols=2,
            box_size_mm=(100.0, 100.0, 50.0),
            pallet_origin_mm=(400.0, -200.0, 100.0),
            spacing_mm=10.0,
        )
        
        # Should be a list of tuples
        assert isinstance(positions, list)
        for pos in positions:
            assert isinstance(pos, tuple)
            assert len(pos) == 3
            assert all(isinstance(c, float) for c in pos)
    
    def test_negative_coordinates(self):
        """Test grid with negative coordinates in origin."""
        positions = calculate_place_positions(
            rows=2,
            cols=2,
            box_size_mm=(100.0, 100.0, 50.0),
            pallet_origin_mm=(-500.0, -400.0, -50.0),
            spacing_mm=10.0,
        )
        
        assert len(positions) == 4
        
        # Check that negative coordinates are preserved
        assert positions[0][0] == -500.0
        assert positions[0][1] == -400.0
        assert positions[0][2] == -50.0
        
        # Check correct spacing with negative values
        assert positions[1][0] == -500.0 + 110.0
        assert positions[2][1] == -400.0 + 110.0
    
    def test_float_precision(self):
        """Test calculations with floating point values."""
        positions = calculate_place_positions(
            rows=2,
            cols=2,
            box_size_mm=(100.5, 99.75, 50.25),
            pallet_origin_mm=(400.123, -200.456, 100.789),
            spacing_mm=10.5,
        )
        
        assert len(positions) == 4
        
        # All positions should be floats
        for pos in positions:
            for coord in pos:
                assert isinstance(coord, float)
    
    def test_readme_example(self):
        """Test with example from README configuration."""
        positions = calculate_place_positions(
            rows=2,
            cols=2,
            box_size_mm=(100.0, 100.0, 50.0),
            pallet_origin_mm=(400.0, -200.0, 100.0),
            spacing_mm=10.0,
        )
        
        assert len(positions) == 4
        
        # These should match the README example
        expected = [
            (400.0, -200.0, 100.0),
            (510.0, -200.0, 100.0),
            (400.0, -90.0, 100.0),
            (510.0, -90.0, 100.0),
        ]
        
        for actual, exp in zip(positions, expected):
            assert actual == exp


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
