"""Tests for visualize_tracks utilities."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from regrex.utils.visualize_tracks import create_track_plot


class TestCreateTrackPlot:
    """Tests for create_track_plot function."""

    def test_excluded_bins_are_blank_and_do_not_set_limits(self):
        """An excluded bin may hold Inf or NaN; it must neither break nor stretch the axes."""
        output = np.ones((8, 2))
        target = np.ones((8, 2))
        target[2, 0] = np.inf
        target[5, 1] = np.nan
        mask = np.ones((8, 2), dtype=bool)
        mask[2, 0] = False
        mask[5, 1] = False
        fig = create_track_plot(output, target, ["a", "b"], mask=mask)
        for ax in fig.axes:
            low, high = ax.get_ylim()
            assert np.isfinite([low, high]).all() and high <= 1.1 + 1e-6
        plt.close(fig)

        with pytest.raises(ValueError, match="mask shape"):
            create_track_plot(output, target, ["a", "b"], mask=mask[:4])

    def test_create_track_plot_basic(self):
        """Test basic track plot creation."""
        # Create simple test data
        n_bins = 100
        n_celltypes = 3
        output = np.random.rand(n_bins, n_celltypes)
        target = np.random.rand(n_bins, n_celltypes)
        celltype_names = [f"Cell_{i}" for i in range(n_celltypes)]

        # Create plot
        fig = create_track_plot(output, target, celltype_names, sample_idx=0, title_prefix="Test")

        # Verify figure was created
        assert isinstance(fig, plt.Figure)

        # Clean up
        plt.close(fig)

    def test_axes_shape_is_2d(self):
        """Test that axes is 2D for all valid cell type counts."""
        n_bins = 100

        # Test with different numbers of cell types
        for n_celltypes in [1, 2, 8, 9, 16]:
            output = np.random.rand(n_bins, n_celltypes)
            target = np.random.rand(n_bins, n_celltypes)
            celltype_names = [f"Cell_{i}" for i in range(n_celltypes)]

            # Create plot
            fig = create_track_plot(output, target, celltype_names)

            # Get axes from the figure
            axes = fig.get_axes()

            # Calculate expected dimensions (adaptive columns with max 8 per row)
            max_cols = 8
            n_cols = min(n_celltypes, max_cols)
            n_groups = int(np.ceil(n_celltypes / n_cols))
            n_rows = n_groups * 2

            # Verify that we have the expected number of axes
            expected_axes_count = n_rows * n_cols
            assert len(axes) == expected_axes_count, (
                f"For {n_celltypes} celltypes: expected {expected_axes_count} axes, got {len(axes)}"
            )

            # Verify n_rows is always >= 2
            assert n_rows >= 2, f"n_rows should be >= 2, got {n_rows}"

            # Clean up
            plt.close(fig)

    def test_single_celltype(self):
        """Test with a single cell type."""
        n_bins = 50
        n_celltypes = 1
        output = np.random.rand(n_bins, n_celltypes)
        target = np.random.rand(n_bins, n_celltypes)
        celltype_names = ["Cell_0"]

        # Create plot
        fig = create_track_plot(output, target, celltype_names)

        # Verify figure was created
        assert isinstance(fig, plt.Figure)

        # With adaptive columns: n_cols = min(1, 8) = 1, n_rows = 2
        # Should have 2 rows (target + prediction), 1 column
        axes = fig.get_axes()
        assert len(axes) == 2  # 2 rows * 1 col

        # Clean up
        plt.close(fig)

    def test_many_celltypes(self):
        """Test with many cell types (multiple groups)."""
        n_bins = 100
        n_celltypes = 20
        output = np.random.rand(n_bins, n_celltypes)
        target = np.random.rand(n_bins, n_celltypes)
        celltype_names = [f"Cell_{i}" for i in range(n_celltypes)]

        # Create plot
        fig = create_track_plot(output, target, celltype_names)

        # Verify figure was created
        assert isinstance(fig, plt.Figure)

        # Should have 6 rows (3 groups * 2), 8 columns
        # n_groups = ceil(20/8) = 3, n_rows = 3 * 2 = 6
        axes = fig.get_axes()
        assert len(axes) == 48  # 6 rows * 8 cols

        # Clean up
        plt.close(fig)

    def test_title_with_prefix(self):
        """Test that title includes prefix."""
        n_bins = 50
        n_celltypes = 2
        output = np.random.rand(n_bins, n_celltypes)
        target = np.random.rand(n_bins, n_celltypes)
        celltype_names = ["Cell_0", "Cell_1"]

        # Create plot with prefix
        title_prefix = "Epoch 10"
        sample_idx = 5
        fig = create_track_plot(output, target, celltype_names, sample_idx=sample_idx, title_prefix=title_prefix)

        # Verify title includes both prefix and sample index
        expected_title = f"{title_prefix} - Sample {sample_idx}"
        assert fig._suptitle is not None
        assert fig._suptitle.get_text() == expected_title

        # Clean up
        plt.close(fig)

    def test_title_without_prefix(self):
        """Test that title works without prefix."""
        n_bins = 50
        n_celltypes = 2
        output = np.random.rand(n_bins, n_celltypes)
        target = np.random.rand(n_bins, n_celltypes)
        celltype_names = ["Cell_0", "Cell_1"]

        # Create plot without prefix
        sample_idx = 3
        fig = create_track_plot(output, target, celltype_names, sample_idx=sample_idx)

        # Verify title is just the sample index
        expected_title = f"Sample {sample_idx}"
        assert fig._suptitle is not None
        assert fig._suptitle.get_text() == expected_title

        # Clean up
        plt.close(fig)

    def test_shared_y_axis_range(self):
        """Regression: target and prediction rows must share the same y-axis range."""
        n_bins = 50
        # Prediction values far exceed target values to expose the bug
        target = np.full((n_bins, 1), 1.0)
        output = np.full((n_bins, 1), 10.0)
        celltype_names = ["Cell_0"]

        fig = create_track_plot(output, target, celltype_names)
        axes = fig.get_axes()
        # axes[0] = target row, axes[1] = prediction row
        assert axes[0].get_ylim() == axes[1].get_ylim()

        plt.close(fig)

    def test_empty_celltype_names_raises(self):
        """Regression: empty celltype_names must raise ValueError, not divide-by-zero."""
        import pytest

        n_bins = 50
        output = np.random.rand(n_bins, 0)
        target = np.random.rand(n_bins, 0)

        with pytest.raises(ValueError, match="celltype_names must not be empty"):
            create_track_plot(output, target, [])
