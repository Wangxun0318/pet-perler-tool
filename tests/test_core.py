"""Unit tests for core.py (PRD Chapter 9 minimum requirements + edge cases)."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    MAX_IMAGE_SIDE,
    center_crop_square,
    count_colors,
    draw_grid,
    export_pdf,
    load_image,
    pixelate,
    quantize_to_palette,
)
from palette import PALETTE


class TestCoreAlgorithms(unittest.TestCase):
    """Tests for Phase 1 core algorithms."""

    def test_pure_white_maps_to_c01(self) -> None:
        """Pure white image should quantize entirely to C01 (index 0)."""
        pixels = np.full((50, 50, 3), 255, dtype=np.uint8)
        index_grid = quantize_to_palette(pixels, PALETTE)
        c01_index = next(i for i, c in enumerate(PALETTE) if c["code"] == "C01")
        self.assertEqual(index_grid.shape, (50, 50))
        self.assertTrue(np.all(index_grid == c01_index))

    def test_pure_black_maps_to_c02(self) -> None:
        """Pure black image should quantize entirely to C02 (index 1)."""
        pixels = np.zeros((50, 50, 3), dtype=np.uint8)
        index_grid = quantize_to_palette(pixels, PALETTE)
        c02_index = next(i for i, c in enumerate(PALETTE) if c["code"] == "C02")
        self.assertEqual(index_grid.shape, (50, 50))
        self.assertTrue(np.all(index_grid == c02_index))

    def test_count_colors_total_equals_grid_cells(self) -> None:
        """Sum of bead counts returned by count_colors must equal total grid cells."""
        rng = np.random.default_rng(42)
        pixels = rng.integers(0, 256, size=(50, 50, 3), dtype=np.uint8)
        index_grid = quantize_to_palette(pixels, PALETTE)
        stats = count_colors(index_grid, PALETTE)

        total_count = sum(int(item["count"]) for item in stats)
        self.assertEqual(total_count, 50 * 50)
        counts = [int(item["count"]) for item in stats]
        self.assertEqual(counts, sorted(counts, reverse=True))

    def test_load_image_rgba_composited_on_white(self) -> None:
        """Transparent PNG should composite onto a white background before RGB conversion."""
        buf = io.BytesIO()
        rgba_img = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
        rgba_img.save(buf, format="PNG")
        buf.seek(0)

        loaded = load_image(buf)
        self.assertEqual(loaded.mode, "RGB")
        self.assertEqual(loaded.getpixel((0, 0)), (255, 255, 255))

    def test_load_image_rejects_non_image(self) -> None:
        """Non-image input should raise ValueError with user-facing prompt."""
        buf = io.BytesIO(b"this is not an image")
        with self.assertRaises(ValueError) as ctx:
            load_image(buf)
        self.assertIn("JPG / PNG / WEBP", str(ctx.exception))

    def test_load_image_downscales_oversized(self) -> None:
        """Images larger than MAX_IMAGE_SIDE should be scaled down proportionally."""
        buf = io.BytesIO()
        big_img = Image.new("RGB", (3000, 1500), (120, 80, 60))
        big_img.save(buf, format="PNG")
        buf.seek(0)

        loaded = load_image(buf)
        self.assertEqual(max(loaded.size), MAX_IMAGE_SIDE)
        self.assertEqual(loaded.size, (2000, 1000))

    def test_load_image_grayscale_converts_to_rgb(self) -> None:
        """Grayscale image should convert cleanly to RGB."""
        buf = io.BytesIO()
        gray = Image.new("L", (40, 40), 128)
        gray.save(buf, format="PNG")
        buf.seek(0)

        loaded = load_image(buf)
        self.assertEqual(loaded.mode, "RGB")
        self.assertEqual(loaded.getpixel((0, 0)), (128, 128, 128))

    def test_center_crop_and_pixelate_shapes(self) -> None:
        """center_crop_square and pixelate should produce expected square dimensions."""
        rect = Image.new("RGB", (200, 100), (200, 100, 50))
        cropped = center_crop_square(rect)
        self.assertEqual(cropped.size, (100, 100))

        pixels = pixelate(cropped, 30)
        self.assertEqual(pixels.shape, (30, 30, 3))

    def test_load_image_exif_orientation_transposed(self) -> None:
        """JPEG with EXIF orientation tag 6 (90° CW) should be rotated upright."""
        buf = io.BytesIO()
        raw = Image.new("RGB", (120, 60), (200, 120, 80))
        exif = raw.getexif()
        exif[274] = 6  # Orientation = Rotate 90 CW
        raw.save(buf, format="JPEG", exif=exif.tobytes())
        buf.seek(0)

        loaded = load_image(buf)
        self.assertEqual(loaded.size, (60, 120))

    def test_draw_grid_and_export_pdf_in_memory(self) -> None:
        """draw_grid and export_pdf should render pattern and 2-page PDF into BytesIO."""
        rng = np.random.default_rng(7)
        pixels = rng.integers(0, 256, size=(50, 50, 3), dtype=np.uint8)
        index_grid = quantize_to_palette(pixels, PALETTE)
        stats = count_colors(index_grid, PALETTE)

        grid_img = draw_grid(index_grid, PALETTE, cell_px=20)
        self.assertEqual(grid_img.mode, "RGB")
        self.assertGreater(grid_img.width, 1000)
        self.assertGreater(grid_img.height, 1000)

        pdf_buf = io.BytesIO()
        export_pdf(grid_img, stats, pdf_buf)
        pdf_bytes = pdf_buf.getvalue()
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertEqual(pdf_bytes.count(b"/Type /Page\n"), 2)

    def test_load_image_rgb_trns_composited_on_white(self) -> None:
        """RGB PNG with tRNS transparent color key should composite onto white."""
        buf = io.BytesIO()
        rgb_img = Image.new("RGB", (20, 20), (0, 0, 0))
        rgb_img.save(buf, format="PNG", transparency=(0, 0, 0))
        buf.seek(0)

        loaded = load_image(buf)
        self.assertEqual(loaded.mode, "RGB")
        self.assertEqual(loaded.getpixel((0, 0)), (255, 255, 255))

    def test_load_image_corrupt_exif_falls_back_gracefully(self) -> None:
        """Corrupt EXIF transpose failure should not block loading a valid image."""
        buf = io.BytesIO()
        Image.new("RGB", (40, 30), (100, 150, 200)).save(buf, format="JPEG")
        buf.seek(0)

        with patch("core.ImageOps.exif_transpose", side_effect=ValueError("bad exif")):
            loaded = load_image(buf)
        self.assertEqual(loaded.size, (40, 30))

    def test_load_image_decompression_bomb_raises_value_error(self) -> None:
        """DecompressionBombError should be converted to a user-friendly ValueError."""
        buf = io.BytesIO(b"fake")
        with patch("core.Image.open", side_effect=Image.DecompressionBombError("too big")):
            with self.assertRaises(ValueError) as ctx:
                load_image(buf)
        self.assertIn("分辨率过大", str(ctx.exception))

    def test_reject_bool_and_empty_grid_inputs(self) -> None:
        """Boolean dimensions and empty/out-of-range grids should raise ValueError."""
        img = Image.new("RGB", (20, 20), (255, 255, 255))
        with self.assertRaises(ValueError):
            pixelate(img, True)

        valid_grid = np.zeros((10, 10), dtype=np.int32)
        with self.assertRaises(ValueError):
            draw_grid(valid_grid, PALETTE, cell_px=True)

        with self.assertRaises(ValueError):
            draw_grid(np.empty((0, 0), dtype=np.int32), PALETTE)

        with self.assertRaises(ValueError):
            draw_grid(np.full((5, 5), len(PALETTE), dtype=np.int32), PALETTE)

    def test_export_pdf_supports_large_palette_stats(self) -> None:
        """PDF stats page should scale rows cleanly even with >38 colors."""
        large_stats = [
            {"code": f"C{i:02d}", "name": f"色{i}", "hex": "#888888", "count": 10}
            for i in range(1, 51)
        ]
        grid_img = draw_grid(np.zeros((30, 30), dtype=np.int32), PALETTE, cell_px=20)
        pdf_buf = io.BytesIO()
        export_pdf(grid_img, large_stats, pdf_buf)
        self.assertTrue(pdf_buf.getvalue().startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
