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
    EMPTY_CELL_INDEX,
    MAX_IMAGE_SIDE,
    _build_pdf_pattern_page,
    center_crop_square,
    count_colors,
    denoise_grid,
    draw_grid,
    export_pdf,
    has_cjk_font,
    load_image,
    mask_border_background,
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

    def test_denoise_grid_removes_isolated_speckle_preserves_line(self) -> None:
        """Isolated single-cell speckle should be removed while a connected line is kept."""
        grid = np.zeros((7, 7), dtype=np.int32)
        grid[3, 3] = 5  # isolated speckle
        grid[1, 1] = 2  # diagonal 2-cell line (should be preserved)
        grid[2, 2] = 2

        cleaned = denoise_grid(grid)
        self.assertEqual(int(cleaned[3, 3]), 0)
        self.assertEqual(int(cleaned[1, 1]), 2)
        self.assertEqual(int(cleaned[2, 2]), 2)

    def test_palette_dark_gray_and_teal_mapping(self) -> None:
        """Updated palette should map dark gray to C13 and teal to C24."""
        dark_gray = np.full((10, 10, 3), (84, 84, 84), dtype=np.uint8)
        teal = np.full((10, 10, 3), (38, 166, 154), dtype=np.uint8)

        c13_idx = next(i for i, c in enumerate(PALETTE) if c["code"] == "C13")
        c24_idx = next(i for i, c in enumerate(PALETTE) if c["code"] == "C24")

        self.assertTrue(np.all(quantize_to_palette(dark_gray, PALETTE) == c13_idx))
        self.assertTrue(np.all(quantize_to_palette(teal, PALETTE) == c24_idx))

    def test_center_crop_square_offsets(self) -> None:
        """Offset parameters should shift the square crop window toward edges."""
        img = Image.new("RGB", (200, 100), (0, 0, 0))
        # Paint left half red, right half blue
        for x in range(100):
            for y in range(100):
                img.putpixel((x, y), (255, 0, 0))
                img.putpixel((x + 100, y), (0, 0, 255))

        left_crop = center_crop_square(img, offset_x=-1.0)
        right_crop = center_crop_square(img, offset_x=1.0)
        self.assertEqual(left_crop.size, (100, 100))
        self.assertEqual(left_crop.getpixel((10, 50)), (255, 0, 0))
        self.assertEqual(right_crop.getpixel((10, 50)), (0, 0, 255))

    def test_pdf_pattern_page_nearest_upscale_stays_sharp(self) -> None:
        """Upscaling a crisp pattern onto A4 Page 1 with NEAREST should not introduce blended colors."""
        small = Image.new("RGB", (200, 200), (255, 255, 255))
        for x in range(100):
            for y in range(200):
                small.putpixel((x, y), (0, 0, 0))
        page = _build_pdf_pattern_page(small)
        unique_colors = {color for _, color in (page.getcolors() or [])}
        self.assertEqual(unique_colors, {(0, 0, 0), (255, 255, 255)})

    def test_mask_border_background_preserves_interior_and_excludes_from_counts(self) -> None:
        """Border-connected background should be masked to -1 while interior same color stays."""
        grid = np.zeros((7, 7), dtype=np.int32)  # 0 = C01 white background
        grid[1:6, 1:6] = 1  # pet body (C02 black)
        grid[3, 3] = 0  # white eye highlight inside pet body

        masked = mask_border_background(grid)
        self.assertEqual(int(masked[0, 0]), EMPTY_CELL_INDEX)
        self.assertEqual(int(masked[3, 3]), 0)  # interior white preserved

        stats = count_colors(masked, PALETTE)
        counts_by_code = {item["code"]: item["count"] for item in stats}
        self.assertEqual(counts_by_code.get("C01"), 1)
        self.assertEqual(counts_by_code.get("C02"), 24)

        img = draw_grid(masked, PALETTE, cell_px=20)
        self.assertEqual(img.mode, "RGB")

    def test_count_colors_validates_bounds(self) -> None:
        """count_colors should raise ValueError instead of IndexError on invalid indices."""
        with self.assertRaises(ValueError):
            count_colors(np.array([[len(PALETTE)]], dtype=np.int32), PALETTE)

        with self.assertRaises(ValueError):
            count_colors(np.array([[-2]], dtype=np.int32), PALETTE)

        with self.assertRaises(ValueError):
            count_colors(np.array([[EMPTY_CELL_INDEX]], dtype=np.int32), PALETTE, allow_empty=False)

        with self.assertRaises(ValueError):
            count_colors(np.zeros((2, 2), dtype=np.int32), [])

    def test_has_cjk_font_detects_missing_fonts(self) -> None:
        """has_cjk_font should return False when no CJK font candidates exist."""
        with patch("core._cjk_font_candidates", return_value=[]):
            self.assertFalse(has_cjk_font())

    def test_denoise_preserves_high_contrast_detail_removes_low_contrast_speckle(self) -> None:
        """1-cell white highlight on black eye should stay; low-contrast brown speckle should clean."""
        c01 = next(i for i, c in enumerate(PALETTE) if c["code"] == "C01")  # white
        c02 = next(i for i, c in enumerate(PALETTE) if c["code"] == "C02")  # black
        c20 = next(i for i, c in enumerate(PALETTE) if c["code"] == "C20")  # brown
        c23 = next(i for i, c in enumerate(PALETTE) if c["code"] == "C23")  # gray-brown

        # High-contrast 1-cell eye highlight
        eye_grid = np.full((7, 7), c02, dtype=np.int32)
        eye_grid[3, 3] = c01
        cleaned_eye = denoise_grid(eye_grid, palette=PALETTE)
        self.assertEqual(int(cleaned_eye[3, 3]), c01)

        # Low-contrast 1-cell fur speckle
        fur_grid = np.full((7, 7), c20, dtype=np.int32)
        fur_grid[3, 3] = c23
        cleaned_fur = denoise_grid(fur_grid, palette=PALETTE)
        self.assertEqual(int(cleaned_fur[3, 3]), c20)

    def test_mask_border_background_aborts_when_exceeding_max_empty_ratio(self) -> None:
        """Full-frame single-color grid should not be erased when max_empty_ratio is set."""
        full_pet = np.full((10, 10), 1, dtype=np.int32)
        result = mask_border_background(full_pet, max_empty_ratio=0.75)
        self.assertTrue(np.array_equal(result, full_pet))


if __name__ == "__main__":
    unittest.main()
