"""Tests for palette integrity, app.py helpers, and realistic pet-portrait E2E pipeline."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app
from core import DEFAULT_GRID_SIZE, GRID_SIZES, _ciede2000_distance, _rgb_to_lab
from palette import LEGACY_TO_MARD, PALETTE


class _DummyUploadedFile:
    """Minimal UploadedFile stub for testing app._run_pipeline without Streamlit runtime."""

    def __init__(self, name: str, data: bytes, file_id: str | None = "fid-1") -> None:
        self.name = name
        self._data = data
        self.size = len(data)
        self.file_id = file_id

    def getvalue(self) -> bytes:
        return self._data


def _make_synthetic_pet_portrait(width: int = 600, height: int = 480) -> bytes:
    """Create a structured synthetic pet portrait (not random noise) as JPEG bytes."""
    img = Image.new("RGB", (width, height), (250, 250, 250))  # light studio background
    draw = ImageDraw.Draw(img)

    # Pointy ears
    draw.polygon([(190, 170), (225, 65), (275, 145)], fill=(95, 65, 50))
    draw.polygon([(410, 170), (375, 65), (325, 145)], fill=(95, 65, 50))
    draw.polygon([(208, 155), (228, 92), (260, 145)], fill=(235, 165, 175))
    draw.polygon([(392, 155), (372, 92), (340, 145)], fill=(235, 165, 175))

    # Head + fur shading
    draw.ellipse([180, 110, 420, 355], fill=(130, 92, 72))
    draw.ellipse([215, 225, 385, 345], fill=(220, 185, 140))

    # Dark eyes with white highlights
    draw.ellipse([235, 185, 275, 225], fill=(24, 24, 24))
    draw.ellipse([325, 185, 365, 225], fill=(24, 24, 24))
    draw.ellipse([246, 194, 258, 206], fill=(255, 255, 255))
    draw.ellipse([336, 194, 348, 206], fill=(255, 255, 255))

    # Pink nose & teal collar
    draw.polygon([(285, 250), (315, 250), (300, 272)], fill=(238, 130, 165))
    draw.rectangle([215, 345, 385, 395], fill=(40, 165, 155))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


class TestPaletteIntegrity(unittest.TestCase):
    """Verify fixed 24-color palette consistency and perceptual separation."""

    def test_palette_count_and_uniqueness(self) -> None:
        self.assertEqual(len(PALETTE), 24)
        codes = [c["code"] for c in PALETTE]
        names = [c["name"] for c in PALETTE]
        hexes = [c["hex"].upper() for c in PALETTE]
        rgbs = [c["rgb"] for c in PALETTE]

        self.assertEqual(len(set(codes)), 24)
        for code in codes:
            self.assertRegex(code, r"^[ABCDEFGHM]\d{1,2}$")
        self.assertEqual(len(LEGACY_TO_MARD), 24)
        self.assertEqual(list(LEGACY_TO_MARD.values()), codes)
        self.assertEqual(len(set(names)), 24)
        self.assertEqual(len(set(hexes)), 24)
        self.assertEqual(len(set(rgbs)), 24)

    def test_palette_hex_matches_rgb(self) -> None:
        for color in PALETTE:
            hex_str = color["hex"]
            self.assertRegex(hex_str, r"^#[0-9A-Fa-f]{6}$")
            expected_rgb = (
                int(hex_str[1:3], 16),
                int(hex_str[3:5], 16),
                int(hex_str[5:7], 16),
            )
            self.assertEqual(color["rgb"], expected_rgb, msg=f"Mismatch on {color['code']}")

    def test_palette_pairwise_perceptual_separation(self) -> None:
        """No two palette colors should be near-duplicates in CIEDE2000 space."""
        rgbs = np.array([c["rgb"] for c in PALETTE], dtype=np.float64)
        labs = _rgb_to_lab(rgbs)
        dist_matrix = _ciede2000_distance(labs[:, np.newaxis, :], labs[np.newaxis, :, :])
        np.fill_diagonal(dist_matrix, np.inf)
        min_delta_e = float(np.min(dist_matrix))
        self.assertGreater(min_delta_e, 5.0, msg=f"Closest palette pair deltaE too small: {min_delta_e:.2f}")


class TestAppHelpersAndE2E(unittest.TestCase):
    """Tests for app.py helpers and realistic pet-portrait E2E execution."""

    def test_build_export_stem_cleaning(self) -> None:
        self.assertEqual(app._build_export_stem("my_cat-01.jpg"), "my_cat-01")
        self.assertEqual(app._build_export_stem("橘猫 照片(1).png"), "橘猫_照片_1")
        self.assertEqual(app._build_export_stem("...!!!.webp"), "pet")
        self.assertEqual(app._build_export_stem("  dog  .jpeg"), "dog")

    def test_swatch_data_uri_encodes_hex(self) -> None:
        uri = app._swatch_data_uri("#E53935")
        self.assertTrue(uri.startswith("data:image/svg+xml;utf8,"))
        self.assertIn("%23E53935", uri)

    def test_file_token_uses_file_id_or_fallback(self) -> None:
        f_with_id = _DummyUploadedFile("cat.jpg", b"abc", file_id="id-123")
        f_no_id = _DummyUploadedFile("cat.jpg", b"abc", file_id=None)
        self.assertEqual(app._file_token(f_with_id), "id-123")
        self.assertEqual(app._file_token(f_no_id), ("cat.jpg", 3))

    def test_run_pipeline_e2e_synthetic_pet_portrait(self) -> None:
        """Full app._run_pipeline E2E test on a structured pet portrait (with & without bg mask)."""
        jpeg_bytes = _make_synthetic_pet_portrait()
        uploaded = _DummyUploadedFile("布偶猫_正面.jpg", jpeg_bytes)

        res_full = app._run_pipeline(uploaded, grid_size=40, offset_x=0.0, offset_y=-0.1, ignore_bg=False)
        self.assertFalse(res_full["is_low_res"])
        self.assertEqual(res_full["total_beads"], 40 * 40)
        self.assertEqual(res_full["empty_cells"], 0)
        self.assertEqual(res_full["png_filename"], "perler_布偶猫_正面_40x40.png")
        self.assertEqual(res_full["pdf_filename"], "perler_布偶猫_正面_40x40.pdf")
        self.assertTrue(res_full["png_bytes"].startswith(b"\x89PNG"))
        self.assertTrue(res_full["pdf_bytes"].startswith(b"%PDF-"))

        res_nobg = app._run_pipeline(uploaded, grid_size=40, offset_x=0.0, offset_y=-0.1, ignore_bg=True)
        self.assertGreater(res_nobg["empty_cells"], 0)
        self.assertEqual(res_nobg["total_beads"] + res_nobg["empty_cells"], 40 * 40)
        used_codes = {item["code"] for item in res_nobg["stats"]}
        # Collar (Mard C15 teal) and dark eyes (Mard H7 black) should be recognized
        self.assertIn("C15", used_codes)
        self.assertIn("H7", used_codes)

    def test_grid_size_constants(self) -> None:
        self.assertEqual(GRID_SIZES, (14, 29, 40, 50, 58))
        self.assertEqual(DEFAULT_GRID_SIZE, 29)
        for size in GRID_SIZES:
            self.assertIn(size, app.GRID_SIZE_LABELS)

    def test_run_pipeline_smoke_min_and_max_grid_sizes(self) -> None:
        """Smoke-test _run_pipeline on smallest (14) and largest (58) grid sizes."""
        jpeg_bytes = _make_synthetic_pet_portrait()
        uploaded = _DummyUploadedFile("smoke_pet.jpg", jpeg_bytes)
        for size in (14, 58):
            res = app._run_pipeline(uploaded, grid_size=size, ignore_bg=False)
            self.assertEqual(res["total_beads"], size * size)
            self.assertTrue(res["png_bytes"].startswith(b"\x89PNG"))
            self.assertTrue(res["pdf_bytes"].startswith(b"%PDF-"))

    def test_run_pipeline_bg_safety_guard_force_and_missing_border_color(self) -> None:
        """Test bg safety guard, force_bg override, and manual border-color miss hint."""
        buf = io.BytesIO()
        Image.new("RGB", (200, 200), (121, 85, 72)).save(buf, format="PNG")
        uploaded = _DummyUploadedFile("brown_dog.png", buf.getvalue())

        # Auto mode triggers safety guard and skips erasing
        res_guarded = app._run_pipeline(
            uploaded,
            grid_size=29,
            ignore_bg=True,
            bg_target_index=None,
            force_bg=False,
            denoise_mode="off",
        )
        self.assertIsNotNone(res_guarded["bg_guard_ratio"])
        self.assertGreater(res_guarded["bg_guard_ratio"], 0.9)
        self.assertEqual(res_guarded["empty_cells"], 0)
        self.assertEqual(res_guarded["total_beads"], 29 * 29)

        # Force override bypasses the 75% guard
        res_forced = app._run_pipeline(
            uploaded,
            grid_size=29,
            ignore_bg=True,
            bg_target_index=None,
            force_bg=True,
            denoise_mode="strong",
        )
        self.assertIsNone(res_forced["bg_guard_ratio"])
        self.assertEqual(res_forced["empty_cells"], 29 * 29)
        self.assertEqual(res_forced["total_beads"], 0)

        # Choosing a color not present on the border sets bg_not_found_on_border
        h2_idx = next(i for i, c in enumerate(PALETTE) if c["code"] == "H2")
        res_miss = app._run_pipeline(
            uploaded,
            grid_size=29,
            ignore_bg=True,
            bg_target_index=h2_idx,
            force_bg=True,
            denoise_mode="gentle",
        )
        self.assertTrue(res_miss["bg_not_found_on_border"])
        self.assertEqual(res_miss["empty_cells"], 0)


if __name__ == "__main__":
    unittest.main()
