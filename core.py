"""Core image processing and Perler bead pattern generation algorithms.

This module is strictly UI-agnostic (must NOT import streamlit) so it can be
reused directly by CLI scripts, Streamlit UI, or future standalone executables.
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
import os
from pathlib import Path
from typing import BinaryIO, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from palette import PALETTE, PaletteColor

# Centralized configuration parameters (PRD Chapter 5 & Chapter 8)
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".mpo")
SUPPORTED_IMAGE_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP", "MPO"})
GRID_SIZES: tuple[int, ...] = (14, 29, 40, 50, 58)
DEFAULT_GRID_SIZE: int = 29
MAX_IMAGE_SIDE: int = 2000
MAX_UPLOAD_MB: int = 15
MAX_UPLOAD_BYTES: int = MAX_UPLOAD_MB * 1024 * 1024
MIN_RECOMMENDED_SIZE: int = 100
DEFAULT_CELL_PX: int = 20
EMPTY_CELL_INDEX: int = -1
DEFAULT_CONTRAST_PROTECT_DELTA_E: float = 15.0
STRONG_CONTRAST_PROTECT_DELTA_E: float = 25.0
MAX_SAFE_EMPTY_RATIO: float = 0.75

MINOR_GRID_COLOR: str = "#CCCCCC"
MAJOR_GRID_COLOR: str = "#999999"
MAJOR_GRID_STEP: int = 5
COORD_TEXT_COLOR: str = "#444444"
PRINT_DPI: int = 300
A4_WIDTH_PX: int = 2480
A4_HEIGHT_PX: int = 3508

INVALID_IMAGE_MESSAGE: str = "请上传 JPG / PNG / WEBP / MPO 图片"
OVERSIZED_IMAGE_MESSAGE: str = "图片分辨率过大，请缩小后重试"


def load_image(path_or_file: str | Path | BinaryIO) -> Image.Image:
    """Load an image, normalize orientation/color mode, and cap its max side length.

    Steps:
        1. Open the image from a filesystem path or binary file-like object.
        2. Validate image format (JPG / PNG / WEBP / MPO).
        3. Apply EXIF orientation transpose.
        4. Composite transparent images onto a solid white background, then convert to RGB.
        5. Downscale proportionally with LANCZOS if the longer side exceeds 2000px.

    Args:
        path_or_file: Local image path or binary file-like object.

    Returns:
        Normalized PIL.Image.Image in RGB mode.

    Raises:
        ValueError: If the input cannot be decoded as a supported image format.
    """
    if hasattr(path_or_file, "seek"):
        try:
            path_or_file.seek(0)
        except (OSError, ValueError):
            pass

    try:
        with Image.open(path_or_file) as raw_img:
            if not raw_img.format or raw_img.format.upper() not in SUPPORTED_IMAGE_FORMATS:
                raise ValueError(INVALID_IMAGE_MESSAGE)
            try:
                img = ImageOps.exif_transpose(raw_img)
            except Exception:
                img = raw_img.copy()
            img.load()
    except ValueError:
        raise
    except Image.DecompressionBombError as exc:
        raise ValueError(OVERSIZED_IMAGE_MESSAGE) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(INVALID_IMAGE_MESSAGE) from exc

    has_alpha = (
        img.mode in ("RGBA", "LA", "PA", "RGBa")
        or "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white_bg, rgba).convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")

    width, height = img.size
    if max(width, height) > MAX_IMAGE_SIDE:
        img = img.copy()
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)

    return img


def center_crop_square(
    img: Image.Image,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> Image.Image:
    """Crop the image to a square using the shorter side, with optional offset.

    Args:
        img: Source PIL.Image.Image.
        offset_x: Horizontal crop offset in [-1.0, 1.0] (-1=left, 0=center, +1=right).
        offset_y: Vertical crop offset in [-1.0, 1.0] (-1=top, 0=center, +1=bottom).

    Returns:
        Square PIL.Image.Image of size (side, side) where side = min(width, height).
    """
    width, height = img.size
    side = min(width, height)
    clamped_x = max(-1.0, min(1.0, float(offset_x)))
    clamped_y = max(-1.0, min(1.0, float(offset_y)))

    max_left = width - side
    max_top = height - side
    left = int(round((max_left / 2.0) * (1.0 + clamped_x)))
    top = int(round((max_top / 2.0) * (1.0 + clamped_y)))
    left = max(0, min(max_left, left))
    top = max(0, min(max_top, top))
    return img.crop((left, top, left + side, top + side))


def pixelate(img: Image.Image, grid_size: int) -> np.ndarray:
    """Downsample an image to the target bead grid dimensions using LANCZOS resampling.

    Args:
        img: Source square (or arbitrary) RGB PIL.Image.Image.
        grid_size: Target width and height in bead cells (e.g., 14, 29, 40, 50, or 58).

    Returns:
        NumPy uint8 array of shape (grid_size, grid_size, 3) containing RGB values.

    Raises:
        ValueError: If grid_size is not a positive integer.
    """
    if isinstance(grid_size, bool) or not isinstance(grid_size, int) or grid_size <= 0:
        raise ValueError("grid_size 必须为正整数")

    rgb_img = img if img.mode == "RGB" else img.convert("RGB")
    resized = rgb_img.resize((grid_size, grid_size), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB array (..., 3) in [0, 255] to CIE L*a*b* (D65 illuminant)."""
    srgb = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )

    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    epsilon = (6.0 / 29.0) ** 3
    kappa = (29.0 / 6.0) ** 2 / 3.0
    delta = 4.0 / 29.0

    fx = np.where(x > epsilon, np.cbrt(x), kappa * x + delta)
    fy = np.where(y > epsilon, np.cbrt(y), kappa * y + delta)
    fz = np.where(z > epsilon, np.cbrt(z), kappa * z + delta)

    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1)


def _ciede2000_distance(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Compute vectorized CIEDE2000 perceptual color difference (Sharma et al. 2005)."""
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = np.sqrt(a1 * a1 + b1 * b1)
    c2 = np.sqrt(a2 * a2 + b2 * b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = np.power(c_bar, 7)
    pow25_7 = 25.0 ** 7
    g_factor = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + pow25_7)))

    a1p = (1.0 + g_factor) * a1
    a2p = (1.0 + g_factor) * a2
    c1p = np.sqrt(a1p * a1p + b1 * b1)
    c2p = np.sqrt(a2p * a2p + b2 * b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    d_lp = l2 - l1
    d_cp = c2p - c1p

    prod_cp = c1p * c2p
    dh = h2p - h1p
    d_hp_deg = np.where(
        prod_cp == 0.0,
        0.0,
        np.where(
            np.abs(dh) <= 180.0,
            dh,
            np.where(dh > 180.0, dh - 360.0, dh + 360.0),
        ),
    )
    d_hp = 2.0 * np.sqrt(prod_cp) * np.sin(np.radians(0.5 * d_hp_deg))

    lp_bar = 0.5 * (l1 + l2)
    cp_bar = 0.5 * (c1p + c2p)
    sum_h = h1p + h2p
    hp_bar = np.where(
        prod_cp == 0.0,
        sum_h,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * sum_h,
            np.where(sum_h < 360.0, 0.5 * (sum_h + 360.0), 0.5 * (sum_h - 360.0)),
        ),
    )

    t_val = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )
    d_theta = 30.0 * np.exp(-np.square((hp_bar - 275.0) / 25.0))
    cp_bar7 = np.power(cp_bar, 7)
    r_c = 2.0 * np.sqrt(cp_bar7 / (cp_bar7 + pow25_7))

    lp_minus_50_sq = np.square(lp_bar - 50.0)
    s_l = 1.0 + (0.015 * lp_minus_50_sq) / np.sqrt(20.0 + lp_minus_50_sq)
    s_c = 1.0 + 0.045 * cp_bar
    s_h = 1.0 + 0.015 * cp_bar * t_val
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    term_l = d_lp / s_l
    term_c = d_cp / s_c
    term_h = d_hp / s_h
    sq = term_l * term_l + term_c * term_c + term_h * term_h + r_t * term_c * term_h
    return np.sqrt(np.maximum(0.0, sq))


def denoise_grid(
    index_grid: np.ndarray,
    min_same_neighbors: int = 1,
    palette: Sequence[PaletteColor] | None = None,
    protect_contrast_delta_e: float = DEFAULT_CONTRAST_PROTECT_DELTA_E,
) -> np.ndarray:
    """Remove isolated single-cell color speckles while preserving lines and high-contrast details.

    Any cell whose 8-neighborhood has fewer than ``min_same_neighbors`` matching
    cells is replaced by the most frequent neighbor color (4-neighbors weighted
    slightly higher to break ties cleanly). When ``palette`` is provided and
    ``protect_contrast_delta_e > 0``, isolated cells whose CIEDE2000 color
    difference from their replacement meets or exceeds ``protect_contrast_delta_e``
    (e.g., a 1-cell white eye highlight inside a black pupil) are preserved.

    Args:
        index_grid: 2D NumPy integer array of palette indices.
        min_same_neighbors: Minimum matching cells in the 8-neighborhood required
            to keep a cell's color (default 1: only isolated single cells).
        palette: Optional palette sequence used to compute perceptual contrast protection.
        protect_contrast_delta_e: CIEDE2000 threshold above which an isolated cell is
            preserved as intentional high-contrast detail (default 15.0).

    Returns:
        Denoised 2D NumPy int32 array of the same shape.
    """
    grid = np.asarray(index_grid, dtype=np.int32)
    if grid.ndim != 2 or grid.size == 0 or min_same_neighbors <= 0:
        return grid.copy()

    rows, cols = grid.shape
    if rows < 2 or cols < 2:
        return grid.copy()

    delta_e_matrix: np.ndarray | None = None
    if palette is not None and len(palette) > 0 and protect_contrast_delta_e > 0:
        pal_rgb = np.array([c["rgb"] for c in palette], dtype=np.float64)
        pal_lab = _rgb_to_lab(pal_rgb)
        delta_e_matrix = _ciede2000_distance(
            pal_lab[:, np.newaxis, :],
            pal_lab[np.newaxis, :, :],
        )

    cleaned = grid.copy()
    for r in range(rows):
        r0 = max(0, r - 1)
        r1 = min(rows, r + 2)
        for c in range(cols):
            c0 = max(0, c - 1)
            c1 = min(cols, c + 2)
            center = int(grid[r, c])

            same_count = 0
            votes: dict[int, int] = {}
            for nr in range(r0, r1):
                for nc in range(c0, c1):
                    if nr == r and nc == c:
                        continue
                    val = int(grid[nr, nc])
                    if val == center:
                        same_count += 1
                    else:
                        # 4-neighbors get weight 2, diagonal neighbors get weight 1
                        weight = 2 if (nr == r or nc == c) else 1
                        votes[val] = votes.get(val, 0) + weight

            if same_count < min_same_neighbors and votes:
                best_color = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                if (
                    delta_e_matrix is not None
                    and 0 <= center < len(delta_e_matrix)
                    and 0 <= best_color < len(delta_e_matrix)
                    and float(delta_e_matrix[center, best_color]) >= protect_contrast_delta_e
                ):
                    continue
                cleaned[r, c] = best_color

    return cleaned


def quantize_to_palette(
    pixels: np.ndarray,
    palette: Sequence[PaletteColor] = PALETTE,
    denoise: bool = True,
    protect_contrast_delta_e: float = DEFAULT_CONTRAST_PROTECT_DELTA_E,
) -> np.ndarray:
    """Map each RGB pixel to the nearest palette color via perceptual CIEDE2000 distance.

    Converts both pixels and palette colors from sRGB to CIE L*a*b* (D65), computes
    vectorized CIEDE2000 color difference, and optionally removes isolated single-cell
    noise speckles via ``denoise_grid`` while protecting high-contrast details.

    Args:
        pixels: NumPy array of shape (grid, grid, 3) with RGB values in [0, 255].
        palette: Sequence of palette color dicts, each containing an 'rgb' 3-tuple.
        denoise: Whether to clean isolated single-cell color speckles (default True).
        protect_contrast_delta_e: CIEDE2000 contrast threshold to preserve 1-cell
            details like eye highlights (default 15.0; set <= 0 to disable protection).

    Returns:
        NumPy int32 array of shape (grid, grid) containing palette indices (0 to len(palette)-1).

    Raises:
        ValueError: If pixels does not have shape (H, W, 3) or palette is empty.
    """
    pixel_arr = np.asarray(pixels, dtype=np.float64)
    if pixel_arr.ndim != 3 or pixel_arr.shape[2] != 3:
        raise ValueError("pixels 必须是形状为 (H, W, 3) 的 RGB 数组")
    if len(palette) == 0:
        raise ValueError("palette 不能为空")

    palette_rgb = np.array([color["rgb"] for color in palette], dtype=np.float64)
    pixel_lab = _rgb_to_lab(pixel_arr)
    palette_lab = _rgb_to_lab(palette_rgb)

    distances = _ciede2000_distance(
        pixel_lab[:, :, np.newaxis, :],
        palette_lab[np.newaxis, np.newaxis, :, :],
    )
    index_grid = np.argmin(distances, axis=-1).astype(np.int32)
    if denoise:
        index_grid = denoise_grid(
            index_grid,
            palette=palette,
            protect_contrast_delta_e=protect_contrast_delta_e,
        )
    return index_grid


def mask_border_background_checked(
    index_grid: np.ndarray,
    target_index: int | None = None,
    max_empty_ratio: float | None = None,
    palette_size: int | None = len(PALETTE),
) -> tuple[np.ndarray, dict[str, int | float | bool]]:
    """Mask border-connected background cells and return diagnostic metadata.

    This is the single source of truth for border flood-fill masking and safety-ratio
    enforcement. Uses 4-neighbor flood fill starting from the four edges so that
    matching colors inside the pet are preserved.

    Args:
        index_grid: 2D NumPy integer array of palette indices.
        target_index: Palette index treated as background. If None, uses the most
            frequent palette index along the grid's outer border.
        max_empty_ratio: Optional safety ceiling in (0, 1]. When exceeded, masking
            is aborted and an unmodified copy of ``index_grid`` is returned.
        palette_size: Optional upper bound for validating ``target_index`` (defaults
            to ``len(PALETTE)``; pass None to skip upper-bound check).

    Returns:
        Tuple of ``(result_grid, info)`` where ``info`` contains:
            - ``candidate_empty_cells``: cells matched by border flood fill
            - ``candidate_empty_ratio``: fraction of grid matched
            - ``aborted_by_ratio``: True if aborted due to ``max_empty_ratio``
            - ``applied_empty_cells``: actual empty cells in ``result_grid``

    Raises:
        ValueError: If ``index_grid`` is invalid or ``target_index`` is out of range.
    """
    grid = np.asarray(index_grid, dtype=np.int32)
    if grid.ndim != 2 or grid.size == 0:
        raise ValueError("index_grid 必须是非空二维数组")

    rows, cols = grid.shape
    if target_index is None:
        border_vals = np.concatenate(
            [
                grid[0, :],
                grid[rows - 1, :],
                grid[1 : rows - 1, 0],
                grid[1 : rows - 1, cols - 1],
            ]
        )
        valid_border = border_vals[border_vals >= 0]
        if valid_border.size == 0:
            return grid.copy(), {
                "candidate_empty_cells": 0,
                "candidate_empty_ratio": 0.0,
                "aborted_by_ratio": False,
                "applied_empty_cells": 0,
            }
        vals, counts = np.unique(valid_border, return_counts=True)
        bg_index = int(vals[int(np.argmax(counts))])
    else:
        if (
            isinstance(target_index, (bool, np.bool_))
            or not isinstance(target_index, (int, np.integer))
        ):
            raise ValueError(f"target_index 越界或无效: {target_index}")
        bg_index = int(target_index)
        if bg_index < 0 or (palette_size is not None and bg_index >= palette_size):
            raise ValueError(f"target_index 越界或无效: {target_index}")

    masked = grid.copy()
    visited = np.zeros((rows, cols), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    def _enqueue(r: int, c: int) -> None:
        if not visited[r, c] and int(masked[r, c]) == bg_index:
            visited[r, c] = True
            queue.append((r, c))

    for c in range(cols):
        _enqueue(0, c)
        _enqueue(rows - 1, c)
    for r in range(rows):
        _enqueue(r, 0)
        _enqueue(r, cols - 1)

    while queue:
        r, c = queue.popleft()
        masked[r, c] = EMPTY_CELL_INDEX
        if r > 0:
            _enqueue(r - 1, c)
        if r + 1 < rows:
            _enqueue(r + 1, c)
        if c > 0:
            _enqueue(r, c - 1)
        if c + 1 < cols:
            _enqueue(r, c + 1)

    candidate_empty_cells = int(np.sum(masked == EMPTY_CELL_INDEX))
    candidate_empty_ratio = float(candidate_empty_cells) / float(grid.size)
    aborted = max_empty_ratio is not None and candidate_empty_ratio > max_empty_ratio
    if aborted:
        return grid.copy(), {
            "candidate_empty_cells": candidate_empty_cells,
            "candidate_empty_ratio": candidate_empty_ratio,
            "aborted_by_ratio": True,
            "applied_empty_cells": 0,
        }

    return masked, {
        "candidate_empty_cells": candidate_empty_cells,
        "candidate_empty_ratio": candidate_empty_ratio,
        "aborted_by_ratio": False,
        "applied_empty_cells": candidate_empty_cells,
    }


def mask_border_background(
    index_grid: np.ndarray,
    target_index: int | None = None,
    max_empty_ratio: float | None = None,
) -> np.ndarray:
    """Mask out border-connected background cells as EMPTY_CELL_INDEX (-1)."""
    masked, _ = mask_border_background_checked(
        index_grid,
        target_index=target_index,
        max_empty_ratio=max_empty_ratio,
    )
    return masked


def count_colors(
    index_grid: np.ndarray,
    palette: Sequence[PaletteColor] = PALETTE,
    allow_empty: bool = True,
) -> list[dict[str, str | int]]:
    """Count beads required per palette color, sorted descending by count.

    Args:
        index_grid: 2D NumPy integer array of palette indices. Cells with value
            EMPTY_CELL_INDEX (-1) are ignored when ``allow_empty`` is True.
        palette: Sequence of palette color dicts containing code, name, hex, rgb.
        allow_empty: Whether EMPTY_CELL_INDEX (-1) is permitted and excluded from counts.

    Returns:
        List of dicts with keys {'code', 'name', 'hex', 'count'}, sorted by count
        descending (and code ascending for ties). Only used colors are included.

    Raises:
        ValueError: If index_grid is invalid, palette is empty, or any index is out of range.
    """
    grid_arr = np.asarray(index_grid)
    if grid_arr.ndim != 2:
        raise ValueError("index_grid 必须是二维数组")
    if not np.issubdtype(grid_arr.dtype, np.integer):
        raise ValueError("index_grid 必须是整数数组")
    if len(palette) == 0:
        raise ValueError("palette 不能为空")

    indices, counts = np.unique(grid_arr, return_counts=True)
    stats: list[dict[str, str | int]] = []
    for raw_idx, cnt in zip(indices.tolist(), counts.tolist()):
        idx = int(raw_idx)
        if idx == EMPTY_CELL_INDEX and allow_empty:
            continue
        if idx < 0 or idx >= len(palette):
            raise ValueError(f"index_grid 包含越界的色卡索引: {idx}")
        color = palette[idx]
        stats.append(
            {
                "code": color["code"],
                "name": color["name"],
                "hex": color["hex"],
                "count": int(cnt),
            }
        )

    stats.sort(key=lambda item: (-int(item["count"]), str(item["code"])))
    return stats


def _cjk_font_candidates(bold: bool = False) -> list[Path]:
    """Return ordered candidate paths for CJK-capable fonts (bundled first, then OS fonts)."""
    candidates: list[Path] = []

    bundled_dir = Path(__file__).resolve().parent / "fonts"
    if bundled_dir.is_dir():
        for ext in ("*.ttc", "*.ttf", "*.otf"):
            candidates.extend(sorted(bundled_dir.glob(ext)))

    windir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    if bold:
        candidates.extend(
            [
                windir / "msyhbd.ttc",
                windir / "Dengb.ttf",
                windir / "msyh.ttc",
                windir / "simhei.ttf",
                Path("/System/Library/Fonts/STHeiti Medium.ttc"),
                Path("/System/Library/Fonts/PingFang.ttc"),
                Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
                Path("/System/Library/Fonts/Supplemental/Songti.ttc"),
                Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
                Path("/Library/Fonts/Arial Unicode.ttf"),
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
                Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"),
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
                Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
                Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
            ]
        )
    else:
        candidates.extend(
            [
                windir / "msyh.ttc",
                windir / "Deng.ttf",
                windir / "simhei.ttf",
                windir / "simsun.ttc",
                Path("/System/Library/Fonts/PingFang.ttc"),
                Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
                Path("/System/Library/Fonts/STHeiti Light.ttc"),
                Path("/System/Library/Fonts/STHeiti Medium.ttc"),
                Path("/System/Library/Fonts/Supplemental/Songti.ttc"),
                Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
                Path("/Library/Fonts/Arial Unicode.ttf"),
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
                Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
                Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
            ]
        )
    return candidates


def _font_supports_cjk(font: ImageFont.FreeTypeFont) -> bool:
    """Verify that a loaded FreeType font actually contains distinct CJK glyphs."""
    try:
        mask_se = bytes(font.getmask("色"))
        mask_ke = bytes(font.getmask("颗"))
        mask_missing = bytes(font.getmask("\U000e0001"))
    except Exception:
        return False
    if not mask_se or not mask_ke:
        return False
    return mask_se != mask_ke and mask_se != mask_missing and mask_ke != mask_missing


@lru_cache(maxsize=8)
def _resolve_first_cjk_font(candidates: tuple[Path, ...]) -> Path | None:
    """Cached probe for the first loadable font with real CJK glyphs."""
    for font_path in candidates:
        if font_path.is_file():
            try:
                font = ImageFont.truetype(str(font_path), size=16)
                if _font_supports_cjk(font):
                    return font_path
            except Exception:
                continue
    return None


def find_cjk_font_path(bold: bool = False) -> Path | None:
    """Return the first loadable font path that actually renders CJK glyphs, or None."""
    return _resolve_first_cjk_font(tuple(_cjk_font_candidates(bold=bold)))


def has_cjk_font() -> bool:
    """Return True if at least one CJK-capable font is available on this system."""
    return find_cjk_font_path(bold=False) is not None


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a cross-platform sans-serif font, preferring CJK-capable fonts."""
    cjk_path = find_cjk_font_path(bold=bold)
    if cjk_path is not None:
        try:
            return ImageFont.truetype(str(cjk_path), size=size)
        except OSError:
            pass

    fallback = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if fallback.is_file():
        try:
            return ImageFont.truetype(str(fallback), size=size)
        except OSError:
            pass

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_grid(
    index_grid: np.ndarray,
    palette: Sequence[PaletteColor] = PALETTE,
    cell_px: int = DEFAULT_CELL_PX,
) -> Image.Image:
    """Render the quantized bead pattern with grid lines, coordinates, and color legend.

    Args:
        index_grid: 2D NumPy integer array of palette indices with shape (rows, cols).
        palette: Sequence of palette color dicts.
        cell_px: Side length in pixels for each bead cell (default 20).

    Returns:
        RGB PIL.Image.Image containing the grid pattern on top and the color legend
        below on a white background, tagged with 300 DPI metadata.

    Raises:
        ValueError: If index_grid is not 2D or cell_px is not positive.
    """
    grid_arr = np.asarray(index_grid, dtype=np.int32)
    if grid_arr.ndim != 2:
        raise ValueError("index_grid 必须是二维数组")
    if grid_arr.size == 0:
        raise ValueError("index_grid 不能为空")
    if len(palette) == 0:
        raise ValueError("palette 不能为空")
    if int(grid_arr.min()) < EMPTY_CELL_INDEX or int(grid_arr.max()) >= len(palette):
        raise ValueError("index_grid 包含越界的色卡索引")
    if isinstance(cell_px, bool) or not isinstance(cell_px, int) or cell_px <= 0:
        raise ValueError("cell_px 必须为正整数")

    rows, cols = grid_arr.shape
    grid_w = cols * cell_px
    grid_h = rows * cell_px

    coord_font_size = max(16, int(cell_px * 0.85))
    coord_font = _load_font(coord_font_size, bold=False)

    margin_right = max(24, cell_px)
    margin_bottom = max(24, cell_px)
    coord_top = max(48, coord_font_size + 26)
    coord_left = max(54, coord_font_size * 2 + 24)

    stats = count_colors(grid_arr, palette)
    total_beads = sum(int(item["count"]) for item in stats)
    empty_cells = int(np.sum(grid_arr == EMPTY_CELL_INDEX))

    legend_font_size = max(16, min(22, grid_w // 42))
    legend_title_size = legend_font_size + 2
    legend_font = _load_font(legend_font_size, bold=False)
    legend_title_font = _load_font(legend_title_size, bold=True)

    legend_gap_top = 24
    legend_header_h = legend_title_size + 20
    legend_row_h = legend_font_size + 14
    legend_height = legend_gap_top + legend_header_h + len(stats) * legend_row_h + 12

    if empty_cells > 0:
        title_text = f"颜色图例（共 {len(stats)} 种颜色，合计 {total_beads} 颗，背景留空 {empty_cells} 格）"
    else:
        title_text = f"颜色图例（共 {len(stats)} 种颜色，合计 {total_beads} 颗）"

    # Measure legend width so small grids (e.g. 14x14) never clip the legend text
    probe_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    title_bbox = probe_draw.textbbox((0, 0), title_text, font=legend_title_font)
    title_w = title_bbox[2] - title_bbox[0]
    min_legend_w = max(grid_w, title_w + 16, 360)

    canvas_w = coord_left + min_legend_w + margin_right
    canvas_h = coord_top + grid_h + legend_height + margin_bottom

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    # Fast vectorized rendering of cell fill colors (empty background cells rendered light neutral)
    palette_rgb = np.array([color["rgb"] for color in palette], dtype=np.uint8)
    safe_indices = np.where(grid_arr == EMPTY_CELL_INDEX, 0, grid_arr)
    rgb_grid = palette_rgb[safe_indices]
    if empty_cells > 0:
        rgb_grid[grid_arr == EMPTY_CELL_INDEX] = (248, 248, 248)
    cells_rgb = np.repeat(np.repeat(rgb_grid, cell_px, axis=0), cell_px, axis=1)
    cells_img = Image.fromarray(cells_rgb, mode="RGB")
    canvas.paste(cells_img, (coord_left, coord_top))

    draw = ImageDraw.Draw(canvas)

    # Mark empty (unbeaded) background cells with a subtle diagonal hatch so they are distinct from C01 white
    if empty_cells > 0:
        empty_rows, empty_cols = np.where(grid_arr == EMPTY_CELL_INDEX)
        inset = max(2, cell_px // 5)
        for r_idx, c_idx in zip(empty_rows.tolist(), empty_cols.tolist()):
            cx0 = coord_left + c_idx * cell_px + inset
            cy0 = coord_top + r_idx * cell_px + inset
            cx1 = coord_left + (c_idx + 1) * cell_px - inset
            cy1 = coord_top + (r_idx + 1) * cell_px - inset
            draw.line([(cx0, cy1), (cx1, cy0)], fill="#E0E0E0", width=1)

    # Minor grid lines (1px, #CCCCCC)
    x_start, y_start = coord_left, coord_top
    x_end, y_end = coord_left + grid_w, coord_top + grid_h

    for c in range(cols + 1):
        if c % MAJOR_GRID_STEP == 0:
            continue
        x = x_start + c * cell_px
        draw.line([(x, y_start), (x, y_end)], fill=MINOR_GRID_COLOR, width=1)

    for r in range(rows + 1):
        if r % MAJOR_GRID_STEP == 0:
            continue
        y = y_start + r * cell_px
        draw.line([(x_start, y), (x_end, y)], fill=MINOR_GRID_COLOR, width=1)

    # Major grid lines every 5 cells (2px, #999999) + outer border
    for c in range(0, cols + 1, MAJOR_GRID_STEP):
        x = x_start + c * cell_px
        draw.line([(x, y_start), (x, y_end)], fill=MAJOR_GRID_COLOR, width=2)
    if cols % MAJOR_GRID_STEP != 0:
        draw.line([(x_end, y_start), (x_end, y_end)], fill=MAJOR_GRID_COLOR, width=2)

    for r in range(0, rows + 1, MAJOR_GRID_STEP):
        y = y_start + r * cell_px
        draw.line([(x_start, y), (x_end, y)], fill=MAJOR_GRID_COLOR, width=2)
    if rows % MAJOR_GRID_STEP != 0:
        draw.line([(x_start, y_end), (x_end, y_end)], fill=MAJOR_GRID_COLOR, width=2)

    # Coordinate labels every 5 cells along top and left bands
    for c in range(MAJOR_GRID_STEP, cols + 1, MAJOR_GRID_STEP):
        label_x = x_start + (c - 0.5) * cell_px
        draw.text(
            (label_x, y_start - 10),
            str(c),
            fill=COORD_TEXT_COLOR,
            font=coord_font,
            anchor="mb",
        )

    for r in range(MAJOR_GRID_STEP, rows + 1, MAJOR_GRID_STEP):
        label_y = y_start + (r - 0.5) * cell_px
        draw.text(
            (x_start - 10, label_y),
            str(r),
            fill=COORD_TEXT_COLOR,
            font=coord_font,
            anchor="rm",
        )

    # Color legend area below the grid (one row per used color, descending by count)
    legend_y = y_end + legend_gap_top
    legend_left = x_start
    legend_right = coord_left + min_legend_w

    draw.text(
        (legend_left, legend_y),
        title_text,
        fill="#222222",
        font=legend_title_font,
        anchor="lt",
    )
    sep_y = legend_y + legend_title_size + 10
    draw.line([(legend_left, sep_y), (legend_right, sep_y)], fill="#DDDDDD", width=1)

    swatch_size = legend_font_size
    code_x = legend_left + swatch_size + 16
    name_x = code_x + int(legend_font_size * 3.5)
    count_x = legend_right

    row_y = legend_y + legend_header_h
    for item in stats:
        mid_y = row_y + legend_row_h // 2
        swatch_top = mid_y - swatch_size // 2
        draw.rectangle(
            [legend_left, swatch_top, legend_left + swatch_size, swatch_top + swatch_size],
            fill=str(item["hex"]),
            outline="#888888",
            width=1,
        )
        draw.text(
            (code_x, mid_y),
            str(item["code"]),
            fill="#222222",
            font=legend_font,
            anchor="lm",
        )
        draw.text(
            (name_x, mid_y),
            str(item["name"]),
            fill="#333333",
            font=legend_font,
            anchor="lm",
        )
        draw.text(
            (count_x, mid_y),
            f"{item['count']} 颗",
            fill="#222222",
            font=legend_font,
            anchor="rm",
        )
        row_y += legend_row_h

    canvas.info["dpi"] = (PRINT_DPI, PRINT_DPI)
    return canvas


def _build_pdf_pattern_page(grid_img: Image.Image) -> Image.Image:
    """Create A4 Page 1 containing the full pattern image centered within margins."""
    page = Image.new("RGB", (A4_WIDTH_PX, A4_HEIGHT_PX), (255, 255, 255))
    margin_x = 120
    margin_y = 120
    max_w = A4_WIDTH_PX - 2 * margin_x
    max_h = A4_HEIGHT_PX - 2 * margin_y

    src = grid_img if grid_img.mode == "RGB" else grid_img.convert("RGB")
    scale = min(max_w / src.width, max_h / src.height)
    new_w = max(1, int(round(src.width * scale)))
    new_h = max(1, int(round(src.height * scale)))

    resample = Image.Resampling.NEAREST if scale > 1.0 else Image.Resampling.LANCZOS
    fitted = src.resize((new_w, new_h), resample)
    paste_x = (A4_WIDTH_PX - new_w) // 2
    paste_y = (A4_HEIGHT_PX - new_h) // 2
    page.paste(fitted, (paste_x, paste_y))
    return page


def _build_pdf_stats_page(stats: Sequence[dict[str, str | int]]) -> Image.Image:
    """Create A4 Page 2 containing a printable color statistics checklist table."""
    page = Image.new("RGB", (A4_WIDTH_PX, A4_HEIGHT_PX), (255, 255, 255))
    draw = ImageDraw.Draw(page)

    title_font = _load_font(76, bold=True)
    subtitle_font = _load_font(46, bold=False)
    header_font = _load_font(52, bold=True)
    body_font = _load_font(52, bold=False)
    total_font = _load_font(54, bold=True)
    footer_font = _load_font(38, bold=False)

    total_beads = sum(int(item["count"]) for item in stats)

    table_left = 160
    table_right = A4_WIDTH_PX - 160
    table_width = table_right - table_left

    draw.text(
        (A4_WIDTH_PX // 2, 160),
        "拼豆颜色统计清单",
        fill="#1A1A1A",
        font=title_font,
        anchor="mt",
    )
    draw.text(
        (A4_WIDTH_PX // 2, 265),
        f"共 {len(stats)} 种颜色    |    总计 {total_beads} 颗豆子",
        fill="#555555",
        font=subtitle_font,
        anchor="mt",
    )

    # Column boundaries: 色块 | 色号 | 名称 | 颗数
    col_x = [
        table_left,
        table_left + int(table_width * 0.20),
        table_left + int(table_width * 0.44),
        table_left + int(table_width * 0.74),
        table_right,
    ]

    table_top = 370
    available_h = A4_HEIGHT_PX - 220 - table_top
    total_rows = len(stats) + 2  # header + data rows + total row
    row_h = min(106, max(36, available_h // max(total_rows, 1)))

    if row_h < 76:
        scaled_body = max(24, int(row_h * 0.58))
        header_font = _load_font(scaled_body, bold=True)
        body_font = _load_font(scaled_body, bold=False)
        total_font = _load_font(scaled_body + 2, bold=True)

    # Header row
    draw.rectangle(
        [table_left, table_top, table_right, table_top + row_h],
        fill="#F0F0F0",
        outline="#BBBBBB",
        width=2,
    )
    headers = ["色块", "色号", "名称", "颗数"]
    header_mid_y = table_top + row_h // 2
    for idx, text in enumerate(headers):
        col_center_x = (col_x[idx] + col_x[idx + 1]) // 2
        draw.text(
            (col_center_x, header_mid_y),
            text,
            fill="#1A1A1A",
            font=header_font,
            anchor="mm",
        )

    # Data rows
    y = table_top + row_h
    swatch_w = 120
    swatch_h = max(16, min(58, row_h - 18 if row_h < 76 else row_h - 32))
    for row_idx, item in enumerate(stats):
        row_bg = "#FFFFFF" if row_idx % 2 == 0 else "#FAFAFA"
        draw.rectangle(
            [table_left, y, table_right, y + row_h],
            fill=row_bg,
            outline="#D8D8D8",
            width=2,
        )
        mid_y = y + row_h // 2

        # Swatch cell
        swatch_cx = (col_x[0] + col_x[1]) // 2
        draw.rectangle(
            [
                swatch_cx - swatch_w // 2,
                mid_y - swatch_h // 2,
                swatch_cx + swatch_w // 2,
                mid_y + swatch_h // 2,
            ],
            fill=str(item["hex"]),
            outline="#666666",
            width=2,
        )

        # Code, Name, Count
        draw.text(
            ((col_x[1] + col_x[2]) // 2, mid_y),
            str(item["code"]),
            fill="#222222",
            font=body_font,
            anchor="mm",
        )
        draw.text(
            ((col_x[2] + col_x[3]) // 2, mid_y),
            str(item["name"]),
            fill="#222222",
            font=body_font,
            anchor="mm",
        )
        draw.text(
            ((col_x[3] + col_x[4]) // 2, mid_y),
            f"{item['count']} 颗",
            fill="#222222",
            font=body_font,
            anchor="mm",
        )
        y += row_h

    # Total summary row
    draw.rectangle(
        [table_left, y, table_right, y + row_h],
        fill="#EFEFEF",
        outline="#999999",
        width=2,
    )
    total_mid_y = y + row_h // 2
    draw.text(
        ((col_x[0] + col_x[1]) // 2, total_mid_y),
        "合计",
        fill="#1A1A1A",
        font=total_font,
        anchor="mm",
    )
    draw.text(
        ((col_x[1] + col_x[3]) // 2, total_mid_y),
        f"共 {len(stats)} 种颜色",
        fill="#1A1A1A",
        font=total_font,
        anchor="mm",
    )
    draw.text(
        ((col_x[3] + col_x[4]) // 2, total_mid_y),
        f"{total_beads} 颗",
        fill="#1A1A1A",
        font=total_font,
        anchor="mm",
    )

    # Vertical column dividers
    table_bottom = y + row_h
    for x in col_x[1:-1]:
        draw.line([(x, table_top), (x, y)], fill="#D8D8D8", width=2)
    draw.line([(col_x[1], y), (col_x[1], table_bottom)], fill="#BBBBBB", width=2)
    draw.line([(col_x[3], y), (col_x[3], table_bottom)], fill="#BBBBBB", width=2)

    draw.text(
        (A4_WIDTH_PX // 2, A4_HEIGHT_PX - 120),
        "提示：请按本页 Mard 色号与颜色名称采购拼豆，建议每色多备 5%-10% 备用豆。",
        fill="#777777",
        font=footer_font,
        anchor="mb",
    )
    return page


def export_pdf(
    grid_img: Image.Image,
    stats: Sequence[dict[str, str | int]],
    out_path: str | Path | BinaryIO,
) -> None:
    """Export a 2-page A4 portrait PDF using Pillow only.

    Page 1 renders the complete grid pattern (with legend) centered to fill page width.
    Page 2 renders a clean, printable color statistics checklist table with a total row.

    Args:
        grid_img: Complete pattern image returned by draw_grid().
        stats: Color statistics list returned by count_colors().
        out_path: Destination file path (str/Path) or writable binary stream (e.g., BytesIO).
                  The caller supplies the full path; this function does not join paths.
    """
    page1 = _build_pdf_pattern_page(grid_img)
    page2 = _build_pdf_stats_page(stats)
    page1.save(
        out_path,
        format="PDF",
        resolution=float(PRINT_DPI),
        save_all=True,
        append_images=[page2],
    )


def _find_first_input_image(input_dir: Path) -> Path | None:
    """Return the first supported image file in input_dir, or None if empty."""
    if not input_dir.exists():
        return None
    for path in sorted(input_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return path
    return None


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    sample_path = _find_first_input_image(project_root / "input")
    if sample_path is None:
        print("请在 input/ 目录下放入至少一张 JPG / PNG / WEBP / MPO 测试图片后再运行演示。")
    else:
        output_dir = project_root / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        img = load_image(sample_path)
        cropped = center_crop_square(img)
        pixels = pixelate(cropped, DEFAULT_GRID_SIZE)
        index_grid = quantize_to_palette(pixels, PALETTE)
        stats = count_colors(index_grid, PALETTE)
        grid_img = draw_grid(index_grid, PALETTE, cell_px=DEFAULT_CELL_PX)

        png_out = output_dir / f"test_{DEFAULT_GRID_SIZE}x{DEFAULT_GRID_SIZE}.png"
        pdf_out = output_dir / f"test_{DEFAULT_GRID_SIZE}x{DEFAULT_GRID_SIZE}.pdf"
        grid_img.save(png_out, format="PNG", dpi=(PRINT_DPI, PRINT_DPI))
        export_pdf(grid_img, stats, pdf_out)

        total = sum(int(item["count"]) for item in stats)
        print(f"输入图片: {sample_path.name} ({DEFAULT_GRID_SIZE}x{DEFAULT_GRID_SIZE})")
        print(f"{'色号':<6}{'名称':<8}{'Hex':<10}{'颗数':>6}")
        print("-" * 34)
        for item in stats:
            print(f"{item['code']:<6}{item['name']:<8}{item['hex']:<10}{item['count']:>6}")
        print("-" * 34)
        print(f"用色数: {len(stats)} 种，总颗数: {total}")
        print(f"已导出 PNG: {png_out}")
        print(f"已导出 PDF: {pdf_out}")
