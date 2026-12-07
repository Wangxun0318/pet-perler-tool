"""Core image processing and Perler bead pattern generation algorithms.

This module is strictly UI-agnostic (must NOT import streamlit) so it can be
reused directly by CLI scripts, Streamlit UI, or future standalone executables.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from palette import PALETTE, PaletteColor

# Centralized configuration parameters (PRD Chapter 5 & Chapter 8)
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
SUPPORTED_IMAGE_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP", "MPO"})
GRID_SIZES: tuple[int, ...] = (30, 40, 50)
DEFAULT_GRID_SIZE: int = 50
MAX_IMAGE_SIDE: int = 2000
MIN_RECOMMENDED_SIZE: int = 100
DEFAULT_CELL_PX: int = 20

MINOR_GRID_COLOR: str = "#CCCCCC"
MAJOR_GRID_COLOR: str = "#999999"
MAJOR_GRID_STEP: int = 5
COORD_TEXT_COLOR: str = "#444444"
PRINT_DPI: int = 300
A4_WIDTH_PX: int = 2480
A4_HEIGHT_PX: int = 3508

INVALID_IMAGE_MESSAGE: str = "请上传 JPG / PNG / WEBP 图片"
OVERSIZED_IMAGE_MESSAGE: str = "图片分辨率过大，请缩小后重试"


def load_image(path_or_file: str | Path | BinaryIO) -> Image.Image:
    """Load an image, normalize orientation/color mode, and cap its max side length.

    Steps:
        1. Open the image from a filesystem path or binary file-like object.
        2. Validate image format (JPG / PNG / WEBP).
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


def center_crop_square(img: Image.Image) -> Image.Image:
    """Crop the image to a centered square using the shorter side as side length.

    Args:
        img: Source PIL.Image.Image.

    Returns:
        Square PIL.Image.Image of size (side, side) where side = min(width, height).
    """
    width, height = img.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return img.crop((left, top, left + side, top + side))


def pixelate(img: Image.Image, grid_size: int) -> np.ndarray:
    """Downsample an image to the target bead grid dimensions using LANCZOS resampling.

    Args:
        img: Source square (or arbitrary) RGB PIL.Image.Image.
        grid_size: Target width and height in bead cells (e.g., 30, 40, or 50).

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


def quantize_to_palette(
    pixels: np.ndarray,
    palette: Sequence[PaletteColor] = PALETTE,
) -> np.ndarray:
    """Map each RGB pixel to the nearest palette color via vectorized Euclidean distance.

    Uses NumPy broadcasting to compute:
        distance = sqrt((R1 - R2)^2 + (G1 - G2)^2 + (B1 - B2)^2)

    Args:
        pixels: NumPy array of shape (grid, grid, 3) with RGB values in [0, 255].
        palette: Sequence of palette color dicts, each containing an 'rgb' 3-tuple.

    Returns:
        NumPy int32 array of shape (grid, grid) containing palette indices (0 to len(palette)-1).

    Raises:
        ValueError: If pixels does not have shape (H, W, 3) or palette is empty.
    """
    pixel_arr = np.asarray(pixels, dtype=np.float32)
    if pixel_arr.ndim != 3 or pixel_arr.shape[2] != 3:
        raise ValueError("pixels 必须是形状为 (H, W, 3) 的 RGB 数组")
    if len(palette) == 0:
        raise ValueError("palette 不能为空")

    palette_rgb = np.array([color["rgb"] for color in palette], dtype=np.float32)
    diff = pixel_arr[:, :, np.newaxis, :] - palette_rgb[np.newaxis, np.newaxis, :, :]
    distances = np.sqrt(np.sum(diff * diff, axis=-1))
    return np.argmin(distances, axis=-1).astype(np.int32)


def count_colors(
    index_grid: np.ndarray,
    palette: Sequence[PaletteColor] = PALETTE,
) -> list[dict[str, str | int]]:
    """Count beads required per palette color, sorted descending by count.

    Args:
        index_grid: 2D NumPy integer array of palette indices.
        palette: Sequence of palette color dicts containing code, name, hex, rgb.

    Returns:
        List of dicts with keys {'code', 'name', 'hex', 'count'}, sorted by count
        descending (and code ascending for ties). Only used colors are included.
    """
    indices, counts = np.unique(index_grid, return_counts=True)
    stats: list[dict[str, str | int]] = []
    for idx, cnt in zip(indices.tolist(), counts.tolist()):
        color = palette[int(idx)]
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


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a cross-platform sans-serif font that supports Chinese characters."""
    windir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates: list[Path] = []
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

    candidates.append(Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))

    for font_path in candidates:
        if font_path.is_file():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue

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
    if int(grid_arr.min()) < 0 or int(grid_arr.max()) >= len(palette):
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

    legend_font_size = max(16, min(22, grid_w // 42))
    legend_title_size = legend_font_size + 2
    legend_font = _load_font(legend_font_size, bold=False)
    legend_title_font = _load_font(legend_title_size, bold=True)

    legend_gap_top = 24
    legend_header_h = legend_title_size + 20
    legend_row_h = legend_font_size + 14
    legend_height = legend_gap_top + legend_header_h + len(stats) * legend_row_h + 12

    canvas_w = coord_left + grid_w + margin_right
    canvas_h = coord_top + grid_h + legend_height + margin_bottom

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    # Fast vectorized rendering of cell fill colors
    palette_rgb = np.array([color["rgb"] for color in palette], dtype=np.uint8)
    rgb_grid = palette_rgb[grid_arr]
    cells_rgb = np.repeat(np.repeat(rgb_grid, cell_px, axis=0), cell_px, axis=1)
    cells_img = Image.fromarray(cells_rgb, mode="RGB")
    canvas.paste(cells_img, (coord_left, coord_top))

    draw = ImageDraw.Draw(canvas)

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
    legend_right = x_end

    title_text = f"颜色图例（共 {len(stats)} 种颜色，合计 {total_beads} 颗）"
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

    resample = Image.Resampling.BILINEAR if scale > 1.0 else Image.Resampling.LANCZOS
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
        "提示：请按本页色号与颜色名称采购拼豆，建议每色多备 5%-10% 备用豆。",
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
        print("请在 input/ 目录下放入至少一张 JPG / PNG / WEBP 测试图片后再运行演示。")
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
