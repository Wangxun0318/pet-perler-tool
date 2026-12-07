"""Streamlit UI for the Pet Photo to Perler Bead Pattern Tool (V1 MVP).

This module handles UI layout and user interactions only; all image processing
and export logic lives in core.py.
"""

from __future__ import annotations

import html
import io
from pathlib import Path
from typing import Any

from PIL import Image
import streamlit as st

from core import (
    DEFAULT_CELL_PX,
    DEFAULT_GRID_SIZE,
    GRID_SIZES,
    MIN_RECOMMENDED_SIZE,
    PRINT_DPI,
    center_crop_square,
    count_colors,
    draw_grid,
    export_pdf,
    load_image,
    pixelate,
    quantize_to_palette,
)
from palette import PALETTE

PIXEL_PREVIEW_SIZE = 500


def _swatch_data_uri(hex_color: str) -> str:
    """Build a small inline SVG data URI for rendering a color swatch in st.dataframe."""
    encoded_hex = hex_color.replace("#", "%23")
    return (
        "data:image/svg+xml;utf8,"
        "<svg xmlns='http://www.w3.org/2000/svg' width='44' height='22'>"
        f"<rect x='1' y='1' width='42' height='20' rx='3' fill='{encoded_hex}' "
        "stroke='%23888888' stroke-width='1'/></svg>"
    )


def _render_palette_readonly() -> None:
    """Render the fixed 24-color palette as a read-only visual reference."""
    with st.expander(f"色卡：固定 {len(PALETTE)} 色（C01–C24，只读）", expanded=False):
        chips = []
        for color in PALETTE:
            safe_hex = html.escape(str(color["hex"]), quote=True)
            safe_code = html.escape(str(color["code"]))
            safe_name = html.escape(str(color["name"]))
            chips.append(
                "<span style='display:inline-flex;align-items:center;gap:6px;"
                "padding:4px 8px;margin:3px;border:1px solid #E0E0E0;border-radius:6px;"
                "background:#FFFFFF;font-size:13px;'>"
                f"<span style='display:inline-block;width:14px;height:14px;border-radius:3px;"
                f"background:{safe_hex};border:1px solid #888888;'></span>"
                f"<span><b>{safe_code}</b> {safe_name}</span>"
                "</span>"
            )
        st.markdown("".join(chips), unsafe_allow_html=True)


def _build_export_stem(filename: str) -> str:
    """Derive a clean filename stem for exported PNG/PDF files."""
    stem = Path(filename).stem.strip()
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in stem)
    return cleaned.strip("_") or "pet"


def _file_token(uploaded_file: Any) -> Any:
    """Return a unique cache token for the uploaded file."""
    file_id = getattr(uploaded_file, "file_id", None)
    if file_id:
        return file_id
    return (uploaded_file.name, uploaded_file.size)


def _run_pipeline(uploaded_file: Any, grid_size: int) -> dict[str, Any]:
    """Execute the core pipeline and prepare in-memory preview/download payloads."""
    raw_bytes = uploaded_file.getvalue()
    loaded_img = load_image(io.BytesIO(raw_bytes))
    is_low_res = (
        loaded_img.width < MIN_RECOMMENDED_SIZE
        or loaded_img.height < MIN_RECOMMENDED_SIZE
    )

    cropped_img = center_crop_square(loaded_img)
    pixels = pixelate(cropped_img, grid_size)
    pixel_preview = Image.fromarray(pixels, mode="RGB").resize(
        (PIXEL_PREVIEW_SIZE, PIXEL_PREVIEW_SIZE),
        Image.Resampling.NEAREST,
    )

    index_grid = quantize_to_palette(pixels, PALETTE)
    stats = count_colors(index_grid, PALETTE)
    grid_img = draw_grid(index_grid, PALETTE, cell_px=DEFAULT_CELL_PX)

    png_buf = io.BytesIO()
    grid_img.save(png_buf, format="PNG", dpi=(PRINT_DPI, PRINT_DPI))

    pdf_buf = io.BytesIO()
    export_pdf(grid_img, stats, pdf_buf)

    stem = _build_export_stem(uploaded_file.name)
    size_tag = f"{grid_size}x{grid_size}"

    return {
        "file_token": _file_token(uploaded_file),
        "grid_size": grid_size,
        "is_low_res": is_low_res,
        "cropped_img": cropped_img,
        "pixel_preview": pixel_preview,
        "grid_img": grid_img,
        "stats": stats,
        "total_beads": sum(int(item["count"]) for item in stats),
        "png_bytes": png_buf.getvalue(),
        "pdf_bytes": pdf_buf.getvalue(),
        "png_filename": f"perler_{stem}_{size_tag}.png",
        "pdf_filename": f"perler_{stem}_{size_tag}.pdf",
    }


def main() -> None:
    """Render the single-page Streamlit application."""
    st.set_page_config(
        page_title="宠物照片转拼豆图纸工具",
        layout="wide",
    )

    # 1. 标题区
    st.title("宠物照片转拼豆图纸工具")
    st.caption("图片只在本地处理，不上传服务器")

    # 2. 控件区
    uploaded_file = st.file_uploader(
        "上传宠物照片（支持 JPG / PNG / WEBP）",
        type=["jpg", "jpeg", "png", "webp"],
    )

    default_index = GRID_SIZES.index(DEFAULT_GRID_SIZE)
    grid_size = st.radio(
        "选择网格尺寸",
        options=list(GRID_SIZES),
        index=default_index,
        format_func=lambda size: f"{size} x {size}",
        horizontal=True,
    )

    _render_palette_readonly()

    generate_clicked = st.button("生成图纸", type="primary")

    # 未上传图片时清理旧状态并显示引导文案
    if uploaded_file is None:
        st.session_state.pop("pattern_result", None)
        if generate_clicked:
            st.warning("请先上传一张宠物照片，再点击「生成图纸」。")
        else:
            st.info("请先上传一张宠物正面照片（JPG / PNG / WEBP），选择网格尺寸后点击「生成图纸」。")
        return

    current_token = _file_token(uploaded_file)
    existing_result = st.session_state.get("pattern_result")
    if existing_result is not None and existing_result.get("file_token") != current_token:
        st.session_state.pop("pattern_result", None)
        existing_result = None

    # 仅在点击「生成图纸」时处理图片，改尺寸不自动重算
    if generate_clicked:
        try:
            with st.spinner("正在生成拼豆图纸，请稍候..."):
                result = _run_pipeline(uploaded_file, int(grid_size))
            st.session_state["pattern_result"] = result
            existing_result = result
        except ValueError as exc:
            st.session_state.pop("pattern_result", None)
            st.error(str(exc))
            return
        except Exception as exc:
            st.session_state.pop("pattern_result", None)
            st.error(f"生成图纸失败：{exc}")
            return

    if existing_result is None:
        st.info("图片已选择，请点击「生成图纸」开始生成。")
        return

    if existing_result["grid_size"] != int(grid_size):
        st.info(
            f"当前展示的是 {existing_result['grid_size']} x {existing_result['grid_size']} 结果；"
            f"已选择新尺寸 {grid_size} x {grid_size}，请重新点击「生成图纸」刷新。"
        )

    if existing_result["is_low_res"]:
        st.warning("原图分辨率低，图纸细节会少")

    # 3. 预览区（三栏并排）
    st.subheader("效果对比预览")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(existing_result["cropped_img"], caption="原图（居中裁剪后）", width="stretch")
    with col2:
        st.image(
            existing_result["pixel_preview"],
            caption=f"像素化预览（{existing_result['grid_size']} x {existing_result['grid_size']}）",
            width="stretch",
        )
    with col3:
        st.image(existing_result["grid_img"], caption="最终拼豆图纸", width="stretch")
        st.caption(
            f"实际用色数：{len(existing_result['stats'])} 种 / {len(PALETTE)} 色"
            f"（共 {existing_result['total_beads']} 颗豆子）"
        )

    # 4. 统计区
    st.subheader("颜色统计清单")
    table_rows = [
        {
            "色块": _swatch_data_uri(str(item["hex"])),
            "色号": str(item["code"]),
            "名称": str(item["name"]),
            "颗数": int(item["count"]),
        }
        for item in existing_result["stats"]
    ]

    st.dataframe(
        table_rows,
        width="stretch",
        hide_index=True,
        column_config={
            "色块": st.column_config.ImageColumn("色块", width="small"),
            "色号": st.column_config.TextColumn("色号", width="small"),
            "名称": st.column_config.TextColumn("名称", width="medium"),
            "颗数": st.column_config.NumberColumn("颗数", format="%d 颗", width="small"),
        },
    )
    st.markdown(
        f"**合计：共 {len(existing_result['stats'])} 种颜色，总计 {existing_result['total_beads']} 颗豆子**"
    )

    # 5. 下载区
    st.subheader("导出图纸")
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="下载 PNG 图纸",
            data=existing_result["png_bytes"],
            file_name=existing_result["png_filename"],
            mime="image/png",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="下载 A4 PDF（图纸 + 统计清单）",
            data=existing_result["pdf_bytes"],
            file_name=existing_result["pdf_filename"],
            mime="application/pdf",
            width="stretch",
        )


if __name__ == "__main__":
    main()
