"""Streamlit UI for the Pet Photo to Perler Bead Pattern Tool (V1 MVP).

This module handles UI layout and user interactions only; all image processing
and export logic lives in core.py.
"""

from __future__ import annotations

import html
import io
import os
from pathlib import Path
from typing import Any

from PIL import Image
import streamlit as st

from core import (
    DEFAULT_CELL_PX,
    DEFAULT_CONTRAST_PROTECT_DELTA_E,
    DEFAULT_GRID_SIZE,
    GRID_SIZES,
    MAX_SAFE_EMPTY_RATIO,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    MIN_RECOMMENDED_SIZE,
    PRINT_DPI,
    STRONG_CONTRAST_PROTECT_DELTA_E,
    center_crop_square,
    count_colors,
    draw_grid,
    export_pdf,
    has_cjk_font,
    load_image,
    mask_border_background_checked,
    pixelate,
    quantize_to_palette,
)
from link_token import check_rate_limit, format_beijing_time, verify_token
from palette import PALETTE

PIXEL_PREVIEW_SIZE = 500
GRID_SIZE_LABELS: dict[int, str] = {
    14: "14 x 14（小方板）",
    29: "29 x 29（大方板·1 块板）",
    40: "40 x 40（需 4 块板拼接）",
    50: "50 x 50（需 4 块板拼接）",
    58: "58 x 58（4 块板·严丝合缝）",
}
DENOISE_MODE_LABELS: dict[str, str] = {
    "gentle": "轻度去噪（推荐，保护中等及以上对比细节）",
    "strong": "强力去噪（仅保护极端高对比细节）",
    "off": "关闭去噪（保留全部原始单格细节）",
}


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
    """Render the fixed 24-color Mard palette as a read-only visual reference."""
    with st.expander(f"色卡：Mard 标准对照 {len(PALETTE)} 色（只读）", expanded=False):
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


def _run_pipeline(
    uploaded_file: Any,
    grid_size: int,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    ignore_bg: bool = False,
    bg_target_index: int | None = None,
    force_bg: bool = False,
    denoise_mode: str = "gentle",
) -> dict[str, Any]:
    """Execute the core pipeline and prepare in-memory preview/download payloads."""
    raw_bytes = uploaded_file.getvalue()
    loaded_img = load_image(io.BytesIO(raw_bytes))
    is_low_res = (
        loaded_img.width < MIN_RECOMMENDED_SIZE
        or loaded_img.height < MIN_RECOMMENDED_SIZE
    )

    cropped_img = center_crop_square(loaded_img, offset_x=offset_x, offset_y=offset_y)
    pixels = pixelate(cropped_img, grid_size)
    pixel_preview = Image.fromarray(pixels, mode="RGB").resize(
        (PIXEL_PREVIEW_SIZE, PIXEL_PREVIEW_SIZE),
        Image.Resampling.NEAREST,
    )

    if denoise_mode == "off":
        index_grid = quantize_to_palette(pixels, PALETTE, denoise=False)
    elif denoise_mode == "strong":
        index_grid = quantize_to_palette(
            pixels,
            PALETTE,
            denoise=True,
            protect_contrast_delta_e=STRONG_CONTRAST_PROTECT_DELTA_E,
        )
    else:
        index_grid = quantize_to_palette(
            pixels,
            PALETTE,
            denoise=True,
            protect_contrast_delta_e=DEFAULT_CONTRAST_PROTECT_DELTA_E,
        )

    bg_guard_ratio: float | None = None
    bg_not_found_on_border = False
    empty_cells = 0
    if ignore_bg:
        effective_max_ratio = None if force_bg else MAX_SAFE_EMPTY_RATIO
        index_grid, bg_info = mask_border_background_checked(
            index_grid,
            target_index=bg_target_index,
            max_empty_ratio=effective_max_ratio,
        )
        empty_cells = int(bg_info["applied_empty_cells"])
        if bool(bg_info["aborted_by_ratio"]):
            bg_guard_ratio = float(bg_info["candidate_empty_ratio"])
        elif bg_target_index is not None and int(bg_info["candidate_empty_cells"]) == 0:
            bg_not_found_on_border = True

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
        "offset_x": offset_x,
        "offset_y": offset_y,
        "ignore_bg": ignore_bg,
        "bg_target_index": bg_target_index,
        "force_bg": force_bg,
        "denoise_mode": denoise_mode,
        "bg_guard_ratio": bg_guard_ratio,
        "bg_not_found_on_border": bg_not_found_on_border,
        "empty_cells": empty_cells,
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
        page_title="宠物拼豆图纸定制",
        layout="wide",
    )

    # 0. 时效链接验签门禁
    raw_token_param = st.query_params.get("token")
    raw_token = raw_token_param[0] if isinstance(raw_token_param, list) and raw_token_param else raw_token_param
    secret = os.environ.get("PERLER_LINK_SECRET", "")
    is_valid, exp = verify_token(raw_token if isinstance(raw_token, str) else None, secret)
    if not is_valid or exp is None:
        st.title("宠物拼豆图纸定制")
        st.error("这个链接已过期，请联系卖家重新购买")
        st.caption("12 小时有效，过期后需重新下单")
        return

    # 1. 标题区与买家步骤条
    st.title("宠物拼豆图纸定制")
    st.caption("三步拿到图纸：上传照片 → 选尺寸 → 生成下载；照片只在内存里处理，不存盘")
    st.info(
        f"**① 上传照片　② 选尺寸　③ 生成下载**　｜　本链接有效至 **{format_beijing_time(exp)}**（12 小时内可无限次生成）"
    )
    if not has_cjk_font():
        st.warning(
            "未检测到可用的中文字体，导出的图纸图例与 PDF 中文可能显示为方框。"
            "请安装 Noto Sans CJK / 文泉驿字体，或将中文字体文件（.ttf/.ttc/.otf）放入项目 fonts/ 目录。"
        )

    # 2. 控件区
    uploaded_file = st.file_uploader(
        f"上传宠物照片（支持 JPG / PNG / WEBP / MPO，单张不超过 {MAX_UPLOAD_MB} MB）",
        type=["jpg", "jpeg", "png", "webp", "mpo"],
    )

    default_index = GRID_SIZES.index(DEFAULT_GRID_SIZE)
    grid_size = st.radio(
        "选择网格尺寸",
        options=list(GRID_SIZES),
        index=default_index,
        format_func=lambda size: GRID_SIZE_LABELS.get(size, f"{size} x {size}"),
        horizontal=True,
    )

    with st.expander("高级选项（一般不用动）", expanded=False):
        st.caption("裁剪位置微调（防止裁掉耳朵或下巴）")
        crop_col1, crop_col2 = st.columns(2)
        with crop_col1:
            offset_x = st.slider(
                "水平偏移（-1 靠左 / 0 居中 / +1 靠右）",
                min_value=-1.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
            )
        with crop_col2:
            offset_y = st.slider(
                "垂直偏移（-1 靠上保耳朵 / 0 居中 / +1 靠下保下巴）",
                min_value=-1.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
            )

        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            denoise_mode = st.selectbox(
                "孤立杂点清理模式",
                options=["gentle", "strong", "off"],
                index=0,
                format_func=lambda mode: DENOISE_MODE_LABELS[mode],
            )
        with opt_col2:
            ignore_bg = st.checkbox(
                "忽略边缘背景（背景留空，不计入豆子统计）",
                value=False,
            )

        bg_target_index: int | None = None
        force_bg = False
        if ignore_bg:
            bg_col1, bg_col2 = st.columns(2)
            with bg_col1:
                bg_options: list[int | None] = [None] + list(range(len(PALETTE)))
                bg_target_index = st.selectbox(
                    "选择要忽略的背景色（宠物贴边时建议手动指定）",
                    options=bg_options,
                    index=0,
                    format_func=lambda idx: (
                        "自动识别外框主色"
                        if idx is None
                        else f"{PALETTE[idx]['code']} {PALETTE[idx]['name']} ({PALETTE[idx]['hex']})"
                    ),
                )
            with bg_col2:
                force_label = (
                    f"强制执行背景留空（跳过 {MAX_SAFE_EMPTY_RATIO * 100:.0f}% 安全上限；手动选色默认开启）"
                    if bg_target_index is not None
                    else f"强制执行背景留空（跳过 {MAX_SAFE_EMPTY_RATIO * 100:.0f}% 安全上限；自动识别默认关闭）"
                )
                force_bg = st.checkbox(
                    force_label,
                    value=(bg_target_index is not None),
                    help="自动识别背景色时默认开启 75% 安全保护以防误删宠物；手动指定背景色时默认放行，可随时手动取消勾选。",
                )

    _render_palette_readonly()

    generate_clicked = st.button("生成我的拼豆图纸", type="primary")

    # 未上传图片时清理旧状态并显示引导文案
    if uploaded_file is None:
        st.session_state.pop("pattern_result", None)
        if generate_clicked:
            st.warning("请先上传一张宠物照片，再点击「生成我的拼豆图纸」。")
        else:
            st.info("请先上传一张宠物正面照片（JPG / PNG / WEBP / MPO），选择网格尺寸后点击「生成我的拼豆图纸」。")
        return

    # 文件大小上限校验（避免超大文件占满内存）
    file_size = getattr(uploaded_file, "size", 0) or 0
    if file_size > MAX_UPLOAD_BYTES:
        st.session_state.pop("pattern_result", None)
        size_mb = file_size / (1024 * 1024)
        st.error(f"图片文件过大（{size_mb:.1f} MB），请上传不超过 {MAX_UPLOAD_MB} MB 的图片。")
        return

    current_token = _file_token(uploaded_file)
    existing_result = st.session_state.get("pattern_result")
    if existing_result is not None and existing_result.get("file_token") != current_token:
        st.session_state.pop("pattern_result", None)
        existing_result = None

    # 仅在点击「生成我的拼豆图纸」时处理图片，改参数不自动重算
    if generate_clicked:
        if not check_rate_limit(str(raw_token)):
            st.warning("生成太频繁，请稍后再试")
            return
        try:
            with st.spinner("正在生成拼豆图纸，请稍候..."):
                result = _run_pipeline(
                    uploaded_file,
                    int(grid_size),
                    offset_x=float(offset_x),
                    offset_y=float(offset_y),
                    ignore_bg=bool(ignore_bg),
                    bg_target_index=bg_target_index,
                    force_bg=bool(force_bg),
                    denoise_mode=str(denoise_mode),
                )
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
        st.info("图片已选择，请点击「生成我的拼豆图纸」开始生成。")
        return

    if (
        existing_result["grid_size"] != int(grid_size)
        or existing_result.get("offset_x", 0.0) != float(offset_x)
        or existing_result.get("offset_y", 0.0) != float(offset_y)
        or existing_result.get("ignore_bg", False) != bool(ignore_bg)
        or existing_result.get("bg_target_index") != bg_target_index
        or existing_result.get("force_bg", False) != bool(force_bg)
        or existing_result.get("denoise_mode", "gentle") != str(denoise_mode)
    ):
        st.info(
            f"当前展示的是 {existing_result['grid_size']} x {existing_result['grid_size']} 结果；"
            "参数已调整，请重新点击「生成我的拼豆图纸」刷新。"
        )

    if existing_result["is_low_res"]:
        st.warning("原图分辨率低，图纸细节会少")

    if ignore_bg and existing_result.get("bg_guard_ratio") is not None:
        pct = existing_result["bg_guard_ratio"] * 100.0
        st.warning(
            f"检测到背景留空占比将达到 {pct:.0f}%（超过 {MAX_SAFE_EMPTY_RATIO * 100:.0f}% 安全上限），"
            "已暂时跳过背景留空以免误删宠物本体。如果确认背景占比本身较大，可点击下方按钮强制执行。"
        )
        if st.button("仍要强制留空背景", key="force_bg_apply"):
            if not check_rate_limit(str(raw_token)):
                st.warning("生成太频繁，请稍后再试")
                return
            with st.spinner("正在强制执行背景留空..."):
                forced = _run_pipeline(
                    uploaded_file,
                    int(grid_size),
                    offset_x=float(offset_x),
                    offset_y=float(offset_y),
                    ignore_bg=True,
                    bg_target_index=bg_target_index,
                    force_bg=True,
                    denoise_mode=str(denoise_mode),
                )
            st.session_state["pattern_result"] = forced
            st.rerun()

    if ignore_bg and existing_result.get("bg_not_found_on_border"):
        st.info("所选背景色未出现在图片外边缘，未清理任何格子；请换一个颜色或改回「自动识别外框主色」。")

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
    empty_cells = int(existing_result.get("empty_cells", 0))
    summary_text = f"**合计：共 {len(existing_result['stats'])} 种颜色，总计 {existing_result['total_beads']} 颗豆子**"
    if empty_cells > 0:
        summary_text += f"（背景留空 {empty_cells} 格，不计入豆数）"
    st.markdown(summary_text)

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
