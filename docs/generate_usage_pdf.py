"""Generate a searchable, selectable-text A4 USAGE.pdf directly from code constants and PALETTE.

Usage:
    python docs/generate_usage_pdf.py

Outputs:
    - docs/usage.html  (editable/inspectable HTML source)
    - USAGE.pdf        (vector text A4 PDF rendered via headless Chrome/Edge/Chromium)
"""

from __future__ import annotations

import html
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import core
from palette import PALETTE


def _find_browser() -> str | None:
    """Locate a Chromium-based browser supporting --headless --print-to-pdf."""
    candidates = [
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("msedge"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return str(path)
    return None


def _render_palette_rows(items: list[dict]) -> str:
    rows: list[str] = []
    for item in items:
        hex_code = html.escape(str(item["hex"]))
        code = html.escape(str(item["code"]))
        name = html.escape(str(item["name"]))
        rows.append(
            f"<tr>"
            f"<td class='swatch-cell'><span class='swatch' style='background:{hex_code};'></span></td>"
            f"<td class='code-cell'>{code}</td>"
            f"<td>{name}</td>"
            f"<td class='hex-cell'>{hex_code}</td>"
            f"</tr>"
        )
    return "\n".join(rows)


def build_html() -> str:
    exts = " / ".join(e.lstrip(".").upper() for e in core.SUPPORTED_EXTENSIONS)
    sizes = "、".join(f"{s} × {s}" for s in core.GRID_SIZES)
    safe_pct = int(round(core.MAX_SAFE_EMPTY_RATIO * 100))

    left_palette = _render_palette_rows(PALETTE[:12])
    right_palette = _render_palette_rows(PALETTE[12:])

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>宠物照片转拼豆图纸工具 · 使用说明</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 11mm 13mm 12mm 13mm;
  }}
  * {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  body {{
    margin: 0;
    font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", sans-serif;
    color: #1F2933;
    font-size: 9pt;
    line-height: 1.44;
    background: #FFFFFF;
  }}
  .hero {{
    background: #1E3F5C;
    color: #FFFFFF;
    padding: 18px 22px 16px 22px;
    border-radius: 10px;
    border-bottom: 4px solid #4A90C2;
    margin-bottom: 14px;
  }}
  .hero h1 {{
    margin: 0 0 4px 0;
    font-size: 20pt;
    font-weight: 700;
    letter-spacing: 0.5px;
  }}
  .hero .subtitle {{
    margin: 0 0 10px 0;
    font-size: 10pt;
    color: #D9E6F2;
  }}
  .hero .badge {{
    display: inline-block;
    background: #2B5B84;
    color: #FFFFFF;
    font-size: 8.5pt;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 6px;
  }}
  h2 {{
    font-size: 12pt;
    font-weight: 700;
    color: #1E3F5C;
    margin: 10px 0 6px 0;
    padding: 0 0 3px 10px;
    border-left: 4px solid #2B5B84;
    border-bottom: 1px solid #D8E1E8;
  }}
  .cmd-box {{
    background: #F2F6FA;
    border: 1px solid #D8E1E8;
    border-radius: 8px;
    padding: 9px 13px;
    margin: 8px 0 10px 0;
    font-size: 8.6pt;
  }}
  .cmd-box .box-title {{
    font-weight: 700;
    color: #1E3F5C;
    margin-bottom: 4px;
  }}
  .cmd-box code {{
    font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    background: #E6EFF7;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.3pt;
  }}
  .card {{
    background: #FAFAFA;
    border: 1px solid #D8E1E8;
    border-radius: 8px;
    padding: 7px 12px;
    margin-bottom: 7px;
    break-inside: avoid;
  }}
  .card.good {{
    background: #F1F8F5;
    border-color: #B7DFCA;
  }}
  .card.good .card-title {{
    color: #1B5E3A;
  }}
  .card.warn {{
    background: #FFF8E6;
    border-color: #F0C36D;
  }}
  .card.warn .card-title {{
    color: #7A4F01;
  }}
  .card.accent {{
    background: #F2F6FA;
    border-color: #CBD9E6;
  }}
  .card-title {{
    font-size: 10pt;
    font-weight: 700;
    color: #1E3F5C;
    margin: 0 0 5px 0;
  }}
  ul {{
    margin: 0;
    padding-left: 16px;
  }}
  li {{
    margin: 2.5px 0;
  }}
  .lead {{
    font-weight: 600;
    color: #102A43;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  .page-break {{
    page-break-before: always;
    break-before: page;
  }}
  table.palette {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.8pt;
    margin-top: 4px;
  }}
  table.palette th, table.palette td {{
    border: 1px solid #D8E1E8;
    padding: 4px 6px;
    text-align: center;
  }}
  table.palette th {{
    background: #F2F6FA;
    color: #1E3F5C;
    font-weight: 700;
  }}
  table.palette tr:nth-child(even) td {{
    background: #FAFAFA;
  }}
  .swatch-cell {{
    width: 44px;
  }}
  .swatch {{
    display: inline-block;
    width: 24px;
    height: 13px;
    border: 1px solid #666666;
    border-radius: 2px;
    vertical-align: middle;
  }}
  .code-cell {{
    font-weight: 600;
    width: 46px;
  }}
  .hex-cell {{
    font-family: "SFMono-Regular", Consolas, monospace;
    color: #52606D;
    width: 76px;
  }}
  .note {{
    color: #52606D;
    font-size: 8.8pt;
    margin: 4px 0 8px 0;
  }}
  .footer-note {{
    margin-top: 10px;
    padding-top: 6px;
    border-top: 1px solid #D8E1E8;
    color: #7B8794;
    font-size: 8pt;
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>

<div class="hero">
  <h1>宠物照片转拼豆图纸工具</h1>
  <div class="subtitle">本地化拼豆图纸生成与 A4 打印导出 · 完整功能使用说明（可搜索 / 可复制矢量版）</div>
  <span class="badge">纯本地内存处理 · 不调用云端 API · 不上传任何图片</span>
</div>

<h2>一、项目简介与启动方式</h2>
<ul>
  <li><span class="lead">核心用途：</span>将一张宠物正面照片在本地转换为带网格、坐标、24 色图例与颗数统计的可打印拼豆图纸，支持一键导出高清 PNG 与 300 DPI 两页 A4 PDF。</li>
  <li><span class="lead">运行环境：</span>Python 3.12 及以上；仅依赖 <code>Pillow==13.0.0</code>、<code>numpy==2.5.5</code>、<code>streamlit==1.68.0</code>，无外部云端依赖。</li>
</ul>

<div class="cmd-box">
  <div class="box-title">常用启动与测试命令（在项目根目录执行）</div>
  <div>1. 启动网页界面（macOS / Linux）：<code>./.venv/bin/streamlit run app.py</code></div>
  <div>2. 启动网页界面（Windows PowerShell）：<code>.\\.venv\\Scripts\\streamlit.exe run app.py</code></div>
  <div>3. 命令行演示（读取 <code>input/</code> 首图）：<code>python core.py</code>（导出至 <code>output/test_29x29.png</code> 与 <code>.pdf</code>）</div>
  <div>4. 运行全量单元测试（35 项）：<code>python -m unittest discover -s tests -v</code></div>
</div>

<h2>二、界面功能与操作流程（第 1–3 步）</h2>

<div class="card">
  <div class="card-title">步骤 1：上传宠物照片与自动预处理</div>
  <ul>
    <li><span class="lead">支持格式与上传上限：</span>支持 {exts}（含 iPhone / 相机多图容器照片），单张上限 <strong>{core.MAX_UPLOAD_MB} MB</strong>。项目内置 <code>.streamlit/config.toml</code>（<code>maxUploadSize = {core.MAX_UPLOAD_MB}</code>）在上传层直接拦截超大文件，<code>app.py</code> 亦会二次校验。</li>
    <li><span class="lead">方向与透明底校正：</span>自动按 EXIF 信息旋转摆正（遇到损坏 EXIF 自动降级跳过）；带透明通道或 <code>tRNS</code> 透明色键的图片自动合成纯白底并转为 RGB。</li>
    <li><span class="lead">尺寸自适应与提醒：</span>长边超过 {core.MAX_IMAGE_SIDE}px 时自动按 <code>LANCZOS</code> 等比缩小；原图宽或高小于 {core.MIN_RECOMMENDED_SIZE}px 时给出低分辨率提醒（仍允许生成）。</li>
  </ul>
</div>

<div class="card">
  <div class="card-title">步骤 2：选择网格尺寸（含 5mm 底板对照）与裁剪位置微调</div>
  <ul>
    <li><span class="lead">五档网格尺寸：</span>提供 {sizes} 五档（默认 {core.DEFAULT_GRID_SIZE} × {core.DEFAULT_GRID_SIZE}），采用 <code>LANCZOS</code> 重采样。5mm 底板方案：14（1 块小方板，约 7cm / 196 颗）、29（1 块大方板，约 14.5cm / 841 颗）、40 / 50（需 4 块 29 板拼接，约 20cm / 25cm）、58（4 块 29 板严丝合缝，约 29cm / 3364 颗）；熨烫后成品会收缩 2–5%。</li>
    <li><span class="lead">正方形裁剪与偏移：</span>默认按短边以画面中心裁成正方形；若宠物偏边、耳朵或下巴被裁，可展开「裁剪位置微调」调整水平偏移（-1 靠左 ～ +1 靠右）与垂直偏移（-1 靠上保耳朵 ～ +1 靠下保下巴），步长 0.05。</li>
  </ul>
</div>

<div class="card">
  <div class="card-title">步骤 3：孤立杂点清理模式（CIEDE2000 感知色差量化）</div>
  <ul>
    <li><span class="lead">人眼感知量化：</span>将图像与 24 色卡统一转换至 CIE Lab（D65）空间，通过向量化 <strong>CIEDE2000</strong> 色差公式匹配最接近人眼视觉的豆子颜色。</li>
    <li><span class="lead">轻度去噪（默认推荐）：</span>清理 8 邻域全异色的孤立单格杂点，同时自动保护 ΔE ≥ {core.DEFAULT_CONTRAST_PROTECT_DELTA_E:.0f} 的中等及高对比细节（如黑眼 1 格白高光、粉色鼻尖）。</li>
    <li><span class="lead">强力去噪 / 关闭去噪：</span>强力去噪仅保护 ΔE ≥ {core.STRONG_CONTRAST_PROTECT_DELTA_E:.0f} 的极端高对比细节；关闭去噪则完整保留所有原始单格细节。</li>
  </ul>
</div>

<!-- PAGE 2 -->
<div class="page-break"></div>

<h2>二、界面功能与操作流程（第 4–6 步）</h2>

<div class="card">
  <div class="card-title">步骤 4：忽略边缘背景（背景留空，不计入豆数）</div>
  <ul>
    <li><span class="lead">边缘洪水填充算法：</span>勾选后从网格四条外边缘执行 4 邻域 Flood Fill，将与外框连通的背景格设为留空（图纸上以浅灰底加斜线标识，不计入豆子颗数），同时<strong>保留宠物内部的同色区域</strong>（如白眼高光、白胸毛）。</li>
    <li><span class="lead">背景色选择：</span>默认「自动识别外框主色」；若宠物贴边或毛色与外框主色一致，可在下拉框手动指定 24 色卡中的任意 Mard 色号。</li>
    <li><span class="lead">{safe_pct}% 安全保护与强制执行：</span>自动识别模式默认启用 {safe_pct}% 安全上限，超过上限时自动跳过留空并弹出警告，下方提供「仍要强制留空背景」按钮供手动确认；手动指定背景色时默认开启强制留空（可取消勾选）。</li>
    <li><span class="lead">未命中外框提示：</span>若手动选择的背景色未出现在图片外边缘导致留空为 0，页面会提示换色或切回自动识别。</li>
  </ul>
</div>

<div class="card">
  <div class="card-title">步骤 5：生成图纸、三栏对比预览与颜色统计</div>
  <ul>
    <li><span class="lead">防误触手动刷新：</span>仅在点击「生成图纸」按钮时执行计算；修改尺寸、裁剪偏移、去噪或背景参数不会自动重算，页面会提示重新点击刷新。</li>
    <li><span class="lead">三栏并排预览：</span>并排展示「原图（居中裁剪后）」、「像素化预览（最近邻放大至 500px）」与「最终拼豆图纸」，标注实际用色数与总颗数。</li>
    <li><span class="lead">可排序颜色清单：</span>表格展示色块、色号、名称与颗数（默认按颗数降序、同数按色号升序）；合计行独立显示于表格下方（含总色数、总颗数及背景留空格数），排序不会打乱合计。</li>
  </ul>
</div>

<div class="card">
  <div class="card-title">步骤 6：一键本地导出（内存流直下）</div>
  <ul>
    <li><span class="lead">高清 PNG 图纸：</span><code>perler_&lt;清洗后文件名&gt;_&lt;尺寸&gt;.png</code>（文件名中的空格、括号等特殊字符会自动替换为下划线，纯符号回退为 <code>pet</code>）。单格 {core.DEFAULT_CELL_PX}px，细网格线 1px（#CCCCCC），每 5 格加粗主线 2px（#999999），顶部与左侧每 5 格坐标，底部白底颜色图例，写入 {core.PRINT_DPI} DPI 元数据。</li>
    <li><span class="lead">A4 两页打印 PDF：</span><code>perler_&lt;清洗后文件名&gt;_&lt;尺寸&gt;.pdf</code>（{core.PRINT_DPI} DPI 纵向 A4）。第 1 页居中排版完整图纸（放大采用 <code>NEAREST</code> 保持网格线锐利）；第 2 页为拼豆颜色统计清单（含合计行及多备 5%–10% 备用豆采购提示）。</li>
  </ul>
</div>

<h2>三、选图标准、代生成交付 SOP 与版本边界</h2>

<div class="grid-2">
  <div class="card good">
    <div class="card-title">推荐照片（出图清晰）</div>
    <ul>
      <li><span class="lead">构图：</span>宠物正面或接近正面，头部居中且占画面一半以上。</li>
      <li><span class="lead">光线：</span>光线充足、五官与眼睛高光清晰、单只宠物。</li>
      <li><span class="lead">背景：</span>背景简洁，或与宠物毛色有明显明暗 / 色彩反差。</li>
    </ul>
  </div>
  <div class="card warn">
    <div class="card-title">不推荐照片（易糊或被裁）</div>
    <ul>
      <li><span class="lead">构图：</span>宠物偏在角落，或耳朵 / 下巴紧贴边缘（需用裁剪偏移微调）。</li>
      <li><span class="lead">光线：</span>严重逆光、模糊失焦、多只宠物挤在一起。</li>
      <li><span class="lead">背景：</span>低反差组合（如黑猫配黑背景、白狗配白墙）。</li>
    </ul>
  </div>
</div>

<div class="card accent">
  <div class="card-title">代生成交付 SOP（开发者自用参考）</div>
  <ul>
    <li><span class="lead">1. 收图初筛：</span>收到照片先对照上表检查，不符合标准先沟通换图，避免硬交付。</li>
    <li><span class="lead">2. 生成复检：</span>默认按 29 × 29 + 轻度去噪生成，检查眼睛高光、耳朵及深色毛发层次；背景大片纯白可勾选「忽略边缘背景」；细节过糊可换 40 × 40 或 50 × 50 重试。</li>
    <li><span class="lead">3. 打包交付：</span>发送 <strong>A4 PDF + 一张 PNG 预览图</strong>，提醒按 PDF 第 2 页清单买豆并每色多备 5%–10% 备用豆。</li>
    <li><span class="lead">4. 隐私清理：</span>交付完成后，及时删除 <code>input/</code> 与 <code>output/</code> 中留存的买家原图与导出图纸。</li>
  </ul>
</div>

<div class="card">
  <div class="card-title">V1 版本范围边界</div>
  <ul>
    <li><span class="lead">当前不含：</span>用户账号 / 登录 / 支付系统、AI 自动抠图去背景、手动涂改单个格子颜色（规划至 V2）、多品牌官方色卡切换。</li>
    <li><span class="lead">导出图纸 PDF 形态：</span>应用导出的拼豆图纸 PDF 当前为 300 DPI 图片型 PDF（确保打印排版一致）；V2 规划改用 <code>reportlab</code> 生成矢量文字与矢量网格版本。</li>
  </ul>
</div>

<!-- PAGE 3 -->
<div class="page-break"></div>

<h2>四、Mard 标准对照 24 色拼豆色卡参考</h2>
<div class="note">以下色卡直接读取自代码 <code>palette.py</code>，色号采用 Mard 编号，参考色值取自 <strong>Mard 拼豆色卡对照表（社区开源色卡数据）</strong>（旧版 C01–C24 对照见 <code>palette.py</code> 的 <code>LEGACY_TO_MARD</code>）。建议按导出 PDF 第 2 页统计清单采购，每种颜色多备 5%–10% 备用豆。</div>

<div class="grid-2">
  <table class="palette">
    <thead><tr><th>色块</th><th>Mard 色号</th><th>名称</th><th>Hex</th></tr></thead>
    <tbody>{left_palette}</tbody>
  </table>
  <table class="palette">
    <thead><tr><th>色块</th><th>Mard 色号</th><th>名称</th><th>Hex</th></tr></thead>
    <tbody>{right_palette}</tbody>
  </table>
</div>

<h2>五、常见提示排查与中文字体配置</h2>

<div class="card">
  <div class="card-title">常见页面提示与处理方式</div>
  <ul>
    <li><span class="lead">「请上传 JPG / PNG / WEBP / MPO 图片」：</span>所选文件已损坏或非支持格式，请更换有效照片重新上传。</li>
    <li><span class="lead">「图片文件过大，请上传不超过 {core.MAX_UPLOAD_MB} MB 的图片」：</span>请先压缩文件体积；若像素总数过大触发 Pillow 解压炸弹保护，也会提示「图片分辨率过大，请缩小后重试」。</li>
    <li><span class="lead">「原图分辨率低，图纸细节会少」：</span>图片宽或高小于 {core.MIN_RECOMMENDED_SIZE}px，工具仍会出图，建议换更高清的原图。</li>
    <li><span class="lead">「检测到背景留空占比将达到 X%（超过 {safe_pct}% 安全上限）」：</span>可能误删宠物本体；若确认背景占比本身较大，点击下方「仍要强制留空背景」按钮，或手动指定背景色。</li>
    <li><span class="lead">「所选背景色未出现在图片外边缘」：</span>手动指定的颜色在外框无连通区域，请改选外框实际颜色或切回「自动识别外框主色」。</li>
    <li><span class="lead">「未检测到可用的中文字体」：</span>见下方中文字体配置说明。</li>
  </ul>
</div>

<div class="card accent">
  <div class="card-title">中文字体检测与 Linux / Docker 字体配置</div>
  <ul>
    <li><span class="lead">自动字形校验：</span>启动时自动比对真实汉字位图（防止误认纯英文字体），优先加载项目 <code>fonts/</code> 目录中的 <code>.ttc / .ttf / .otf</code> 字体，其次加载系统自带中文字体。</li>
    <li><span class="lead">无中文字体环境：</span>Windows / macOS 开箱即用；极简 Linux / Docker 若弹出缺中文字体警告，请执行 <code>sudo apt-get install -y fonts-noto-cjk</code>，或将开源 Noto Sans CJK 字体放入项目 <code>fonts/</code> 目录即可生效。</li>
  </ul>
</div>

<div class="footer-note">
  <span>宠物照片转拼豆图纸工具（pet-perler-tool）· 使用说明</span>
  <span>源文件：docs/generate_usage_pdf.py → docs/usage.html → USAGE.pdf</span>
</div>

</body>
</html>
"""


def main() -> None:
    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    html_path = docs_dir / "usage.html"
    pdf_path = PROJECT_ROOT / "USAGE.pdf"

    html_content = build_html()
    if "--check-html" in sys.argv:
        existing = html_path.read_text(encoding="utf-8") if html_path.is_file() else ""
        if existing != html_content:
            raise SystemExit(
                "docs/usage.html 与当前代码常量/色卡不一致，请运行 python docs/generate_usage_pdf.py 重新生成。"
            )
        print("OK: docs/usage.html is up to date.")
        return

    html_path.write_text(html_content, encoding="utf-8")
    print(f"Wrote HTML source: {html_path}")

    browser = _find_browser()
    if browser is None:
        raise RuntimeError(
            "未找到可用的 Chrome / Chromium / Edge 浏览器，无法生成矢量 PDF。"
            "也可直接用浏览器打开 docs/usage.html 后打印另存为 PDF。"
        )

    with tempfile.TemporaryDirectory(prefix="chrome-pdf-") as profile_dir:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True)
    print(f"Generated vector PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
