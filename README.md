# 宠物照片转拼豆图纸工具（V1.0 MVP）

将一张宠物正面照片在本地快速转换为带网格、带坐标、带 24 色图例与豆子颗数统计的可打印拼豆图纸（支持 PNG 与 A4 两页 PDF 导出）。

> **隐私声明**：所有图片仅在本地内存处理，不调用任何云端 API，不上传、不外发。

## 核心功能（V1 已实现）

1. **图片导入与预处理**：支持 `JPG / PNG / WEBP / MPO`（单张上限 `15 MB`，已在 `.streamlit/config.toml` 上传层限制）；自动按 EXIF 方向校正；透明通道自动合成白底转 RGB；长边超过 `2000px` 自动等比缩小；原图宽或高任一小于 `100px` 时在页面给出低分辨率提示。
2. **正方形裁剪与偏移微调**：默认以图片中心按短边裁成正方形，并支持水平/垂直偏移微调，避免宠物偏边时裁掉耳朵或下巴。
3. **五档网格像素化**：支持 `14 x 14`、`29 x 29`、`40 x 40`、`50 x 50`、`58 x 58`（默认 `29 x 29`），使用 `LANCZOS` 高质量重采样。底板方案（5mm 豆）：`14` 为 1 块小方板，`29` 为 1 块标准大方板，`40 / 50 / 58` 需 4 块 29 板 2×2 拼接（其中 `58` 严丝合缝）。
4. **Mard 24 色卡感知色差量化与去噪**：将像素与 Mard 标准对照 24 色卡（`H2`、`H7`、`G17`、`C15` 等）转换至 CIE Lab 空间，使用向量化 CIEDE2000 色差公式匹配最接近人眼感知的颜色，并自动清理孤立单格杂色点。
5. **背景留空与图纸渲染**：可选忽略与外框连通的边缘背景（留空画浅灰斜线、不计入豆子统计，避免白底消耗大量白豆）；单格 `20px`，普通网格线 `1px #CCCCCC`，每 5 格主线 `2px #999999`，顶部与左侧每 5 格标注坐标数字，底部自动拼接按颗数降序排列的白底颜色图例（300 DPI 元数据）；支持项目 `fonts/` 目录内置中文字体并在缺中文字体时自动提示。
6. **三栏效果对比与统计表**：Streamlit 页面并排预览「裁剪原图 / 像素化预览 / 最终图纸」，显示实际用色数与带色块、合计行的颜色统计清单。
7. **一键本地导出**：内存流直接下载 `perler_<清洗后文件名>_<网格尺寸>.png` 与 300 DPI 两页 A4 纵向 `perler_<清洗后文件名>_<网格尺寸>.pdf`（文件名中的空格与特殊符号自动替换为下划线，纯符号回退为 `pet`；PDF 第 1 页完整图纸，第 2 页颜色统计清单）。

## 项目结构

```text
pet-perler-tool/
├── app.py              # Streamlit 单页界面（时效链接验签、限速阀门、交互与导出）
├── core.py             # 核心算法与导出逻辑（不依赖 streamlit）
├── link_token.py       # 时效链接 HMAC-SHA256 签发、验签与滚动限速（只用标准库）
├── palette.py          # Mard 标准对照 24 色卡数据（一对一官方色号与 Hex/RGB）
├── scripts/
│   └── make_link.py    # 卖家本地生成 12 小时买家专属链接脚本
├── requirements.txt    # 锁定依赖：Pillow、numpy、streamlit
├── README.md           # 项目说明文档
├── USAGE.md            # Markdown 版使用说明与代生成交付 SOP
├── USAGE.pdf           # 3 页 A4 矢量 PDF 版完整功能使用说明（可搜索/复制）
├── LICENSE             # MIT 开源协议
├── .streamlit/
│   └── config.toml     # Streamlit 上传层 15 MB 上限配置
├── docs/
│   ├── generate_usage_pdf.py # USAGE.pdf 生成脚本（读取代码常量与色卡）
│   └── usage.html      # USAGE.pdf 的 HTML 排版源文件
├── .github/workflows/
│   └── ci.yml          # GitHub Actions 自动测试（Python 3.12 / 3.13）
├── fonts/
│   └── README.md       # 可选内置中文字体目录与 Linux 字体安装说明
├── input/              # 本地测试图片目录（交付后建议清理）
├── output/             # 命令行演示导出的 PNG / PDF 目录
└── tests/
    ├── test_core.py            # 核心算法单元测试
    ├── test_app_and_palette.py # 色卡一致性、界面逻辑与端到端测试
    └── test_token.py           # 时效链接验签、过期与限速单元测试
```

## 环境要求与安装

- **Python**：3.12 及以上（`requirements.txt` 锁定的 `numpy==2.5.5` 要求 Python ≥ 3.12；CI 覆盖 Python 3.12 / 3.13）
- **依赖**：仅 `Pillow`、`numpy`、`streamlit`
- **中文字体（仅极简 Linux / Docker 需要）**：Windows 与 macOS 开箱即用；无中文字体的 Linux 环境请执行 `sudo apt-get install -y fonts-noto-cjk`，或按 [fonts/README.md](fonts/README.md) 将开源中文字体放入 `fonts/` 目录。

```powershell
# 创建虚拟环境（如尚未创建）
python -m venv .venv

# 安装依赖
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## 买家使用流程（时效性专属链接）

1. **下单获取链接**：买家下单后，卖家通过本地脚本 `scripts/make_link.py` 生成 12 小时有效的专属链接。
2. **无限次生成下载**：买家打开链接后，在 12 小时有效期内可**无限次**上传宠物照片、切换尺寸并下载 PNG 与 A4 PDF 图纸（单链接每小时上限 60 次防刷；照片仅在服务端内存处理，不存盘）。
3. **过期失效**：超过 12 小时后，链接自动失效并展示过期提示页，需重新下单获取新链接。
4. **转发说明**：链接在 12 小时有效期内转发给他人也能打开使用，请妥善保管专属链接。

## 运行方式

### 1. 启动 Streamlit 本地界面（推荐）

先设置签名密钥（与部署端 `PERLER_LINK_SECRET` 保持一致），再生成测试链接：

```powershell
# 1) 设置签名密钥（64 位随机 hex）
$env:PERLER_LINK_SECRET = (python -c "import secrets; print(secrets.token_hex(32))")

# 2) 生成 12 小时有效测试链接
.\.venv\Scripts\python.exe scripts\make_link.py --hours 12 --label TEST-001 --base-url http://localhost:8501

# 3) 启动服务并打开上面输出的带 ?token=... 的链接
.\.venv\Scripts\streamlit.exe run app.py
```

启动后在浏览器中按顺序操作：上传照片 → 选择网格尺寸（默认 `29 x 29`）→ 点击「生成图纸」→ 检查三栏预览 → 下载 PNG / PDF。  
*注：切换网格尺寸后不会自动重算，需再次点击「生成图纸」刷新结果。*

### 2. 运行单元测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 3. 运行命令行演示

在 `input/` 目录放入至少一张 `JPG / PNG / WEBP` 测试图后执行：

```powershell
.\.venv\Scripts\python.exe core.py
```

脚本将按 `29 x 29` 处理 `input/` 中第一张图片，在终端打印颜色统计表，并导出 `output/test_29x29.png` 和 `output/test_29x29.pdf`。

## V1 范围边界

V1 专注本地快速出图与交付验证，明确**不包含**：用户账号/登录/支付系统、AI 自动抠图/去背景、手动涂改单个格子颜色（规划至 V2）、多品牌官方色卡切换。另注：当前导出的 PDF 为 300 DPI 图片型 PDF（文字不可选中复制），V2 规划改用 `reportlab` 生成矢量文字与矢量网格版本以减小文件体积。

详细操作步骤、选图受理标准与 24 色色卡采购参考请查阅 [USAGE.md](USAGE.md) 或 PDF 版说明书 [USAGE.pdf](USAGE.pdf)。
