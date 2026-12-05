# 宠物照片转拼豆图纸工具（V1.0 MVP）

将一张宠物正面照片在本地快速转换为带网格、带坐标、带 24 色图例与豆子颗数统计的可打印拼豆图纸（支持 PNG 与 A4 两页 PDF 导出）。

> **隐私声明**：所有图片仅在本地内存处理，不调用任何云端 API，不上传、不外发。

## 核心功能（V1 已实现）

1. **图片导入与预处理**：支持 `JPG / PNG / WEBP`；自动按 EXIF 方向校正；透明通道自动合成白底转 RGB；长边超过 `2000px` 自动等比缩小；原图小于 `100 x 100` 时在页面给出低分辨率提示。
2. **居中正方形裁剪**：以图片中心为基准按短边裁成正方形。
3. **三档网格像素化**：支持 `30 x 30`、`40 x 40`、`50 x 50`（默认 `50 x 50`），使用 `LANCZOS` 高质量重采样。
4. **24 色卡向量化量化**：使用 NumPy 广播计算 RGB 欧氏距离，将每个格子映射到固定 24 色（`C01`–`C24`）中最近的颜色。
5. **网格图纸渲染**：单格 `20px`，普通网格线 `1px #CCCCCC`，每 5 格主线 `2px #999999`，顶部与左侧每 5 格标注坐标数字，底部自动拼接按颗数降序排列的白底颜色图例（300 DPI 元数据）。
6. **三栏效果对比与统计表**：Streamlit 页面并排预览「裁剪原图 / 像素化预览 / 最终图纸」，显示实际用色数与带色块、合计行的颜色统计清单。
7. **一键本地导出**：内存流直接下载 `perler_<原文件名>_<网格尺寸>.png` 与 300 DPI 两页 A4 纵向 `perler_<原文件名>_<网格尺寸>.pdf`（第 1 页完整图纸，第 2 页颜色统计清单）。

## 项目结构

```text
pet-perler-tool/
├── app.py              # Streamlit 单页界面（只做交互与调用，不写图像算法）
├── core.py             # 核心算法与导出逻辑（不依赖 streamlit）
├── palette.py          # 固定 24 色卡数据（C01–C24）
├── requirements.txt    # 锁定依赖：Pillow、numpy、streamlit
├── README.md           # 项目说明文档
├── USAGE.md            # 1 页使用说明与代生成交付 SOP
├── input/              # 本地测试图片目录（交付后建议清理）
├── output/             # 命令行演示导出的 PNG / PDF 目录
└── tests/
    └── test_core.py    # 核心函数单元测试
```

## 环境要求与安装

- **Python**：3.10 及以上（当前已验证环境：Python 3.14）
- **依赖**：仅 `Pillow`、`numpy`、`streamlit`

```powershell
# 创建虚拟环境（如尚未创建）
python -m venv .venv

# 安装依赖
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## 运行方式

### 1. 启动 Streamlit 本地界面（推荐）

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

启动后在浏览器中按顺序操作：上传照片 → 选择网格尺寸（默认 `50 x 50`）→ 点击「生成图纸」→ 检查三栏预览 → 下载 PNG / PDF。  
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

脚本将按 `50 x 50` 处理 `input/` 中第一张图片，在终端打印颜色统计表，并导出 `output/test_50x50.png` 和 `output/test_50x50.pdf`。

## V1 范围边界

V1 专注本地快速出图与交付验证，明确**不包含**：用户账号/登录/支付系统、AI 自动抠图/去背景、手动涂改单个格子颜色（规划至 V2）、多品牌官方色卡切换。

详细操作步骤、选图受理标准与 24 色色卡采购参考请查阅 [USAGE.md](USAGE.md)。
