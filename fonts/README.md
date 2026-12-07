# 中文字体目录（可选）

`core.py` 在渲染图纸图例与 PDF 统计页时，会按以下顺序自动加载中文字体：

1. **优先加载本目录（`fonts/`）** 中的任意 `.ttc` / `.ttf` / `.otf` 字体文件；
2. 其次加载系统自带中文字体（Windows 微软雅黑 / macOS 苹方、黑体 / Linux Noto CJK、文泉驿）。

## 无中文字体的 Linux / Docker 环境配置方式

方式 A（推荐）：直接安装开源 Noto CJK 字体包

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y fonts-noto-cjk

# Alpine Linux
apk add --no-cache font-noto-cjk
```

方式 B：将开源中文字体（如 `NotoSansCJKsc-Regular.otf` 或 `SourceHanSansSC-Regular.otf`）放入本目录，无需修改任何代码即可生效。
