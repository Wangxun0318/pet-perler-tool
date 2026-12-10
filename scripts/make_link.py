"""Local CLI script for generating timed buyer access links.

Usage:
    export PERLER_LINK_SECRET=<64-char-hex>
    python scripts/make_link.py --hours 12 --label XIANYU-20261210-001
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import urllib.parse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from link_token import DEFAULT_LINK_HOURS, create_token, format_beijing_time  # noqa: E402

BASE_URL = "https://wangxun0318-pet-perler-tool.ms.show/"


def main() -> int:
    parser = argparse.ArgumentParser(description="生成拼豆工具时效性买家链接")
    parser.add_argument(
        "--hours",
        type=float,
        default=DEFAULT_LINK_HOURS,
        help="链接有效时长（小时，默认 12；设为 0 可生成立即过期的测试链接）",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="",
        help="订单标签（仅用于台账备注，如 XIANYU-20261210-001）",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=BASE_URL,
        help=f"部署地址（默认 {BASE_URL}）",
    )
    args = parser.parse_args()

    secret = os.environ.get("PERLER_LINK_SECRET", "")
    if not secret:
        print("错误：请先设置环境变量 PERLER_LINK_SECRET（与魔搭 Secrets 保持一致）。", file=sys.stderr)
        return 1

    tok, exp = create_token(secret=secret, hours=args.hours, label=args.label)
    encoded_tok = urllib.parse.quote(tok, safe=".")
    link = f"{args.base_url.rstrip('/')}/?token={encoded_tok}"

    print(f"专属链接：{link}")
    print(f"有效至（北京时间）：{format_beijing_time(exp)}")
    if args.label:
        print(f"订单标签：{args.label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
