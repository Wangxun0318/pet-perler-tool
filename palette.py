"""24-color Perler bead palette definition for V1.

Each entry contains:
    - code: Self-assigned bead code (C01-C24) for buyer reference.
    - name: Common Chinese color name searchable on e-commerce platforms.
    - hex: Hex color string (#RRGGBB).
    - rgb: 3-tuple of (R, G, B) integers in [0, 255].
"""

from typing import TypedDict


class PaletteColor(TypedDict):
    """Single color entry in the bead palette."""

    code: str
    name: str
    hex: str
    rgb: tuple[int, int, int]


PALETTE: list[PaletteColor] = [
    {"code": "C01", "name": "白色", "hex": "#FFFFFF", "rgb": (255, 255, 255)},
    {"code": "C02", "name": "黑色", "hex": "#1A1A1A", "rgb": (26, 26, 26)},
    {"code": "C03", "name": "灰色", "hex": "#9E9E9E", "rgb": (158, 158, 158)},
    {"code": "C04", "name": "浅灰色", "hex": "#E0E0E0", "rgb": (224, 224, 224)},
    {"code": "C05", "name": "红色", "hex": "#E53935", "rgb": (229, 57, 53)},
    {"code": "C06", "name": "粉色", "hex": "#F48FB1", "rgb": (244, 143, 177)},
    {"code": "C07", "name": "肤色", "hex": "#FBE3D3", "rgb": (251, 227, 211)},
    {"code": "C08", "name": "橙色", "hex": "#FB8C00", "rgb": (251, 140, 0)},
    {"code": "C09", "name": "黄色", "hex": "#FDD835", "rgb": (253, 216, 53)},
    {"code": "C10", "name": "奶黄色", "hex": "#FFF3C4", "rgb": (255, 243, 196)},
    {"code": "C11", "name": "深红色", "hex": "#C62828", "rgb": (198, 40, 40)},
    {"code": "C12", "name": "浅橙色", "hex": "#FFCCBC", "rgb": (255, 204, 188)},
    {"code": "C13", "name": "姜黄色", "hex": "#F2C14E", "rgb": (242, 193, 78)},
    {"code": "C14", "name": "浅绿色", "hex": "#7CB342", "rgb": (124, 179, 66)},
    {"code": "C15", "name": "深绿色", "hex": "#2E7D32", "rgb": (46, 125, 50)},
    {"code": "C16", "name": "浅蓝色", "hex": "#81D4FA", "rgb": (129, 212, 250)},
    {"code": "C17", "name": "深蓝色", "hex": "#1E5AA8", "rgb": (30, 90, 168)},
    {"code": "C18", "name": "紫色", "hex": "#8E24AA", "rgb": (142, 36, 170)},
    {"code": "C19", "name": "藕粉色", "hex": "#D7A1A1", "rgb": (215, 161, 161)},
    {"code": "C20", "name": "棕色", "hex": "#795548", "rgb": (121, 85, 72)},
    {"code": "C21", "name": "深棕色", "hex": "#4E342E", "rgb": (78, 52, 46)},
    {"code": "C22", "name": "浅棕色", "hex": "#D9B380", "rgb": (217, 179, 128)},
    {"code": "C23", "name": "灰棕色", "hex": "#A1887F", "rgb": (161, 136, 127)},
    {"code": "C24", "name": "天蓝色", "hex": "#90CAF9", "rgb": (144, 202, 249)},
]
