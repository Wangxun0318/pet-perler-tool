"""24-color Mard Perler bead palette definition (1-to-1 mapped from V1 C01-C24).

Each entry uses official Mard bead codes and reference HEX/RGB values
(sourced from the community Mard 291-color reference chart):
    - code: Official Mard bead code (e.g., H2, H7, G17, C15) for direct purchase.
    - name: Common Chinese color name.
    - hex: Hex color string (#RRGGBB).
    - rgb: 3-tuple of (R, G, B) integers in [0, 255].
"""

from typing import TypedDict


class PaletteColor(TypedDict):
    """Single color entry in the Mard bead palette."""

    code: str
    name: str
    hex: str
    rgb: tuple[int, int, int]


PALETTE: list[PaletteColor] = [
    {"code": "H2", "name": "白色", "hex": "#FEFFFF", "rgb": (254, 255, 255)},
    {"code": "H7", "name": "黑色", "hex": "#000000", "rgb": (0, 0, 0)},
    {"code": "H20", "name": "灰色", "hex": "#949FA3", "rgb": (148, 159, 163)},
    {"code": "H14", "name": "浅灰色", "hex": "#CFD7D3", "rgb": (207, 215, 211)},
    {"code": "F4", "name": "红色", "hex": "#FC283C", "rgb": (252, 40, 60)},
    {"code": "E12", "name": "粉色", "hex": "#F78FC3", "rgb": (247, 143, 195)},
    {"code": "G1", "name": "肤色", "hex": "#FFE2CE", "rgb": (255, 226, 206)},
    {"code": "G10", "name": "橙色", "hex": "#D98C39", "rgb": (217, 140, 57)},
    {"code": "A8", "name": "黄色", "hex": "#FFDA45", "rgb": (255, 218, 69)},
    {"code": "A1", "name": "奶黄色", "hex": "#FAF4C8", "rgb": (250, 244, 200)},
    {"code": "F15", "name": "深红色", "hex": "#D30022", "rgb": (211, 0, 34)},
    {"code": "E14", "name": "浅橙色", "hex": "#FFD1BA", "rgb": (255, 209, 186)},
    {"code": "H5", "name": "深灰色", "hex": "#48464E", "rgb": (72, 70, 78)},
    {"code": "B17", "name": "浅绿色", "hex": "#9BB13A", "rgb": (155, 177, 58)},
    {"code": "B12", "name": "深绿色", "hex": "#166F41", "rgb": (22, 111, 65)},
    {"code": "C4", "name": "浅蓝色", "hex": "#41CCFF", "rgb": (65, 204, 255)},
    {"code": "C16", "name": "深蓝色", "hex": "#1557A8", "rgb": (21, 87, 168)},
    {"code": "D14", "name": "紫色", "hex": "#8B279B", "rgb": (139, 39, 155)},
    {"code": "F20", "name": "藕粉色", "hex": "#CD9391", "rgb": (205, 147, 145)},
    {"code": "G17", "name": "棕色", "hex": "#78524B", "rgb": (120, 82, 75)},
    {"code": "M12", "name": "深棕色", "hex": "#644749", "rgb": (100, 71, 73)},
    {"code": "G4", "name": "浅棕色", "hex": "#E1B383", "rgb": (225, 179, 131)},
    {"code": "M9", "name": "灰棕色", "hex": "#A58767", "rgb": (165, 135, 103)},
    {"code": "C15", "name": "青色", "hex": "#22C4C6", "rgb": (34, 196, 198)},
]

# 1-to-1 mapping from legacy self-assigned V1 codes (C01-C24) to official Mard codes
LEGACY_TO_MARD: dict[str, str] = {
    f"C{i:02d}": color["code"] for i, color in enumerate(PALETTE, start=1)
}
