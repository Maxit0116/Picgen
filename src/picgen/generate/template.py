"""Deterministic template backend used before diffusion weights are ready."""

from __future__ import annotations

import hashlib
import re


_COLOR_WORDS = {
    "red": "#d64545",
    "orange": "#e07a3d",
    "yellow": "#e2c044",
    "green": "#3f8f5a",
    "blue": "#3d6fb6",
    "purple": "#7a4ea3",
    "pink": "#d978a0",
    "black": "#222222",
    "white": "#f7f4ee",
    "gray": "#8a8f98",
    "grey": "#8a8f98",
    "brown": "#8a5a3b",
    "gold": "#c6a15b",
    "silver": "#c0c5ce",
    "navy": "#243656",
    "teal": "#2f7f7a",
    "maroon": "#7a2e3a",
    "crimson": "#b4233a",
    "azure": "#3d8fd1",
    "khaki": "#b7a36a",
    "magenta": "#c43d8d",
    "burgundy": "#7c2d3a",
    "bronze": "#b08d57",
    "snow": "#f4f7fb",
    "snowy": "#f4f7fb",
}


def _colors_in(text: str) -> list[str]:
    found: list[str] = []
    for word, hex_color in _COLOR_WORDS.items():
        if re.search(rf"\b{word}\b", text) and hex_color not in found:
            found.append(hex_color)
    return found


def _palette(description: str) -> tuple[str, str, str]:
    text = description.lower()
    found = _colors_in(text)
    digest = hashlib.sha256(description.encode("utf-8")).digest()
    defaults = ["#3d6fb6", "#d96c4f", "#2f5d50", "#e2c044", "#7a4ea3"]
    while len(found) < 3:
        found.append(defaults[digest[len(found)] % len(defaults)])
    return found[0], found[1], found[2]


def _svg(shapes: list[str]) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
        + "".join(shapes)
        + "</svg>"
    )


class TemplateBackend:
    """Cheap legal SVG that still reflects colors and simple composition."""

    def generate(self, description: str) -> str:
        text = (description or "").strip().lower()
        primary, secondary, accent = _palette(text)
        night = any(token in text for token in ("night", "dusk", "starlit", "midnight"))
        bg = "#1b2433" if night else "#f4efe6"

        if "forest" in text:
            canopy = primary if "purple" in text else "#3f8f5a"
            shapes = [
                f'<rect x="0" y="0" width="384" height="384" fill="{bg}"/>',
                f'<rect x="0" y="250" width="384" height="134" fill="#2c4034"/>',
                f'<polygon points="48,270 96,140 144,270" fill="{canopy}"/>',
                f'<polygon points="130,280 192,110 254,280" fill="{canopy}"/>',
                f'<polygon points="230,270 300,150 360,270" fill="{secondary}"/>',
                f'<circle cx="312" cy="70" r="28" fill="#e2c044"/>',
            ]
            return _svg(shapes)

        if "lighthouse" in text:
            return _svg(
                [
                    '<rect x="0" y="0" width="384" height="384" fill="#8fb7d6"/>',
                    '<rect x="0" y="230" width="384" height="154" fill="#2f6f9f"/>',
                    '<polygon points="168,250 188,70 216,70 236,250" fill="#f4efe6"/>',
                    '<rect x="180" y="58" width="44" height="28" fill="#d64545"/>',
                    '<polygon points="176,58 202,28 228,58" fill="#7a2e3a"/>',
                    '<circle cx="202" cy="96" r="8" fill="#e2c044"/>',
                ]
            )

        if "lagoon" in text:
            water = "#3f8f5a" if "green" in text else "#3d8fd1"
            return _svg(
                [
                    '<rect x="0" y="0" width="384" height="384" fill="#9aa7b5"/>',
                    f'<ellipse cx="192" cy="250" rx="150" ry="70" fill="{water}"/>',
                    '<ellipse cx="192" cy="250" rx="90" ry="36" fill="#d7efe4"/>',
                ]
            )

        if "snowy plain" in text or ("plain" in text and "snow" in text):
            return _svg(
                [
                    '<rect x="0" y="0" width="384" height="384" fill="#d9e4ef"/>',
                    '<rect x="0" y="210" width="384" height="174" fill="#f7fbff"/>',
                    '<ellipse cx="192" cy="250" rx="170" ry="28" fill="#e8eef5"/>',
                ]
            )

        if "starlit" in text or "peaks" in text:
            return _svg(
                [
                    '<rect x="0" y="0" width="384" height="384" fill="#10182a"/>',
                    '<circle cx="60" cy="50" r="2" fill="#f7f4ee"/>',
                    '<circle cx="120" cy="80" r="2" fill="#f7f4ee"/>',
                    '<circle cx="200" cy="40" r="2" fill="#f7f4ee"/>',
                    '<circle cx="280" cy="66" r="2" fill="#f7f4ee"/>',
                    '<circle cx="330" cy="36" r="2" fill="#f7f4ee"/>',
                    '<polygon points="20,300 110,140 200,300" fill="#d9e4ef"/>',
                    '<polygon points="150,310 250,120 360,310" fill="#eef3f8"/>',
                    '<polygon points="90,150 110,140 128,158" fill="#ffffff"/>',
                    '<polygon points="232,140 250,120 270,146" fill="#ffffff"/>',
                ]
            )

        if any(word in text for word in ("pants", "coat", "scarf", "overalls", "dress", "shirt")):
            garment = primary
            if "coat" in text:
                fur = "#d9c7b0" if "fur" in text else accent
                body = (
                    f'<rect x="108" y="70" width="168" height="230" rx="16" fill="{garment}"/>'
                    f'<rect x="148" y="48" width="88" height="40" rx="12" fill="{fur}"/>'
                )
            elif "scarf" in text:
                body = (
                    f'<rect x="86" y="150" width="212" height="54" rx="18" fill="{garment}"/>'
                    f'<rect x="250" y="198" width="28" height="90" fill="{garment}"/>'
                    f'<circle cx="264" cy="300" r="10" fill="{accent}"/>'
                )
            elif "overalls" in text:
                body = (
                    f'<rect x="124" y="120" width="136" height="190" fill="{garment}"/>'
                    f'<rect x="124" y="70" width="28" height="70" fill="{garment}"/>'
                    f'<rect x="232" y="70" width="28" height="70" fill="{garment}"/>'
                    f'<rect x="150" y="150" width="84" height="50" fill="{accent}"/>'
                )
            else:
                check_a = "#111111" if "black" in text else garment
                check_b = "#f7f4ee" if "white" in text else accent
                if "checkered" in text:
                    cells = []
                    for row in range(6):
                        for col in range(4):
                            fill = check_a if (row + col) % 2 == 0 else check_b
                            cells.append(
                                f'<rect x="{112 + col * 40}" y="{70 + row * 40}" width="40" height="40" fill="{fill}"/>'
                            )
                    body = "".join(cells)
                else:
                    body = (
                        f'<rect x="118" y="60" width="64" height="250" fill="{garment}"/>'
                        f'<rect x="202" y="60" width="64" height="250" fill="{garment}"/>'
                        f'<rect x="118" y="60" width="148" height="36" fill="{accent}"/>'
                    )
            return _svg([f'<rect x="0" y="0" width="384" height="384" fill="#efe7dc"/>', body])

        if "grid" in text or "rectangles" in text:
            cells = []
            colors = [primary, secondary, accent, "#f4efe6"]
            for row in range(4):
                for col in range(4):
                    x = 36 + col * 80 + ((row * 13) % 17)
                    y = 36 + row * 80 + ((col * 11) % 15)
                    cells.append(
                        f'<rect x="{x}" y="{y}" width="58" height="46" fill="{colors[(row + col) % 4]}"/>'
                    )
            return _svg(['<rect x="0" y="0" width="384" height="384" fill="#f3d6d8"/>', *cells])

        if "pyramid" in text or "cone" in text:
            cone = "#b08d57" if "bronze" in text else accent
            pyramids = []
            for i, (x, y) in enumerate(((70, 250), (120, 180), (190, 130), (260, 180), (300, 250), (190, 250))):
                pyramids.append(
                    f'<polygon points="{x},{y} {x+28},{y-50} {x+56},{y}" fill="{primary}"/>'
                )
            return _svg(
                [
                    '<rect x="0" y="0" width="384" height="384" fill="#f4efe6"/>',
                    f'<polygon points="160,280 192,150 224,280" fill="{cone}"/>',
                    *pyramids,
                ]
            )

        if "trapezoid" in text:
            return _svg(
                [
                    '<rect x="0" y="0" width="384" height="384" fill="#d9dee6"/>',
                    '<polygon points="70,250 314,250 280,150 104,150" fill="#c0c5ce"/>',
                    f'<polygon points="90,230 180,230 164,170 106,170" fill="{primary}"/>',
                    f'<polygon points="190,210 300,210 280,140 210,140" fill="{primary}"/>',
                ]
            )

        if "crescent" in text or "triangles" in text:
            return _svg(
                [
                    '<rect x="0" y="0" width="384" height="384" fill="#f7f1de"/>',
                    f'<polygon points="60,250 110,150 160,250" fill="{primary}"/>',
                    f'<polygon points="150,280 200,170 250,280" fill="{primary}"/>',
                    f'<path d="M250 120 a50 50 0 1 0 0 100 a36 36 0 1 1 0 -100" fill="{secondary}"/>',
                    f'<path d="M300 220 a40 40 0 1 0 0 80 a28 28 0 1 1 0 -80" fill="{secondary}"/>',
                ]
            )

        if "dodecahedron" in text:
            return _svg(
                [
                    '<rect x="0" y="0" width="384" height="384" fill="#f4efe6"/>',
                    f'<polygon points="192,70 280,130 250,240 134,240 104,130" fill="{primary}"/>',
                    f'<path d="M70 300 C120 180, 180 320, 240 190 S 330 260, 350 160" fill="none" stroke="{secondary}" stroke-width="10"/>',
                    f'<path d="M40 250 C110 140, 200 280, 270 150 S 340 220, 360 200" fill="none" stroke="{secondary}" stroke-width="8"/>',
                ]
            )

        return _svg(
            [
                f'<rect x="0" y="0" width="384" height="384" fill="{bg}"/>',
                f'<rect x="48" y="48" width="120" height="120" fill="{primary}"/>',
                f'<circle cx="250" cy="130" r="58" fill="{accent}"/>',
                f'<polygon points="80,320 192,200 304,320" fill="{secondary}"/>',
            ]
        )
