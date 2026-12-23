from picgen.model import Model
from picgen.svg.constraints import SVGConstraints


OFFICIAL_PROMPTS = [
    "a purple forest at dusk",
    "gray wool coat with a faux fur collar",
    "a lighthouse overlooking the ocean",
    "burgundy corduroy pants with patch pockets and silver buttons",
    "orange corduroy overalls",
    "a purple silk scarf with tassel trim",
    "a green lagoon under a cloudy sky",
    "crimson rectangles forming a chaotic grid",
    "purple pyramids spiraling around a bronze cone",
    "magenta trapezoids layered on a transluscent silver sheet",
    "a snowy plain",
    "black and white checkered pants",
    "a starlit night over snow-covered peaks",
    "khaki triangles and azure crescents",
    "a maroon dodecahedron interwoven with teal threads",
]


def test_template_backend_returns_valid_svg_for_official_prompts():
    model = Model(backend="template", timeout_seconds=5)
    constraints = SVGConstraints()
    for prompt in OFFICIAL_PROMPTS:
        svg = model.predict(prompt)
        constraints.validate_svg(svg)


def test_empty_and_long_prompts_still_return_valid_svg():
    model = Model(backend="template", timeout_seconds=5)
    constraints = SVGConstraints()
    constraints.validate_svg(model.predict(""))
    constraints.validate_svg(model.predict("a " * 300))
