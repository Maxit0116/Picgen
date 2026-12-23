from picgen.model import Model, diffusion_available
from picgen.svg.constraints import SVGConstraints
from picgen.vectorize import image_to_svg
from PIL import Image, ImageDraw


def test_auto_backend_runs_without_diffusion_weights():
    model = Model(backend="auto", timeout_seconds=60)
    svg = model.predict("a snowy plain")
    SVGConstraints().validate_svg(svg)
    if not diffusion_available():
        assert model.backend_name == "template"


def test_vectorized_image_is_accepted_by_model_sanitizer():
    image = Image.new("RGB", (384, 384), "#88aacc")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 200, 220), fill="#224466")
    draw.ellipse((220, 80, 340, 200), fill="#dd7744")
    svg = image_to_svg(image)
    SVGConstraints().validate_svg(svg)
