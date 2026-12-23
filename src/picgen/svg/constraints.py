"""Offline replica of the official Drawing with LLMs SVG constraints."""

from __future__ import annotations

from dataclasses import dataclass, field

from defusedxml import ElementTree as etree


class ValidationError(ValueError):
    """Raised when an SVG violates competition constraints."""


COMMON_ATTRS = {
    "id",
    "clip-path",
    "clip-rule",
    "color",
    "color-interpolation",
    "color-interpolation-filters",
    "color-rendering",
    "display",
    "fill",
    "fill-opacity",
    "fill-rule",
    "filter",
    "flood-color",
    "flood-opacity",
    "lighting-color",
    "marker-end",
    "marker-mid",
    "marker-start",
    "mask",
    "opacity",
    "paint-order",
    "stop-color",
    "stop-opacity",
    "stroke",
    "stroke-dasharray",
    "stroke-dashoffset",
    "stroke-linecap",
    "stroke-linejoin",
    "stroke-miterlimit",
    "stroke-opacity",
    "stroke-width",
    "transform",
}


def _default_allowed_elements() -> dict[str, set[str]]:
    return {
        "common": set(COMMON_ATTRS),
        "svg": {"width", "height", "viewBox", "preserveAspectRatio"},
        "g": {"viewBox"},
        "defs": set(),
        "symbol": {"viewBox", "x", "y", "width", "height"},
        "use": {"x", "y", "width", "height", "href"},
        "marker": {
            "viewBox",
            "preserveAspectRatio",
            "refX",
            "refY",
            "markerUnits",
            "markerWidth",
            "markerHeight",
            "orient",
        },
        "pattern": {
            "viewBox",
            "preserveAspectRatio",
            "x",
            "y",
            "width",
            "height",
            "patternUnits",
            "patternContentUnits",
            "patternTransform",
            "href",
        },
        "linearGradient": {
            "x1",
            "x2",
            "y1",
            "y2",
            "gradientUnits",
            "gradientTransform",
            "spreadMethod",
            "href",
        },
        "radialGradient": {
            "cx",
            "cy",
            "r",
            "fx",
            "fy",
            "fr",
            "gradientUnits",
            "gradientTransform",
            "spreadMethod",
            "href",
        },
        "stop": {"offset"},
        "filter": {"x", "y", "width", "height", "filterUnits", "primitiveUnits"},
        "feBlend": {"result", "in", "in2", "mode"},
        "feColorMatrix": {"result", "in", "type", "values"},
        "feComposite": {
            "result",
            "style",
            "in",
            "in2",
            "operator",
            "k1",
            "k2",
            "k3",
            "k4",
        },
        "feFlood": {"result"},
        "feGaussianBlur": {"result", "in", "stdDeviation", "edgeMode"},
        "feMerge": {"result", "x", "y", "width", "height"},
        "feMergeNode": {"result", "in"},
        "feOffset": {"result", "in", "dx", "dy"},
        "feTurbulence": {
            "result",
            "baseFrequency",
            "numOctaves",
            "seed",
            "stitchTiles",
            "type",
        },
        "path": {"d"},
        "rect": {"x", "y", "width", "height", "rx", "ry"},
        "circle": {"cx", "cy", "r"},
        "ellipse": {"cx", "cy", "rx", "ry"},
        "line": {"x1", "y1", "x2", "y2"},
        "polyline": {"points"},
        "polygon": {"points"},
    }


@dataclass(frozen=True)
class SVGConstraints:
    max_svg_size: int = 10000
    allowed_elements: dict[str, set[str]] = field(default_factory=_default_allowed_elements)

    def validate_svg(self, svg_code: str) -> None:
        if not isinstance(svg_code, str) or not svg_code.strip():
            raise ValidationError("SVG is empty")

        encoded = svg_code.encode("utf-8")
        if len(encoded) > self.max_svg_size:
            raise ValidationError("SVG exceeds allowed size")

        try:
            tree = etree.fromstring(
                encoded,
                forbid_dtd=True,
                forbid_entities=True,
                forbid_external=True,
            )
        except Exception as exc:  # noqa: BLE001 - surface parse issues as validation errors
            raise ValidationError(f"SVG could not be parsed: {exc}") from exc

        allowed_tags = set(self.allowed_elements)
        root_tag = tree.tag.split("}")[-1]
        if root_tag != "svg":
            raise ValidationError("Root element must be svg")

        for element in tree.iter():
            tag_name = element.tag.split("}")[-1]
            if tag_name not in allowed_tags or tag_name == "common":
                raise ValidationError(f"Disallowed element: {tag_name}")

            for attr, attr_value in element.attrib.items():
                attr_name = attr.split("}")[-1]
                if attr_name == "xmlns" or attr_name.startswith("xmlns"):
                    continue
                if (
                    attr_name not in self.allowed_elements[tag_name]
                    and attr_name not in self.allowed_elements["common"]
                ):
                    raise ValidationError(f"Disallowed attribute: {attr_name}")

                value = "" if attr_value is None else str(attr_value)
                lowered = value.lower()
                if "data:" in lowered:
                    raise ValidationError("Embedded data not allowed")
                if ";base64" in lowered:
                    raise ValidationError("Base64 encoded content not allowed")
                if attr_name == "href" and not value.startswith("#"):
                    raise ValidationError(
                        f'Invalid href attribute in <{tag_name}>. Only internal references '
                        f'(starting with "#") are allowed. Found: "{value}"'
                    )

    def is_valid(self, svg_code: str) -> bool:
        try:
            self.validate_svg(svg_code)
            return True
        except ValidationError:
            return False
