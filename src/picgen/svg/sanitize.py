"""Strip disallowed SVG content and fall back when the result is unusable."""

from __future__ import annotations

import re

from lxml import etree

from picgen.svg.constraints import SVGConstraints, ValidationError
from picgen.svg.fallback import DEFAULT_SVG

_SVG_NS = "http://www.w3.org/2000/svg"
_XLINK_NS = "http://www.w3.org/1999/xlink"


def _local_name(tag: str) -> str:
    if not isinstance(tag, str):
        return ""
    name = tag.split("}")[-1]
    if ":" in name:
        name = name.split(":")[-1]
    return name


def _clean_attrib(element: etree._Element, allowed: set[str], common: set[str]) -> None:
    for attr in list(element.attrib):
        attr_name = _local_name(attr)
        if attr_name in {"xmlns", "xmlns:xlink"} or attr.startswith("xmlns"):
            continue
        value = element.attrib.get(attr, "")
        lowered = value.lower()
        disallowed_attr = attr_name not in allowed and attr_name not in common
        bad_href = attr_name == "href" and not value.startswith("#")
        embedded = "data:" in lowered or ";base64" in lowered
        if disallowed_attr or bad_href or embedded:
            del element.attrib[attr]


def _rewrite_unprefixed_svg(root: etree._Element) -> None:
    """Rewrite Clark-notation / prefixed tags to unprefixed SVG local names."""

    def _rewrite(element: etree._Element) -> None:
        if not isinstance(element.tag, str):
            return
        element.tag = _local_name(element.tag)
        rewritten: dict[str, str] = {}
        for attr, value in list(element.attrib.items()):
            local = _local_name(attr)
            if local in {"xmlns", "xmlns:xlink"} or attr.startswith("xmlns") or local.startswith("xmlns"):
                continue
            rewritten[local] = value
        element.attrib.clear()
        element.attrib.update(rewritten)
        for child in list(element):
            _rewrite(child)

    _rewrite(root)
    cleanup = getattr(etree, "cleanup_namespaces", None)
    if callable(cleanup):
        try:
            cleanup(root)
        except Exception:
            pass


def _strip_namespace_prefixes(svg_code: str) -> str:
    """Turn ``<ns0:svg>`` / ``</ns0:rect>`` into unprefixed SVG markup."""
    return re.sub(r"(</?)([A-Za-z_][\w.-]*):", r"\1", svg_code)


def sanitize_svg(svg_code: str, constraints: SVGConstraints | None = None) -> str:
    constraints = constraints or SVGConstraints()
    if not isinstance(svg_code, str) or not svg_code.strip():
        return DEFAULT_SVG

    parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True)
    try:
        root = etree.fromstring(svg_code.encode("utf-8"), parser=parser)
    except etree.XMLSyntaxError:
        return DEFAULT_SVG

    if _local_name(root.tag) != "svg":
        return DEFAULT_SVG

    allowed_tags = {name for name in constraints.allowed_elements if name != "common"}
    common = constraints.allowed_elements["common"]

    for element in list(root.iter()):
        tag_name = _local_name(element.tag)
        if tag_name not in allowed_tags:
            parent = element.getparent()
            if parent is not None:
                parent.remove(element)
            continue
        _clean_attrib(element, constraints.allowed_elements[tag_name], common)
        if tag_name == "path" and not (element.get("d") or "").strip():
            parent = element.getparent()
            if parent is not None:
                parent.remove(element)

    _rewrite_unprefixed_svg(root)
    # Drop unused namespace declarations that some parsers keep as attributes.
    cleaned = etree.tostring(root, encoding="unicode")
    cleaned = _strip_namespace_prefixes(cleaned)
    stripped = cleaned.strip()
    if not stripped.startswith("<svg"):
        match = re.search(r"<svg[\s>]", stripped)
        cleaned = stripped[match.start() :] if match else stripped
        stripped = cleaned.strip()
    open_tag = stripped.split(">", 1)[0]
    if "xmlns=" not in open_tag:
        cleaned = stripped.replace("<svg", f'<svg xmlns="{_SVG_NS}"', 1)

    try:
        constraints.validate_svg(cleaned)
        return cleaned
    except ValidationError:
        return DEFAULT_SVG


def ensure_valid_svg(svg_code: str, constraints: SVGConstraints | None = None) -> str:
    constraints = constraints or SVGConstraints()
    try:
        constraints.validate_svg(svg_code)
        return svg_code
    except ValidationError:
        sanitized = sanitize_svg(svg_code, constraints)
        try:
            constraints.validate_svg(sanitized)
            return sanitized
        except ValidationError:
            return DEFAULT_SVG
