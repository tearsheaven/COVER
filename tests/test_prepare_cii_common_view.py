from __future__ import annotations

from PIL import Image

from scripts.counterfactual.prepare_cii_common_view import content_id


def test_content_id_is_deterministic_and_content_sensitive() -> None:
    red = Image.new("RGB", (3, 2), (255, 0, 0))
    red_copy = Image.new("RGB", (3, 2), (255, 0, 0))
    blue = Image.new("RGB", (3, 2), (0, 0, 255))
    resized_red = Image.new("RGB", (2, 3), (255, 0, 0))
    assert content_id(red) == content_id(red_copy)
    assert content_id(red) != content_id(blue)
    assert content_id(red) != content_id(resized_red)
