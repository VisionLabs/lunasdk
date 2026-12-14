"""Verify Pillow loading with and without the native loadPil binding."""

from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from lunavl.sdk.image_utils import image as image_module
from lunavl.sdk.image_utils.image import ColorFormat, VLImage


@pytest.mark.parametrize("use_native", [True, False], ids=["native", "legacy"])
@pytest.mark.parametrize("color_format", [None, ColorFormat.R8], ids=["default-rgb", "r8"])
def test_pillow_image_loading(monkeypatch, use_native, color_format):
    """Verify binding selection and SDK pixel values for the requested output format."""
    if use_native:
        if not hasattr(image_module.CoreImage, "loadPil"):
            pytest.skip("This FaceEngine build has no loadPil binding")
    else:
        monkeypatch.delattr(image_module.CoreImage, "loadPil", raising=False)

    colors = np.array([[[119, 97, 70], [116, 94, 67], [96, 74, 47], [99, 77, 50]]], dtype=np.uint8)
    pixels = np.tile(colors, (2, 8, 1))
    expected = VLImage(pixels, colorFormat=color_format)
    with patch.object(image_module, "pilToNumpy", wraps=image_module.pilToNumpy) as legacy_conversion:
        loaded = VLImage(Image.fromarray(pixels), colorFormat=color_format)

    assert legacy_conversion.call_count == (0 if use_native else 1)
    assert loaded.format == expected.format
    np.testing.assert_array_equal(loaded.asNPArray(), expected.asNPArray())
