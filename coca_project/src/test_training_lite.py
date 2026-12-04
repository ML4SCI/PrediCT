"""Regression tests for the UNet config in training_lite.py (see #12).

MONAI requires len(strides) == len(channels) - 1. The cluster config has
5 channel levels, so it needs 4 strides; the old hardcoded (2, 2, 1) only
had 3, and cluster mode crashed at UNet construction with:
    ValueError: the length of `strides` should equal to `len(channels) - 1`.

Run from coca_project/src with:
    python -m pytest test_training_lite.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from monai.networks.nets import UNet

from training_lite import get_unet_config


def _build(channels, strides):
    return UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        channels=channels,
        strides=strides,
        num_res_units=2,
    )


@pytest.mark.parametrize("debug", [True, False])
def test_unet_config_builds(debug):
    """Both modes' configs must construct a UNet (fails on the old code)."""
    channels, strides = get_unet_config(debug)
    assert len(strides) == len(channels) - 1
    model = _build(channels, strides)
    assert sum(p.numel() for p in model.parameters()) > 0


def test_debug_config_is_slim():
    channels, strides = get_unet_config(True)
    assert channels == (32, 64, 128)
    assert strides == (2, 2)


def test_cluster_config_is_full():
    channels, strides = get_unet_config(False)
    assert channels == (32, 64, 128, 256, 512)
    assert strides == (2, 2, 2, 2)


def test_cluster_channels_reject_short_strides():
    """Pin the original crash: 5 channel levels + 3 strides is invalid."""
    with pytest.raises(ValueError, match="length of `strides`"):
        _build((32, 64, 128, 256, 512), (2, 2, 1))
