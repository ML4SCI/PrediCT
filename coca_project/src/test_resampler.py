import importlib.util
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent


def load(rel_path):
    spec = importlib.util.spec_from_file_location(rel_path.replace('/', '_'), HERE / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_volume(array, pixel_type):
    # 3 mm slices, so resampling to 1 mm runs past the last input slice
    img = sitk.Cast(sitk.GetImageFromArray(array), pixel_type)
    img.SetSpacing((1.0, 1.0, 3.0))
    return img


def resamplers():
    flat = load('data/resampler.py')
    data_cls = load('data/COCA_resampler.py').COCAResampler
    scripts_cls = load('COCA_scripts/COCA_resampler.py').COCAResampler

    def from_class(cls, method):
        obj = cls.__new__(cls)  # skip __init__, which creates output folders
        obj.target_spacing = [1.0, 1.0, 1.0]
        return getattr(obj, method)

    return {
        'data/resampler.py': lambda v, **kw: flat.resample_volume(v, new_spacing=[1.0, 1.0, 1.0], **kw),
        'data/COCA_resampler.py': from_class(data_cls, 'process_volume'),
        'COCA_scripts/COCA_resampler.py': from_class(scripts_cls, 'resample_volume'),
    }


@pytest.mark.parametrize('name', list(resamplers()))
def test_out_of_field_voxels_are_background(name):
    resample = resamplers()[name]

    mask = make_volume(np.zeros((5, 8, 8), dtype=np.uint8), sitk.sitkUInt8)
    out_mask = sitk.GetArrayFromImage(resample(mask, is_mask=True))
    assert out_mask.max() == 0, 'empty mask gained foreground voxels'

    ct = make_volume(np.full((5, 8, 8), -1024, dtype=np.int16), sitk.sitkInt16)
    out_ct = sitk.GetArrayFromImage(resample(ct, is_mask=False))
    assert (out_ct == -1024).all(), 'out-of-field CT voxels are not air'


def test_default_value_can_be_overridden():
    resample = resamplers()['data/resampler.py']
    ct = make_volume(np.zeros((5, 8, 8), dtype=np.int16), sitk.sitkInt16)
    out = sitk.GetArrayFromImage(resample(ct, is_mask=False, default_value=-2000))
    assert out[-1].min() == -2000
