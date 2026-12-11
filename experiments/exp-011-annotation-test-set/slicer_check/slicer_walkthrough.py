"""Run the Daniel Slicer guide steps through Slicer's own Segment Editor, headless.

Usage: Slicer --no-splash --no-main-window --python-script slicer_walkthrough.py <dicom_dir> <sac_nifti> <out_dir>
Draw-type edits go through effect.modifySelectedSegmentByLabelmap, the same call Draw/Paint use,
so the editor's masking (editable area, intensity range, overlap) is applied exactly as in the UI.
"""
import json, os, sys, traceback
import numpy as np
import slicer, vtk
from DICOMLib import DICOMUtils
from scipy import ndimage

dicom_dir, sac_path, out_dir = sys.argv[1:4]
report = {"checks": {}, "ui": {}}
def check(name, ok, detail=""):
    report["checks"][name] = {"ok": bool(ok), "detail": str(detail)}
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)

try:
    # --- Setup step 1: DICOM import + load ---
    db_dir = os.path.join(out_dir, "dicomdb")
    with DICOMUtils.TemporaryDICOMDatabase(db_dir) as db:
        DICOMUtils.importDicom(dicom_dir, db)
        patients = db.patients()
        series = [s for p in patients for st in db.studiesForPatient(p) for s in db.seriesForStudy(st)]
        check("dicom_single_series", len(series) == 1, f"{len(series)} series")
        loaded = DICOMUtils.loadSeriesByUID(series)
    vol = slicer.util.getNode(loaded[0])
    arr = slicer.util.arrayFromVolume(vol)  # (k, j, i)
    check("dicom_loads_as_volume", vol.IsA("vtkMRMLScalarVolumeNode"), f"shape={arr.shape} spacing={vol.GetSpacing()}")
    check("dicom_in_HU", arr.min() < -900 and arr.max() > 500, f"min={arr.min()} max={arr.max()}")

    # --- Setup step 2: window/level preset names ---
    try:
        presets = list(slicer.modules.volumes.logic().GetVolumeDisplayPresetIDs())
    except Exception as e:
        presets = [f"unavailable: {e}"]
    report["ui"]["window_level_presets"] = list(presets)
    print("window/level presets:", presets, flush=True)

    # --- Setup step 4: segmentation + three named segments ---
    seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
    seg.CreateDefaultDisplayNodes()
    seg.SetReferenceImageGeometryParameterFromVolumeNode(vol)
    ids = {n: seg.GetSegmentation().AddEmptySegment(n, n) for n in ["pericardial_sac", "epicardial_fat", "paracardial_fat"]}

    w = slicer.qMRMLSegmentEditorWidget()
    w.setMRMLScene(slicer.mrmlScene)
    en = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode")
    w.setMRMLSegmentEditorNode(en)
    w.setSegmentationNode(seg)
    setsrc = getattr(w, "setSourceVolumeNode", None) or getattr(w, "setMasterVolumeNode")
    setsrc(vol)
    w.show(); slicer.app.processEvents()
    import qt as _qt
    mask_cb = w.findChild(_qt.QComboBox, "MaskModeComboBox")
    ow_cb = w.findChild(_qt.QComboBox, "OverwriteModeComboBox")
    def ui(mask=None, overwrite=None):
        if overwrite: ow_cb.setCurrentText(overwrite)
        if mask: mask_cb.setCurrentText(mask)
        slicer.app.processEvents()

    # UI labels the guide quotes
    import qt
    effects = w.availableEffectNames() if hasattr(w, "availableEffectNames") else []
    report["ui"]["effects"] = list(effects)
    combos = {}
    for cb in w.findChildren(qt.QComboBox):
        items = [cb.itemText(i) for i in range(cb.count)]
        if items:
            combos[cb.objectName or f"combo{len(combos)}"] = items
    report["ui"]["comboboxes"] = combos
    labels = sorted({l.text for l in w.findChildren(qt.QLabel) if l.text})
    report["ui"]["labels"] = labels
    print("effects:", effects, flush=True)
    for k, v in combos.items():
        print("combo", k, v, flush=True)

    # --- Setup step 5: Modify other segments = Allow overlap ---
    ui(overwrite="Allow overlap")

    setmaskon = getattr(en, "SetSourceVolumeIntensityMask", None) or en.SetMasterVolumeIntensityMask
    setmaskrange = getattr(en, "SetSourceVolumeIntensityMaskRange", None) or en.SetMasterVolumeIntensityMaskRange

    def labelmap_from_array(a_kji):
        lm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
        lm.CopyOrientation(vol)
        slicer.util.updateVolumeFromArray(lm, a_kji.astype(np.uint8))
        oi = slicer.modules.segmentations.logic().CreateOrientedImageDataFromVolumeNode(lm)
        slicer.mrmlScene.RemoveNode(lm)
        return oi

    # --- Step 1: pericardial sac via the Draw effect path (Everywhere, intensity off) ---
    sac_node = slicer.util.loadLabelVolume(sac_path)
    tmpseg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
    tmpseg.SetReferenceImageGeometryParameterFromVolumeNode(vol)
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(sac_node, tmpseg)
    tmp_id = tmpseg.GetSegmentation().GetNthSegmentID(0)
    sac_kji = slicer.util.arrayFromSegmentBinaryLabelmap(tmpseg, tmp_id, vol) > 0
    slicer.mrmlScene.RemoveNode(tmpseg)
    print("sac voxels on DICOM grid:", int(sac_kji.sum()), flush=True)

    w.setCurrentSegmentID(ids["pericardial_sac"])
    ui(mask="Everywhere")
    setmaskon(False)
    w.setActiveEffectByName("Draw")
    eff = w.activeEffect()
    check("effect_Draw_exists", eff is not None)
    eff.modifySelectedSegmentByLabelmap(labelmap_from_array(sac_kji), slicer.qSlicerSegmentEditorAbstractEffect.ModificationModeSet)
    got_sac = slicer.util.arrayFromSegmentBinaryLabelmap(seg, ids["pericardial_sac"], vol) > 0
    check("step1_sac_drawn", (got_sac == sac_kji).mean() > 0.999, f"{int(got_sac.sum())} voxels")

    check("effect_FillBetweenSlices_exists", "Fill between slices" in effects)
    check("effect_Erase_exists", "Erase" in effects)

    # --- Step 2: epicardial fat = Threshold -200..-30, editable area inside pericardial_sac ---
    w.setCurrentSegmentID(ids["epicardial_fat"])
    ui(mask="Inside pericardial_sac")
    setmaskon(False)
    w.setActiveEffectByName("Threshold")
    eff = w.activeEffect()
    check("effect_Threshold_exists", eff is not None)
    eff.setParameter("MinimumThreshold", "-200")
    eff.setParameter("MaximumThreshold", "-30")
    eff.self().onApply(); slicer.app.processEvents()
    epi = slicer.util.arrayFromSegmentBinaryLabelmap(seg, ids["epicardial_fat"], vol) > 0
    fat = (arr >= -200) & (arr <= -30)
    exp_epi = fat & got_sac
    check("step2_epi_only_inside_sac", not (epi & ~got_sac).any(), f"{int((epi & ~got_sac).sum())} voxels outside sac")
    check("step2_epi_equals_fat_in_sac", (epi == exp_epi).all(), f"epi={int(epi.sum())} expected={int(exp_epi.sum())}")
    got_sac2 = slicer.util.arrayFromSegmentBinaryLabelmap(seg, ids["pericardial_sac"], vol) > 0
    check("step2_sac_not_erased_by_overlap", (got_sac2 == got_sac).all(), f"sac lost {int((got_sac & ~got_sac2).sum())} voxels")

    # --- Step 3: paracardial fat = rough outline (sac + 30 mm in-plane, drawn straight across the heart),
    #     editable area outside all segments, intensity -200..-30 ---
    sp = vol.GetSpacing()
    r = int(round(30 / sp[0]))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    disk = (xx ** 2 + yy ** 2) <= r * r
    outline = np.zeros_like(got_sac)
    for k in range(got_sac.shape[0]):
        if got_sac[k].any():
            outline[k] = ndimage.binary_dilation(got_sac[k], structure=disk)
    w.setCurrentSegmentID(ids["paracardial_fat"])
    ui(mask="Outside all segments")
    setmaskon(True)
    setmaskrange(-200, -30)
    w.setActiveEffectByName("Draw")
    w.activeEffect().modifySelectedSegmentByLabelmap(labelmap_from_array(outline), slicer.qSlicerSegmentEditorAbstractEffect.ModificationModeSet)
    para = slicer.util.arrayFromSegmentBinaryLabelmap(seg, ids["paracardial_fat"], vol) > 0
    exp_para = outline & fat & ~got_sac
    check("step3_para_excludes_sac", not (para & got_sac).any(), f"{int((para & got_sac).sum())} voxels in sac")
    check("step3_para_only_fat_HU", not (para & ~fat).any(), f"{int((para & ~fat).sum())} non-fat voxels")
    check("step3_para_equals_expected", (para == exp_para).all(), f"para={int(para.sum())} expected={int(exp_para.sum())}")

    vml = np.prod(sp) / 1000
    report["volumes_ml"] = {"sac": got_sac.sum() * vml, "epi": epi.sum() * vml, "para_standin": para.sum() * vml}

    # --- Save: .seg.nrrd ---
    out_seg = os.path.join(out_dir, "c1167b5379c9.seg.nrrd")
    ok = slicer.util.saveNode(seg, out_seg)
    check("save_seg_nrrd", ok and os.path.exists(out_seg), out_seg)
    # also save the CT on the same grid for the converter test
    slicer.util.saveNode(vol, os.path.join(out_dir, "ct_from_dicom.nrrd"))
    np.save(os.path.join(out_dir, "truth_epi_kji.npy"), epi)
    np.save(os.path.join(out_dir, "truth_para_kji.npy"), para)
    np.save(os.path.join(out_dir, "truth_sac_kji.npy"), got_sac)
except Exception:
    traceback.print_exc()
    report["error"] = traceback.format_exc()

with open(os.path.join(out_dir, "report.json"), "w") as f:
    json.dump(report, f, indent=1, default=float)
slicer.app.exit(0)
