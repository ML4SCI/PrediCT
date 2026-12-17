import sys, numpy as np, slicer, qt
from scipy import ndimage
out = sys.argv[1]
vol = slicer.util.loadVolume(out + "/ct_from_dicom.nrrd")
seg = slicer.util.loadSegmentation(out + "/c1167b5379c9.seg.nrrd")
arr = slicer.util.arrayFromVolume(vol); fat = (arr >= -200) & (arr <= -30)
w = slicer.qMRMLSegmentEditorWidget(); w.setMRMLScene(slicer.mrmlScene)
en = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode"); w.setMRMLSegmentEditorNode(en)
w.setSegmentationNode(seg); w.setSourceVolumeNode(vol); w.show(); slicer.app.processEvents()
mask_cb = w.findChild(qt.QComboBox, "MaskModeComboBox"); ow_cb = w.findChild(qt.QComboBox, "OverwriteModeComboBox")
ow_cb.setCurrentText("Allow overlap")
sac0 = slicer.util.arrayFromSegmentBinaryLabelmap(seg, "pericardial_sac", vol) > 0
# Daniel shrinks the sac (erode 15 voxels in-plane) with the Erase-like path
small = ndimage.binary_erosion(sac0, structure=np.ones((1, 31, 31)))
slicer.util.updateSegmentBinaryLabelmapFromArray(small.astype(np.uint8), seg, "pericardial_sac", vol)
slicer.app.processEvents()
def thr():
    w.setCurrentSegmentID("epicardial_fat"); mask_cb.setCurrentText("Inside pericardial_sac"); slicer.app.processEvents()
    w.setActiveEffectByName("Threshold"); e = w.activeEffect()
    e.setParameter("MinimumThreshold", "-200"); e.setParameter("MaximumThreshold", "-30"); e.self().onApply(); slicer.app.processEvents()
    return slicer.util.arrayFromSegmentBinaryLabelmap(seg, "epicardial_fat", vol) > 0
epi = thr()
print(f"REDO_THRESHOLD_ONLY: epi={epi.sum()} outside_new_sac={(epi & ~small).sum()} expected={(fat & small).sum()}")
# Clear first, then threshold
w.setCurrentSegmentID("epicardial_fat"); w.setActiveEffectByName("Logical operators"); e = w.activeEffect()
e.setParameter("Operation", "CLEAR"); e.self().onApply(); slicer.app.processEvents()
epi = thr()
print(f"CLEAR_THEN_THRESHOLD: epi={epi.sum()} outside_new_sac={(epi & ~small).sum()} expected={(fat & small).sum()}")
slicer.app.exit(0)
