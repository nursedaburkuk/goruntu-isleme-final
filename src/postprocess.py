"""A ve B için ortak son işlem ve nesne etiketleme kuralı.

Sıra (her iki yönteme aynen uygulanır, tam 1024 x 1024 karede):
  1. Delik doldurma (scipy binary_fill_holes)
  2. 300 pikselden küçük bağlı bileşenleri giderme (8-bağlantı; vizedeki min_area)
  3. Etiketleme: 8-bağlantılı bağlı bileşen; SEPARATION="watershed" seçilirse
     uzaklık dönüşümü + yerel maksimum + işaretçi kontrollü watershed.
Etiketler 1..N olarak ardışık numaralanır.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import segmentation as sk_seg, feature

MIN_AREA = 300
SEPARATION = {"method": "none"}


def remove_small(mask, min_area=MIN_AREA):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def label(mask, separation=None):
    sep = separation or SEPARATION
    if sep["method"] == "none":
        return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1].astype(np.int32)
    if sep["method"] == "watershed":
        dist = ndi.distance_transform_edt(mask)
        cc = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1]
        peaks = feature.peak_local_max(dist, min_distance=sep["min_distance"], labels=cc,
                                       exclude_border=False)
        markers = np.zeros(mask.shape, np.int32)
        markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
        lab = sk_seg.watershed(-dist, markers, mask=mask)
        ids, areas = np.unique(lab[lab > 0], return_counts=True)
        lab[np.isin(lab, ids[areas < MIN_AREA])] = 0
        lab, _, _ = sk_seg.relabel_sequential(lab)
        return lab.astype(np.int32)
    raise ValueError(sep)


def postprocess(pre, separation=None):
    post = ndi.binary_fill_holes(pre.astype(bool))
    post = remove_small(post)
    return post, label(post, separation)
