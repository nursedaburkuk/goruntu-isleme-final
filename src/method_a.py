"""Yöntem A: vizedeki klasik pipeline (E45) aynen uygulanır.

Ara çıktılar:
  masks/A/pre/<seq>/tNNN.png   son işlem öncesi ikili maske (yoğunluk + filtre + Otsu + erozyon)
  masks/A/post/<seq>/tNNN.png  son işlem sonrası ikili maske (delik doldurma + <300 px giderme)
  labels/A/<seq>/tNNN.png      16 bit nesne etiketleri (8-bağlantılı bağlı bileşen)
  timing_A.csv                 ms/kare (ön işleme + segmentasyon + son işlem + etiketleme)
Tampon kareler işlenmez.
"""
import json, os, sys, time, csv
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import vize_methods as vm
from postprocess import postprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "Fluo-N2DH-GOWT1")
CFG = json.load(open(os.path.join(ROOT, "vize_final_pipeline.json"), encoding="utf-8"))["config"]


def segment_a(img):
    """Son işlem öncesi maske: vizedeki sıranın son işlemden önceki kısmı."""
    x = vm.apply_intensity(img, CFG["intensity"])
    for f in CFG["filters"]:
        x = vm.apply_filter(x, f)
    mask, thr = vm.apply_segmentation(x, CFG["segmentation"])
    mask = vm.apply_morphology(mask, CFG["morphology"])
    return mask, thr


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "split.csv"))) if r["split"] != "buffer"]
    out = []
    for r in rows:
        s, f = r["sequence"], int(r["frame"])
        img = vm.read_gray(DATA, s, f)
        t0 = time.perf_counter()
        pre, thr = segment_a(img)
        post, labels = postprocess(pre)
        ms = (time.perf_counter() - t0) * 1000
        # Vize ile özdeşlik kontrolü: aynı sayım
        assert labels.max() == vm.run_pipeline(img, CFG), (s, f)
        for kind, arr in (("pre", pre), ("post", post)):
            d = os.path.join(ROOT, "masks", "A", kind, s); os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f"t{f:03d}.png"), arr.astype(np.uint8) * 255)
        d = os.path.join(ROOT, "labels", "A", s); os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"t{f:03d}.png"), labels.astype(np.uint16))
        out.append(dict(method="A", sequence=s, frame=f, split=r["split"], otsu_threshold=float(thr),
                        objects=int(labels.max()), ms_per_frame=round(ms, 2)))
    with open(os.path.join(ROOT, "timing_A.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(len(out), "kare işlendi; ortalama ms/kare:", round(np.mean([o["ms_per_frame"] for o in out]), 1))


if __name__ == "__main__":
    main()
