"""GLCM ayar deneyi: python3 src/glcm_experiment.py A B
Geliştirmeden seed 31074 ile sekans başına 3 kare seçilir. L ∈ {16, 32} × d ∈ {1, 2}.
Kullanılabilir nesne: geçerli (kenara değmeyen) ve sekiz doku değeri de tanımlı nesne.
Çıktı: glcm_experiment.csv (özet) ve glcm_experiment_objects.csv
"""
import csv, json, os, sys
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import nucleus_records, TEXTURE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "Fluo-N2DH-GOWT1")


def subset():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "split.csv"))) if r["split"] == "dev"]
    rng = np.random.default_rng(31074)
    out = []
    for s in ("01", "02"):
        fr = sorted(int(r["frame"]) for r in rows if r["sequence"] == s)
        out += [(s, int(f)) for f in sorted(rng.choice(fr, 3, replace=False))]
    return out


def main(methods):
    cfg = json.load(open(os.path.join(ROOT, "config.json")))
    lo, hi = cfg["intensity_range"]["lo"], cfg["intensity_range"]["hi"]
    objs = []
    for m in methods:
        for s, f in subset():
            raw = cv2.imread(os.path.join(DATA, s, f"t{f:03d}.tif"), cv2.IMREAD_GRAYSCALE).astype(np.float64)
            lab = cv2.imread(os.path.join(ROOT, "labels", m, s, f"t{f:03d}.png"), cv2.IMREAD_UNCHANGED).astype(np.int32)
            for L in (16, 32):
                for d in (1, 2):
                    for r in nucleus_records(raw, lab, lo, hi, L, d):
                        if not r["valid"]:
                            continue
                        e = dict(method=m, sequence=s, frame=f, L=L, d=d, object_id=r["object_id"],
                                 usable=int(all(np.isfinite(r[k]) for k in TEXTURE)))
                        e.update({k: r[k] for k in TEXTURE})
                        objs.append(e)
    df = pd.DataFrame(objs)
    df.to_csv(os.path.join(ROOT, "glcm_experiment_objects.csv"), index=False, na_rep="NA")
    summ = df.groupby(["method", "L", "d", "sequence"]).agg(
        frames=("frame", "nunique"), objects=("object_id", "size"), usable=("usable", "sum"),
        contrast_mean=("glcm_contrast", "mean"), contrast_sd=("glcm_contrast", lambda x: x.std(ddof=0)),
        homogeneity_mean=("glcm_homogeneity", "mean"),
        homogeneity_sd=("glcm_homogeneity", lambda x: x.std(ddof=0))).reset_index()
    summ.to_csv(os.path.join(ROOT, "glcm_experiment.csv"), index=False)
    print("Alt küme:", subset())
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
