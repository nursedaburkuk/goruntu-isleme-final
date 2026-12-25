"""Öznitelik çıkarımı: python3 src/extract.py <A|B> [raw|minmax|clahe]

raw    : ham piksel; histogram ve GLCM aralığı = geliştirme karelerinin ortak min/maks (config.json)
minmax : her kare kendi min/maks değeriyle [0,1]; aralık [0,1]; sabit kare sıfırla doldurulur, işaretlenir
clahe  : minmax * 255 -> en yakın tam sayı -> uint8 -> CLAHE(clipLimit=2.0, tileGridSize=(8,8)) -> /255; aralık [0,1]
Maskeler (labels/<M>) yeniden üretilmez. raw sürümde D15 için çekirdek içi min-maks doku da hesaplanır.
Çıktı: cells_<M>_<version>.csv
"""
import csv, json, os, sys
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import nucleus_records, TEXTURE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "Fluo-N2DH-GOWT1")


def dev_range():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "split.csv"))) if r["split"] == "dev"]
    lo, hi = 255, 0
    for r in rows:
        x = cv2.imread(os.path.join(DATA, r["sequence"], f"t{int(r['frame']):03d}.tif"), cv2.IMREAD_GRAYSCALE)
        lo, hi = min(lo, int(x.min())), max(hi, int(x.max()))
    return lo, hi


def version_image(raw, version):
    raw = raw.astype(np.float64)
    if version == "raw":
        return raw, 0
    mn, mx = raw.min(), raw.max()
    if mx == mn:
        mm, const = np.zeros_like(raw), 1
    else:
        mm, const = (raw - mn) / (mx - mn), 0
    if version == "minmax":
        return mm, const
    u8 = np.rint(mm * 255).astype(np.uint8)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
    return cl.astype(np.float64) / 255.0, const


def main(method, version="raw"):
    cfg = json.load(open(os.path.join(ROOT, "config.json")))
    lo, hi = (cfg["intensity_range"]["lo"], cfg["intensity_range"]["hi"]) if version == "raw" else (0.0, 1.0)
    L, d = cfg["glcm"]["levels"], cfg["glcm"]["distance"]
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "split.csv"))) if r["split"] != "buffer"]
    out = []
    for r in rows:
        s, f = r["sequence"], int(r["frame"])
        raw = cv2.imread(os.path.join(DATA, s, f"t{f:03d}.tif"), cv2.IMREAD_GRAYSCALE)
        img, const = version_image(raw, version)
        lab = cv2.imread(os.path.join(ROOT, "labels", method, s, f"t{f:03d}.png"), cv2.IMREAD_UNCHANGED).astype(np.int32)
        recs = nucleus_records(img, lab, lo, hi, L, d)
        if version == "raw":
            n15 = {x["object_id"]: x for x in nucleus_records(img, lab, lo, hi, L, d, texture_mode="per_nucleus")}
        for rec in recs:
            base = dict(method=method, version=version, sequence=s, frame=f, split=r["split"],
                        label=int(r["label"]), constant_frame=const)
            base.update(rec)
            if version == "raw":
                e = n15[rec["object_id"]]
                for k in TEXTURE:
                    base["n15_" + k] = e[k]
                base["n15_constant"] = e["constant"]
            out.append(base)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(ROOT, f"cells_{method}_{version}.csv"), index=False, na_rep="NA")
    print(method, version, len(df), "çekirdek;", int(df.valid.sum()), "geçerli")


if __name__ == "__main__":
    if sys.argv[1] == "range":
        print(dev_range())
    else:
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "raw")
