"""Kontroller ve bonuslar: python3 src/controls.py <bolum> [yöntemler]

boundary : Kontrol 3 – sınır hatası. GT/SEG bulunan (tampon dışı) karelerde her yöntemin nesneleri
           GT çekirdekleriyle IoU >= 0,50 koşuluyla, en yüksek IoU'dan başlayarak bire bir eşlenir.
           İki yöntemin de eşlendiği GT çekirdeklerinde alan, çevre, dairesellik, ortalama yoğunluk,
           kontrast ve entropi için |yöntem − GT| karşılaştırılır.  -> boundary_matches.csv, boundary_summary.csv
tra      : B4 – TRA işaretleri her sekansta en çok örtüştükleri tahmin nesnesiyle bire bir eşlenir.
           -> tra_matches.csv
"""
import csv, json, os, sys
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import nucleus_records

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "Fluo-N2DH-GOWT1")
CFG = json.load(open(os.path.join(ROOT, "config.json")))
LO, HI = CFG["intensity_range"]["lo"], CFG["intensity_range"]["hi"]
BOUNDARY_FEATS = ["area", "perimeter", "circularity", "int_mean", "glcm_contrast", "int_entropy"]


def rd(p):
    return cv2.imread(p, cv2.IMREAD_UNCHANGED)


def frames(splits=("dev", "val", "test")):
    return [(r["sequence"], int(r["frame"]), r["split"], int(r["label"]))
            for r in csv.DictReader(open(os.path.join(ROOT, "split.csv"))) if r["split"] in splits]


def labels(method, s, f):
    return rd(os.path.join(ROOT, "labels", method, s, f"t{f:03d}.png")).astype(np.int32)


def overlap_table(a, b):
    """a, b etiket görüntüleri -> {(ia, ib): kesişim piksel sayısı}, alanlar."""
    m = (a > 0) & (b > 0)
    pairs, cnt = np.unique(np.stack([a[m], b[m]]), axis=1, return_counts=True)
    inter = {(int(i), int(j)): int(c) for (i, j), c in zip(pairs.T, cnt)}
    area_a = dict(zip(*np.unique(a[a > 0], return_counts=True)))
    area_b = dict(zip(*np.unique(b[b > 0], return_counts=True)))
    return inter, area_a, area_b


def greedy_iou(gt, pred, thr=0.5):
    inter, ag, ap = overlap_table(gt, pred)
    cand = sorted(((c / (ag[g] + ap[p] - c), g, p) for (g, p), c in inter.items()), reverse=True)
    used_g, used_p, match = set(), set(), {}
    for iou, g, p in cand:
        if iou < thr:
            break
        if g in used_g or p in used_p:
            continue
        used_g.add(g); used_p.add(p); match[g] = (p, iou)
    return match


def boundary(methods):
    rows = []
    for s, f, sp, lab in frames():
        gp = os.path.join(DATA, f"{s}_GT", "SEG", f"man_seg{f:03d}.tif")
        if not os.path.exists(gp):
            continue
        gt = rd(gp).astype(np.int32)
        raw = cv2.imread(os.path.join(DATA, s, f"t{f:03d}.tif"), cv2.IMREAD_GRAYSCALE).astype(np.float64)
        gfe = {r["object_id"]: r for r in nucleus_records(raw, gt, LO, HI)}
        per = {}
        for m in methods:
            L = labels(m, s, f)
            pfe = {r["object_id"]: r for r in nucleus_records(raw, L, LO, HI)}
            per[m] = (greedy_iou(gt, L), pfe)
        for g, ge in gfe.items():
            r = dict(sequence=s, frame=f, split=sp, label=lab, gt_id=g, gt_border=ge["border"])
            for m in methods:
                match, pfe = per[m]
                if g in match:
                    p, iou = match[g]
                    r[f"{m}_obj"] = p; r[f"{m}_iou"] = iou
                    for k in BOUNDARY_FEATS:
                        r[f"{m}_absdiff_{k}"] = abs(pfe[p][k] - ge[k])
                else:
                    r[f"{m}_obj"] = np.nan; r[f"{m}_iou"] = np.nan
            rows.append(r)
        for m in methods:  # GT ile eşleşmeyen ama GT'ye değen tahmin nesneleri (hata galerisi için)
            pass
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "boundary_matches.csv"), index=False, na_rep="NA")
    both = df.dropna(subset=[f"{m}_obj" for m in methods])
    summ = []
    for m in methods:
        for k in BOUNDARY_FEATS:
            summ.append(dict(method=m, feature=k, n_common=len(both),
                             mean_absdiff=both[f"{m}_absdiff_{k}"].mean(),
                             median_absdiff=both[f"{m}_absdiff_{k}"].median()))
    for m in methods:
        summ.append(dict(method=m, feature="matched_gt_objects", n_common=int(df[f"{m}_obj"].notna().sum()),
                         mean_absdiff=np.nan, median_absdiff=np.nan))
    summ.append(dict(method="all", feature="gt_objects", n_common=len(df), mean_absdiff=np.nan, median_absdiff=np.nan))
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(ROOT, "boundary_summary.csv"), index=False, na_rep="NA")
    print(S.round(3).to_string(index=False))


def tra(methods):
    rows = []
    for m in methods:
        for s, f, sp, lab in frames():
            t = rd(os.path.join(DATA, f"{s}_GT", "TRA", f"man_track{f:03d}.tif")).astype(np.int32)
            L = labels(m, s, f)
            inter, at, ap = overlap_table(t, L)
            cand = sorted(((c, tid, p) for (tid, p), c in inter.items()), reverse=True)
            used_t, used_p, match = set(), set(), {}
            for c, tid, p in cand:
                if tid in used_t or p in used_p:
                    continue
                used_t.add(tid); used_p.add(p); match[tid] = (p, c)
            for tid in at:
                p, c = match.get(tid, (np.nan, 0))
                rows.append(dict(method=m, sequence=s, frame=f, split=sp, label=lab, track_id=int(tid),
                                 object_id=p, overlap_px=c, matched=int(tid in match)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "tra_matches.csv"), index=False, na_rep="NA")
    print(df.groupby(["method", "split", "sequence"]).agg(markers=("track_id", "size"), matched=("matched", "sum")))


if __name__ == "__main__":
    part, methods = sys.argv[1], sys.argv[2:]
    {"boundary": boundary, "tra": tra}[part](methods)
