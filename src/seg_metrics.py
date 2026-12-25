"""Kare bazlı segmentasyon, sayım ve süre ölçütleri (A ve B için aynı kod).

Referans türleri:
  ST_full     : ST/SEG ile tam kare piksel ölçütleri (tüm 164 kare).
  GT_full     : GT/SEG ile tam kare ölçütler; yalnızca GT kapsamı tam olan karelerde
                (gt_coverage.csv, full_coverage=1). Diğer karelerde NA.
  GT_object   : GT kapsamına sınırlı ölçüt. Her GT çekirdeği g için değerlendirme
                bölgesi g ile g'ye değen tahmin nesnelerinin birleşimidir.
                TP=|g∩P|, FN=|g−P|, FP=|g'ye değen tahmin nesneleri − g|.
                Etiketlenmemiş bölgeler arka plan sayılmaz.
  TRA         : sayım hatası e = tahmin − TRA'daki benzersiz pozitif kimlik sayısı.
Tanımsız oranlar NA olarak yazılır.
"""
import csv, os, sys
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "Fluo-N2DH-GOWT1")


def rd(p):
    return cv2.imread(p, cv2.IMREAD_UNCHANGED)


def ratios(tp, fp, fn):
    def r(a, b):
        return a / b if b > 0 else "NA"
    return dict(dice=r(2 * tp, 2 * tp + fp + fn), iou=r(tp, tp + fp + fn),
                precision=r(tp, tp + fp), recall=r(tp, tp + fn))


def pix(pred, ref):
    tp = int(np.logical_and(pred, ref).sum()); fp = int(np.logical_and(pred, ~ref).sum())
    fn = int(np.logical_and(~pred, ref).sum())
    return tp, fp, fn


def gt_object(lab, gt):
    tp = fp = fn = 0
    for g in np.unique(gt[gt > 0]):
        gm = gt == g
        hit = np.unique(lab[gm]); hit = hit[hit > 0]
        pm = np.isin(lab, hit) if len(hit) else np.zeros_like(gm)
        tp += int((gm & pm).sum()); fn += int((gm & ~pm).sum()); fp += int((pm & ~gm).sum())
    return tp, fp, fn


def evaluate(method, stage="post"):
    cov = {(r["sequence"], int(r["frame"])): r for r in csv.DictReader(open(os.path.join(ROOT, "gt_coverage.csv")))}
    tim = {(r["sequence"], int(r["frame"])): r for r in csv.DictReader(open(os.path.join(ROOT, f"timing_{method}.csv")))}
    rows = []
    for (s, f), t in tim.items():
        mask = rd(os.path.join(ROOT, "masks", method, stage, s, f"t{f:03d}.png")) > 0
        lab = rd(os.path.join(ROOT, "labels", method, s, f"t{f:03d}.png")).astype(np.int32)
        st = rd(os.path.join(DATA, f"{s}_ST", "SEG", f"man_seg{f:03d}.tif")) > 0
        tra = rd(os.path.join(DATA, f"{s}_GT", "TRA", f"man_track{f:03d}.tif"))
        n_ref = int(len(np.unique(tra[tra > 0])))
        n_pred = int(lab.max()) if stage == "post" else int(cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1)
        row = dict(method=method, stage=stage, sequence=s, frame=f, split=t["split"])
        for k, v in ratios(*pix(mask, st)).items():
            row[f"st_{k}"] = v
        gp = os.path.join(DATA, f"{s}_GT", "SEG", f"man_seg{f:03d}.tif")
        if os.path.exists(gp):
            gt = rd(gp)
            row["gt_objects"] = int(len(np.unique(gt[gt > 0])))
            full = cov.get((s, f), {}).get("full_coverage") == "1"
            fr = ratios(*pix(mask, gt > 0)) if full else {k: "NA" for k in ("dice", "iou", "precision", "recall")}
            for k, v in fr.items():
                row[f"gtfull_{k}"] = v
            ob = ratios(*gt_object(lab if stage == "post" else
                                   cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1], gt))
            for k, v in ob.items():
                row[f"gtobj_{k}"] = v
        else:
            row["gt_objects"] = 0
            for p in ("gtfull", "gtobj"):
                for k in ("dice", "iou", "precision", "recall"):
                    row[f"{p}_{k}"] = "NA"
        row.update(count_pred=n_pred, count_tra=n_ref, count_error=n_pred - n_ref,
                   ms_per_frame=float(t["ms_per_frame"]))
        rows.append(row)
    return rows


if __name__ == "__main__":
    m = sys.argv[1]
    rows = evaluate(m, "post") + evaluate(m, "pre")
    with open(os.path.join(ROOT, f"segmentation_{m}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "satır")
