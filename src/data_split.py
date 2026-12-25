"""Veri envanteri, zaman blokları ve bağımsızlık kontrolleri (Yönerge s.2).

Çıktılar:
    split.csv           her kare için sekans, kare, grup, tampon ve anotasyon bilgisi
    inventory.csv       boyut, veri tipi ve yoğunluk aralığı
    gt_coverage.csv     GT/SEG karelerinde TRA işaretlerinin GT ile kapsanma oranı
    track_overlap.csv   bloklar arasında ortak TRA iz kimlikleri
    vize_overlap.csv    vizede kullanılan karelerin final bloklarındaki yeri
"""
import os
import cv2
import numpy as np
import pandas as pd

STUDENT_NUMBER = "244329048"
SEED = int(STUDENT_NUMBER[-5:]) + 2026  # 31074
SEQUENCES = ("01", "02")
CLASS_OF = {"01": 0, "02": 1}


def group_of(frame):
    if frame <= 16:
        return "test"
    if 22 <= frame <= 37:
        return "val"
    if frame >= 43:
        return "dev"
    return "buffer"


def paths(root, seq, frame):
    return dict(
        raw=os.path.join(root, seq, f"t{frame:03d}.tif"),
        st=os.path.join(root, f"{seq}_ST", "SEG", f"man_seg{frame:03d}.tif"),
        gt=os.path.join(root, f"{seq}_GT", "SEG", f"man_seg{frame:03d}.tif"),
        tra=os.path.join(root, f"{seq}_GT", "TRA", f"man_track{frame:03d}.tif"),
    )


def read(path):
    return cv2.imread(path, cv2.IMREAD_UNCHANGED)


def build_split(root):
    rows, inv = [], []
    for seq in SEQUENCES:
        frames = sorted(int(f[1:4]) for f in os.listdir(os.path.join(root, seq)) if f.endswith(".tif"))
        for fr in frames:
            p = paths(root, seq, fr)
            g = group_of(fr)
            rows.append(dict(sequence=seq, frame=fr, label=CLASS_OF[seq], split=g,
                             buffer=int(g == "buffer"), raw=int(os.path.exists(p["raw"])),
                             st=int(os.path.exists(p["st"])), gt=int(os.path.exists(p["gt"])),
                             tra=int(os.path.exists(p["tra"])), seed=SEED))
            im = read(p["raw"])
            inv.append(dict(sequence=seq, frame=fr, height=im.shape[0], width=im.shape[1],
                            dtype=str(im.dtype), min=int(im.min()), max=int(im.max()),
                            mean=round(float(im.mean()), 4)))
    return pd.DataFrame(rows), pd.DataFrame(inv)


def gt_coverage(root, split):
    """Her GT/SEG karesinde TRA işaretlerinin kaçının bir GT nesnesiyle örtüştüğü."""
    out = []
    for _, r in split[split["gt"] == 1].iterrows():
        p = paths(root, r["sequence"], r["frame"])
        gt, tra = read(p["gt"]), read(p["tra"])
        tra_ids = [i for i in np.unique(tra) if i > 0]
        covered = sum(1 for i in tra_ids if (gt[tra == i] > 0).any())
        gt_ids = [i for i in np.unique(gt) if i > 0]
        gt_without_tra = sum(1 for i in gt_ids if not (tra[gt == i] > 0).any())
        out.append(dict(sequence=r["sequence"], frame=r["frame"], split=r["split"], tra_objects=len(tra_ids),
                        gt_objects=len(gt_ids), tra_covered_by_gt=covered,
                        coverage=round(covered / len(tra_ids), 4) if tra_ids else np.nan,
                        gt_objects_without_tra=gt_without_tra,
                        full_coverage=int(covered == len(tra_ids))))
    return pd.DataFrame(out)


def track_overlap(root, split):
    ids = {}
    for _, r in split[split["split"] != "buffer"].iterrows():
        tra = read(paths(root, r["sequence"], r["frame"])["tra"])
        ids.setdefault((r["sequence"], r["split"]), set()).update(int(i) for i in np.unique(tra) if i > 0)
    out = []
    for seq in SEQUENCES:
        for a, b in [("dev", "val"), ("dev", "test"), ("val", "test")]:
            A, B = ids[(seq, a)], ids[(seq, b)]
            inter = A & B
            out.append(dict(sequence=seq, block_a=a, block_b=b, tracks_a=len(A), tracks_b=len(B),
                            shared_tracks=len(inter),
                            shared_pct_of_b=round(100 * len(inter) / len(B), 1) if B else np.nan))
    return pd.DataFrame(out)


def vize_overlap(vize_csv, split):
    v = pd.read_csv(vize_csv, dtype={"sequence": str})
    m = v.merge(split[["sequence", "frame", "split"]], on=["sequence", "frame"], how="left")
    return m.rename(columns={"group": "vize_group", "split": "final_split"})[
        ["sequence", "frame", "vize_group", "final_split"]]


if __name__ == "__main__":
    root = "data/Fluo-N2DH-GOWT1"
    split, inv = build_split(root)
    split.to_csv("split.csv", index=False)
    inv.to_csv("inventory.csv", index=False)
    gt_coverage(root, split).to_csv("gt_coverage.csv", index=False)
    track_overlap(root, split).to_csv("track_overlap.csv", index=False)
    vize_overlap("vize_selected_frames.csv", split).to_csv("vize_overlap.csv", index=False)
