"""Bonus deneyleri (commit 1 sonrası): python3 src/bonus.py
B2: Test GT çekirdeklerinden A ve B'nin ikisinin de IoU>=0,50 ile eşlediği (ve iki yöntemde de geçerli
    tahmini olan) çekirdeklerde A-D07 ve B-D07 kararları karşılaştırılır.  -> bonus_b2.csv
B3: Kare düzeyi arka plan kontrolü. Arka plan = A ve B son işlem maskelerinin birleşiminin
    3 piksel yarıçaplı diskle (skimage disk(3)) genişletilmesinin tümleyeni. Girdiler: (1) tüm kare ortalama yoğunluğu,
    (2) arka plan 8 yoğunluk ölçüsü, (3) çekirdek ortalama yoğunluklarının kare ortalaması (yöntem bazında).
    En yakın merkez; geliştirmede ölçek/merkez; doğrulama ve test.  -> bonus_b3.csv, bonus_b3_frames.csv
B4: TRA eşlemesiyle test çekirdeklerinin iz kimlikleri; geliştirmede görülen izlerin oranı ve
    D07'nin tüm eşlenen / geliştirmede görülmeyen izlere ait test çekirdeklerindeki doğruluğu. -> bonus_b4.csv
"""
import json, os, sys
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from classify import Prep, Centroid, metrics
from features import intensity_features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "Fluo-N2DH-GOWT1")
CFG = json.load(open(os.path.join(ROOT, "config.json")))
LO, HI = CFG["intensity_range"]["lo"], CFG["intensity_range"]["hi"]
P = pd.read_csv(os.path.join(ROOT, "predictions.csv"), dtype={"sequence": str, "pred": str})


def d07(m):
    x = P[(P.method == m) & (P.experiment == "D07")].copy()
    x["object_id"] = x.object_id.astype(int); x["pred"] = x.pred.astype(int)
    return x.set_index(["split", "sequence", "frame", "object_id"])


def b2():
    bm = pd.read_csv(os.path.join(ROOT, "boundary_matches.csv"), dtype={"sequence": str}, na_values="NA")
    bm = bm[(bm.split == "test")].dropna(subset=["A_obj", "B_obj"])
    pa, pb = d07("A"), d07("B")
    rows = []
    for r in bm.itertuples():
        ka = ("test", r.sequence, r.frame, int(r.A_obj)); kb = ("test", r.sequence, r.frame, int(r.B_obj))
        if ka in pa.index and kb in pb.index:
            a, b = int(pa.loc[ka, "pred"]), int(pb.loc[kb, "pred"])
            rows.append(dict(sequence=r.sequence, frame=r.frame, gt_id=r.gt_id, label=r.label, A_pred=a, B_pred=b,
                             A_correct=int(a == r.label), B_correct=int(b == r.label), A_iou=r.A_iou, B_iou=r.B_iou))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "bonus_b2.csv"), index=False)
    s = dict(n_common=len(df), n0=int((df.label == 0).sum()), n1=int((df.label == 1).sum()),
             both_correct=int((df.A_correct & df.B_correct).sum()),
             only_A=int((df.A_correct & ~df.B_correct.astype(bool)).sum()),
             only_B=int((~df.A_correct.astype(bool) & df.B_correct).sum()),
             both_wrong=int(((1 - df.A_correct) & (1 - df.B_correct)).sum()),
             A_accuracy=df.A_correct.mean(), B_accuracy=df.B_correct.mean())
    print("B2", s)
    return s


def b3():
    split = pd.read_csv(os.path.join(ROOT, "split.csv"), dtype={"sequence": str})
    split = split[split.split != "buffer"]
    fr = pd.read_csv(os.path.join(ROOT, "frames.csv"), dtype={"sequence": str}, na_values="NA")
    from skimage.morphology import disk
    k = disk(3).astype(np.uint8)
    rows = []
    for r in split.itertuples():
        s, f = r.sequence, r.frame
        raw = cv2.imread(os.path.join(DATA, s, f"t{f:03d}.tif"), cv2.IMREAD_GRAYSCALE)
        u = np.zeros(raw.shape, np.uint8)
        for m in "AB":
            u |= (cv2.imread(os.path.join(ROOT, "masks", m, "post", s, f"t{f:03d}.png"), 0) > 0).astype(np.uint8)
        bg = cv2.dilate(u, k, iterations=1) == 0
        e = dict(split=r.split, sequence=s, frame=f, label=r.label, frame_mean=float(raw.mean()),
                 bg_fraction=float(bg.mean()))
        e.update({"bg_" + kk: v for kk, v in intensity_features(raw[bg], LO, HI).items()})
        for m in "AB":
            x = fr[(fr.method == m) & (fr.sequence == s) & (fr.frame == f)]
            e[f"nucmean_{m}"] = float(x["int_mean__mean"].iloc[0]) if len(x) else np.nan
        rows.append(e)
    F = pd.DataFrame(rows)
    F.to_csv(os.path.join(ROOT, "bonus_b3_frames.csv"), index=False, na_rep="NA")
    bgc = [c for c in F.columns if c.startswith("bg_int")]
    inputs = {"frame_mean": ["frame_mean"], "background_8": bgc, "nucleus_mean_A": ["nucmean_A"],
              "nucleus_mean_B": ["nucmean_B"]}
    out = []
    dev = F[F.split == "dev"]
    for name, cols in inputs.items():
        d = dev.dropna(subset=cols)
        pr = Prep(d, cols)
        clf = Centroid().fit(pr.z(d), d.label.values)
        for sp in ("val", "test"):
            ev = F[F.split == sp]
            p, _, _ = clf.predict(pr.z(ev))
            out.append(dict(input=name, split=sp, n_features=len(pr.cols), **metrics(ev.label, p)))
    M = pd.read_csv(os.path.join(ROOT, "metrics.csv"))
    for m in "AB":
        for sp in ("val", "test"):
            r = M[(M.method == m) & (M.experiment == "D13") & (M.split == sp)].iloc[0].to_dict()
            out.append(dict(input=f"D13_{m}", split=sp, n_features=72,
                            **{kk: r[kk] for kk in ("n", "n0", "n1", "accuracy", "balanced_accuracy", "precision",
                                                    "recall", "specificity", "f1", "decided_rate", "tn", "fp", "nd0", "fn", "tp", "nd1")}))
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(ROOT, "bonus_b3.csv"), index=False, na_rep="NA")
    print(O[["input", "split", "n_features", "accuracy", "balanced_accuracy"]].round(3).to_string(index=False))
    print(F.groupby(["split", "sequence"])[["frame_mean", "bg_int_mean", "bg_int_std"]].mean().round(2))


def b4():
    tm = pd.read_csv(os.path.join(ROOT, "tra_matches.csv"), dtype={"sequence": str}, na_values="NA")
    out = []
    for m in "AB":
        t = tm[tm.method == m]
        pred = d07(m)
        for s in ("01", "02"):
            dev_tracks = set(t[(t.split == "dev") & (t.sequence == s)].track_id)
            for sp in ("val", "test"):
                x = t[(t.split == sp) & (t.sequence == s)]
                uniq = set(x.track_id)
                seen = uniq & dev_tracks
                mt = x[x.matched == 1].copy()
                mt["object_id"] = mt.object_id.astype(int)
                keys = [(sp, s, r.frame, r.object_id) for r in mt.itertuples()]
                ok = [k in pred.index for k in keys]
                mt = mt[ok]
                mt["pred"] = [int(pred.loc[k, "pred"]) for k, o in zip(keys, ok) if o]
                mt["correct"] = (mt.pred == mt.label).astype(int)
                unseen = mt[~mt.track_id.isin(dev_tracks)]
                out.append(dict(method=m, sequence=s, split=sp, tracks=len(uniq), tracks_seen_in_dev=len(seen),
                                pct_seen=100 * len(seen) / len(uniq) if uniq else np.nan,
                                matched_valid_nuclei=len(mt), D07_acc_all=mt.correct.mean() if len(mt) else np.nan,
                                nuclei_unseen_tracks=len(unseen),
                                D07_acc_unseen=unseen.correct.mean() if len(unseen) else np.nan))
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(ROOT, "bonus_b4.csv"), index=False, na_rep="NA")
    print(O.round(3).to_string(index=False))


if __name__ == "__main__":
    s = b2(); json.dump(s, open(os.path.join(ROOT, "bonus_b2_summary.json"), "w"), indent=2, default=float)
    b3(); b4()
