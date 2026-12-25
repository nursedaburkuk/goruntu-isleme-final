"""Öznitelik seçimi ve D01–D16 (bir yöntem için): python3 src/classify.py <A|B>

Girdi : cells_<M>_raw.csv (ve D07 kontrolü için cells_<M>_minmax.csv, cells_<M>_clahe.csv)
Çıktı : selection_<M>.csv, frames_<M>.csv, predictions_<M>.csv,
        stats_<M>.csv (sınıf istatistikleri), metrics_val_<M>.csv
Test metrikleri bu betikte HESAPLANMAZ (evaluate_test.py; commit 1'den sonra).
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from features import INTENSITY, SHAPE, TEXTURE, FEATURES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS = 1e-12
N15 = ["n15_" + k for k in TEXTURE]
SUMMARIES = ("mean", "std", "median")


# ---------------------------------------------------------------- temizleme ve ölçek
class Prep:
    """Geliştirmede: sonsuz->NA, tamamen eksik/sabit sütun işareti, medyanla doldurma, z puanı."""
    def __init__(self, dev, cols):
        X = dev[cols].replace([np.inf, -np.inf], np.nan).astype(float)
        self.all_missing = [c for c in cols if X[c].isna().all()]
        self.constant = [c for c in cols if c not in self.all_missing and X[c].nunique(dropna=True) <= 1]
        self.cols = [c for c in cols if c not in self.all_missing + self.constant]
        self.median = X[self.cols].median()
        Xi = X[self.cols].fillna(self.median)
        self.n_imputed = X[self.cols].isna().sum()
        self.mu = Xi.mean(); self.sd = Xi.std(ddof=0)

    def impute(self, df, cols=None):
        cols = cols or self.cols
        return df[cols].replace([np.inf, -np.inf], np.nan).astype(float).fillna(self.median[cols])

    def z(self, df, cols=None):
        cols = cols or self.cols
        return (self.impute(df, cols) - self.mu[cols]) / self.sd[cols]


def fisher_cohen(X, y):
    out = []
    for c in X.columns:
        a, b = X.loc[y == 0, c], X.loc[y == 1, c]
        m0, m1, s0, s1 = a.mean(), b.mean(), a.std(ddof=1), b.std(ddof=1)
        n0, n1 = len(a), len(b)
        sp = np.sqrt(((n0 - 1) * s0 ** 2 + (n1 - 1) * s1 ** 2) / (n0 + n1 - 2))
        out.append(dict(feature=c, mu0=m0, mu1=m1, s0=s0, s1=s1, n0=n0, n1=n1,
                        fisher=(m1 - m0) ** 2 / (s1 ** 2 + s0 ** 2 + EPS),
                        cohen_d=(m1 - m0) / sp if sp > 0 else np.nan))
    return pd.DataFrame(out).sort_values("fisher", ascending=False, kind="mergesort").reset_index(drop=True)


def select(X, scores, k=10, thr=0.90):
    order = list(scores.feature)
    rho = X[order].corr(method="spearman").abs()
    chosen, deferred = [], []
    for f in order:
        if len(chosen) == k:
            break
        if any(rho.loc[f, c] >= thr for c in chosen):
            deferred.append(f)
        else:
            chosen.append(f)
    readded = []
    for f in deferred:
        if len(chosen) == k:
            break
        chosen.append(f); readded.append(f)
    return chosen, deferred, readded


# ---------------------------------------------------------------- sınıflandırıcılar
class Centroid:
    def fit(self, Z, y):
        self.c0 = Z[y == 0].mean().values; self.c1 = Z[y == 1].mean().values
        return self

    def predict(self, Z):
        d0 = np.sqrt(((Z.values - self.c0) ** 2).sum(1)); d1 = np.sqrt(((Z.values - self.c1) ** 2).sum(1))
        return (d1 < d0).astype(int), d0, d1  # eşitlikte sınıf 0


class Threshold:
    def fit(self, x, y):
        m0, m1 = x[y == 0].mean(), x[y == 1].mean()
        self.t = (m0 + m1) / 2; self.high = int(m1 > m0)
        return self

    def predict(self, x):
        p = np.where(x > self.t, self.high, 1 - self.high)
        p[x == self.t] = 0
        return p.astype(int)


def vote(df, frame_keys):
    """df: çekirdek tahminleri (pred, d0, d1). frame_keys: split.csv'den kare listesi."""
    rows = []
    g = {k: v for k, v in df.groupby(["split", "sequence", "frame"])}
    for split, s, f, lab in frame_keys:
        v = g.get((split, s, f))
        if v is None or len(v) == 0:
            rows.append(dict(split=split, sequence=s, frame=f, label=lab, n0=0, n1=0, mean_d0=np.nan,
                             mean_d1=np.nan, pred="karar yok", reason="geçerli çekirdek yok"))
            continue
        n1 = int(v.pred.sum()); n0 = len(v) - n1
        md0, md1 = v.d0.mean(), v.d1.mean()
        if n0 != n1:
            p, why = int(n1 > n0), f"sınıf {int(n1 > n0)} çoğunlukta"
        elif md0 != md1:
            p = int(md1 < md0); why = f"eşit oy; sınıf {p} merkezine ortalama uzaklık küçük"
        else:
            p, why = 0, "ikinci eşitlikte sınıf 0"
        rows.append(dict(split=split, sequence=s, frame=f, label=lab, n0=n0, n1=n1, mean_d0=md0,
                         mean_d1=md1, pred=p, reason=why))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- metrikler
def metrics(y, p):
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=object)
    cm = {(t, q): int(((y == t) & (p == q)).sum()) for t in (0, 1) for q in (0, 1, "karar yok")}
    n = len(y); acc = (cm[0, 0] + cm[1, 1]) / n if n else np.nan
    r1 = cm[1, 1] / (y == 1).sum() if (y == 1).sum() else np.nan
    r0 = cm[0, 0] / (y == 0).sum() if (y == 0).sum() else np.nan
    pp = cm[0, 1] + cm[1, 1]
    prec = cm[1, 1] / pp if pp else np.nan
    f1 = 2 * prec * r1 / (prec + r1) if pp and (prec + r1) > 0 else np.nan
    decided = (cm[0, 0] + cm[0, 1] + cm[1, 0] + cm[1, 1]) / n if n else np.nan
    return dict(n=n, n0=int((y == 0).sum()), n1=int((y == 1).sum()), accuracy=acc,
                balanced_accuracy=np.nanmean([r0, r1]) if not (np.isnan(r0) or np.isnan(r1)) else np.nan,
                precision=prec, recall=r1, specificity=r0, f1=f1, decided_rate=decided,
                tn=cm[0, 0], fp=cm[0, 1], nd0=cm[0, "karar yok"], fn=cm[1, 0], tp=cm[1, 1], nd1=cm[1, "karar yok"])


# ---------------------------------------------------------------- ana akış
def frame_table(cells, frame_keys):
    rows = []
    g = {k: v for k, v in cells.groupby(["split", "sequence", "frame"])}
    for split, s, f, lab in frame_keys:
        v = g.get((split, s, f))
        r = dict(split=split, sequence=s, frame=f, label=lab, n_valid=0 if v is None else len(v))
        for c in FEATURES:
            x = v[c].replace([np.inf, -np.inf], np.nan).dropna().astype(float) if v is not None else pd.Series(dtype=float)
            r[c + "__mean"] = x.mean() if len(x) else np.nan
            r[c + "__std"] = x.std(ddof=0) if len(x) else np.nan
            r[c + "__median"] = x.median() if len(x) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def nucleus_experiment(name, dev, ev, cols, out, unit_note=None):
    prep = Prep(dev, cols)
    Zd, Ze = prep.z(dev), prep.z(ev)
    clf = Centroid().fit(Zd, dev.label.values)
    p, d0, d1 = clf.predict(Ze)
    r = ev[["split", "sequence", "frame", "label", "object_id"]].copy()
    r["experiment"] = name; r["unit"] = "nucleus"; r["pred"] = p; r["d0"] = d0; r["d1"] = d1
    r["features"] = ";".join(prep.cols)
    out.append(r)
    return r, prep


def run(method):
    cfg = json.load(open(os.path.join(ROOT, "config.json")))
    split = pd.read_csv(os.path.join(ROOT, "split.csv"), dtype={"sequence": str})
    split = split[split.split != "buffer"]
    frame_keys = [(r.split, r.sequence, r.frame, r.label) for r in split.itertuples()]
    eval_keys = [k for k in frame_keys if k[0] in ("val", "test")]
    cells = pd.read_csv(os.path.join(ROOT, f"cells_{method}_raw.csv"), dtype={"sequence": str}, na_values="NA")
    cells = cells[cells.valid == 1].reset_index(drop=True)
    dev = cells[cells.split == "dev"].reset_index(drop=True)
    ev = cells[cells.split.isin(["val", "test"])].reset_index(drop=True)
    preds, sel_rows, stat_rows = [], [], []

    # sınıf istatistikleri (geliştirme)
    for c in FEATURES + N15:
        for lab in (0, 1):
            x = dev.loc[dev.label == lab, c].replace([np.inf, -np.inf], np.nan).dropna()
            stat_rows.append(dict(method=method, level="nucleus", feature=c, label=lab, n_valid=len(x),
                                  mean=x.mean(), std=x.std(ddof=0), median=x.median()))

    # seçim (çekirdek, 24)
    prep24 = Prep(dev, FEATURES)
    Xd = prep24.impute(dev)
    sc = fisher_cohen(Xd, dev.label)
    chosen, deferred, readded = select(Xd, sc, 10)
    for i, r in sc.iterrows():
        sel_rows.append(dict(method=method, level="nucleus", rank=i + 1, feature=r.feature, fisher=r.fisher,
                             cohen_d=r.cohen_d, mu0=r.mu0, mu1=r.mu1, s0=r.s0, s1=r.s1, n0=r.n0, n1=r.n1,
                             deferred=int(r.feature in deferred), readded=int(r.feature in readded),
                             selected_rank=chosen.index(r.feature) + 1 if r.feature in chosen else np.nan,
                             top10=int(r.feature in chosen[:10]), top5=int(r.feature in chosen[:5]),
                             top3=int(r.feature in chosen[:3]), top1=int(r.feature in chosen[:1])))
    groups = {"D01": INTENSITY, "D02": SHAPE, "D03": TEXTURE, "D04": INTENSITY + SHAPE,
              "D05": INTENSITY + TEXTURE, "D06": SHAPE + TEXTURE, "D07": FEATURES,
              "D08": chosen[:10], "D09": chosen[:5], "D10": chosen[:3]}
    nuc = {}
    for name, cols in groups.items():
        nuc[name], _ = nucleus_experiment(name, dev, ev, cols, preds)

    # D11: tek eşik
    top1 = sc.feature.iloc[0]
    xd = prep24.impute(dev, [top1])[top1].values; xe = prep24.impute(ev, [top1])[top1].values
    th = Threshold().fit(xd, dev.label.values)
    r = ev[["split", "sequence", "frame", "label", "object_id"]].copy()
    r["experiment"] = "D11"; r["unit"] = "nucleus"; r["pred"] = th.predict(xe); r["d0"] = np.nan; r["d1"] = np.nan
    r["features"] = top1; r["threshold"] = th.t; r["high_class"] = th.high
    preds.append(r)

    # D15: şekil + çekirdek içi normalize doku
    n15_const = int(cells[cells.split == "dev"].n15_constant.sum()), int(ev.n15_constant.sum())
    nuc["D15"], prep15 = nucleus_experiment("D15", dev, ev, SHAPE + N15, preds)

    # D12: D08–D10 kare oyları, doğrulamada seçim
    votes = {}
    for name in ("D08", "D09", "D10"):
        votes[name] = vote(nuc[name], eval_keys)
    val_ba = {name: metrics(v[v.split == "val"].label, v[v.split == "val"].pred)["balanced_accuracy"] for name, v in votes.items()}
    size = {"D08": 10, "D09": 5, "D10": 3}
    best = sorted(val_ba, key=lambda k: (-val_ba[k], size[k]))[0]
    d12 = votes[best].copy(); d12["experiment"] = "D12"; d12["unit"] = "frame"; d12["source"] = best
    d12["features"] = ";".join(groups[best])
    preds.append(d12)
    d16 = vote(nuc["D15"], eval_keys); d16["experiment"] = "D16"; d16["unit"] = "frame"; d16["source"] = "D15"
    preds.append(d16)

    # D13–D14: kare düzeyi
    ft = frame_table(cells, frame_keys)
    ft.insert(0, "method", method)
    ft.to_csv(os.path.join(ROOT, f"frames_{method}.csv"), index=False, na_rep="NA")
    fcols = [c + "__" + s for c in FEATURES for s in SUMMARIES]
    fd = ft[(ft.split == "dev") & (ft.n_valid > 0)].reset_index(drop=True)
    fe_all = ft[ft.split.isin(["val", "test"])].reset_index(drop=True)
    fe = fe_all[fe_all.n_valid > 0].reset_index(drop=True)
    fprep = Prep(fd, fcols)
    fX = fprep.impute(fd)
    fsc = fisher_cohen(fX, fd.label)
    fchosen, fdef, fre = select(fX, fsc, 10)
    for i, r in fsc.iterrows():
        sel_rows.append(dict(method=method, level="frame", rank=i + 1, feature=r.feature, fisher=r.fisher,
                             cohen_d=r.cohen_d, mu0=r.mu0, mu1=r.mu1, s0=r.s0, s1=r.s1, n0=r.n0, n1=r.n1,
                             deferred=int(r.feature in fdef), readded=int(r.feature in fre),
                             selected_rank=fchosen.index(r.feature) + 1 if r.feature in fchosen else np.nan,
                             top10=int(r.feature in fchosen[:10]), top5=int(r.feature in fchosen[:5]),
                             top3=int(r.feature in fchosen[:3]), top1=int(r.feature in fchosen[:1])))
    for c in fcols:
        for lab in (0, 1):
            x = fd.loc[fd.label == lab, c].dropna()
            stat_rows.append(dict(method=method, level="frame", feature=c, label=lab, n_valid=len(x),
                                  mean=x.mean(), std=x.std(ddof=0), median=x.median()))
    for name, cols in (("D13", fcols), ("D14", fchosen[:10])):
        p_ = Prep(fd, cols)
        clf = Centroid().fit(p_.z(fd), fd.label.values)
        p, d0, d1 = clf.predict(p_.z(fe))
        r = fe[["split", "sequence", "frame", "label"]].copy()
        r["pred"] = p; r["d0"] = d0; r["d1"] = d1
        miss = fe_all[fe_all.n_valid == 0][["split", "sequence", "frame", "label"]].copy()
        miss["pred"] = "karar yok"; miss["reason"] = "geçerli çekirdek yok"
        r = pd.concat([r, miss]).sort_values(["split", "sequence", "frame"])
        r["experiment"] = name; r["unit"] = "frame"; r["features"] = ";".join(p_.cols)
        preds.append(r)

    P = pd.concat(preds, ignore_index=True)
    P.insert(0, "method", method)
    P["pred"] = P["pred"].astype(str)
    P.to_csv(os.path.join(ROOT, f"predictions_{method}.csv"), index=False, na_rep="NA")
    pd.DataFrame(sel_rows).to_csv(os.path.join(ROOT, f"selection_{method}.csv"), index=False, na_rep="NA")
    pd.DataFrame(stat_rows).to_csv(os.path.join(ROOT, f"stats_{method}.csv"), index=False, na_rep="NA")

    # doğrulama metrikleri
    mrows = []
    for e, g in P[P.split == "val"].groupby("experiment"):
        pr = g.pred.map(lambda v: v if v == "karar yok" else int(v))
        mrows.append(dict(method=method, experiment=e, split="val", unit=g.unit.iloc[0], **metrics(g.label, pr)))
    M = pd.DataFrame(mrows)
    M.to_csv(os.path.join(ROOT, f"metrics_val_{method}.csv"), index=False, na_rep="NA")
    info = dict(method=method, dev_nuclei={int(k): int(v) for k, v in dev.label.value_counts().items()},
                eval_nuclei={sp: {int(k): int(v) for k, v in g.label.value_counts().items()} for sp, g in ev.groupby("split")},
                nucleus_top=chosen, nucleus_deferred=deferred, nucleus_readded=readded,
                frame_top=fchosen, frame_deferred=fdef, frame_readded=fre,
                d12_val_ba=val_ba, d12_choice=best, d11_feature=top1, d11_threshold=float(th.t), d11_high=th.high,
                d15_constant_dev_eval=n15_const, excluded_nucleus=prep24.all_missing + prep24.constant,
                excluded_frame=fprep.all_missing + fprep.constant)
    json.dump(info, open(os.path.join(ROOT, f"classify_info_{method}.json"), "w"), indent=2, default=str)
    print(json.dumps(info, indent=1, default=str)[:2500])
    print(M[["experiment", "n", "accuracy", "balanced_accuracy", "f1", "decided_rate"]].round(3).to_string(index=False))


def preprocessing_control(method):
    """D07'yi minmax ve clahe sürümleriyle yeniden çalıştırır (maskeler sabit)."""
    split = pd.read_csv(os.path.join(ROOT, "split.csv"), dtype={"sequence": str})
    out = []
    for v in ("minmax", "clahe"):
        c = pd.read_csv(os.path.join(ROOT, f"cells_{method}_{v}.csv"), dtype={"sequence": str}, na_values="NA")
        c = c[c.valid == 1].reset_index(drop=True)
        dev, ev = c[c.split == "dev"].reset_index(drop=True), c[c.split.isin(["val", "test"])].reset_index(drop=True)
        r, _ = nucleus_experiment("D07_" + v, dev, ev, FEATURES, out)
    P = pd.concat(out, ignore_index=True); P.insert(0, "method", method)
    P.to_csv(os.path.join(ROOT, f"predictions_preproc_{method}.csv"), index=False, na_rep="NA")
    for e, g in P[P.split == "val"].groupby("experiment"):
        print(e, {k: round(v, 3) if isinstance(v, float) else v for k, v in metrics(g.label, g.pred).items()})


if __name__ == "__main__":
    run(sys.argv[1])
    preprocessing_control(sys.argv[1])
