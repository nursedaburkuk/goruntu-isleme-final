"""Şekiller: python3 src/figures.py
figures/          : yalnızca grafik (ham görüntü içermez) -> depoya eklenir
figures_private/  : ham görüntü veya maske içeren şekiller -> özel teslim (depoya eklenmez)
"""
import json, os, sys
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "Fluo-N2DH-GOWT1")
PUB, PRI = os.path.join(ROOT, "figures"), os.path.join(ROOT, "figures_private")
os.makedirs(PUB, exist_ok=True); os.makedirs(PRI, exist_ok=True)
MC = {"A": "#257de0", "B": "#f47230"}
CC = {0: "#00b894", 1: "#6a4ce2"}
CN = {0: "01", 1: "02"}
TXT2 = "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.labelcolor": "#191919", "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.dpi": 180, "savefig.bbox": "tight"})


def rd(p):
    return cv2.imread(p, cv2.IMREAD_UNCHANGED)


def save(fig, folder, name):
    fig.savefig(os.path.join(folder, name)); plt.close(fig)


def training_curves():
    t = pd.read_csv(os.path.join(ROOT, "training.csv"))
    t = t[t.run == "final"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(t.epoch, t.train_loss, color=MC["A"], lw=2, marker="o", ms=4, label="Eğitim")
    ax[0].plot(t.epoch, t.val_loss, color=MC["B"], lw=2, marker="o", ms=4, label="Doğrulama")
    ax[0].set(xlabel="Epoch", ylabel="BCE + Dice kaybı", title="Kayıp"); ax[0].legend(frameon=False)
    ax[1].plot(t.epoch, t.train_dice, color=MC["A"], lw=2, marker="o", ms=4, label="Eğitim (ST yamaları)")
    ax[1].plot(t.epoch, t.val_dice, color=MC["B"], lw=2, marker="o", ms=4, label="Doğrulama ST Dice")
    b = t.loc[t.val_dice.idxmax()]
    ax[1].scatter([b.epoch], [b.val_dice], s=80, facecolors="none", edgecolors="#191919", zorder=5)
    ax[1].annotate(f"en iyi: epoch {int(b.epoch)}, {b.val_dice:.4f}", (b.epoch, b.val_dice),
                   xytext=(6, -16), textcoords="offset points", color="#191919")
    ax[1].set(xlabel="Epoch", ylabel="Dice", title="Dice"); ax[1].legend(frameon=False, loc="lower right")
    save(fig, PUB, "f01_unet_egitim_egrileri.png")


def counts_per_frame():
    s = pd.read_csv(os.path.join(ROOT, "segmentation.csv"), dtype={"sequence": str}, na_values="NA")
    s = s[s.stage == "post"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for i, q in enumerate(["01", "02"]):
        x = s[s.sequence == q]
        ref = x[x.method == "A"].sort_values("frame")
        for k, (a0, a1) in enumerate(((0, 16), (22, 37), (43, 91))):
            seg = ref[(ref.frame >= a0) & (ref.frame <= a1)]
            ax[i].plot(seg.frame, seg.count_tra, color="#191919", lw=2, label="TRA (gerçek)" if k == 0 else None)
        for m in "AB":
            y = x[x.method == m].sort_values("frame")
            ax[i].plot(y.frame, y.count_pred, color=MC[m], lw=1.6, marker="o", ms=3, ls="", label=f"Yöntem {m}")
        for a, b_ in ((17, 21), (38, 42)):
            ax[i].axvspan(a - .5, b_ + .5, color="#f2f2f2", zorder=0)
        ax[i].set(title=f"Sekans {q}", xlabel="Kare (000–016 test, 022–037 doğrulama, 043–091 geliştirme)")
    ax[0].set_ylabel("Çekirdek sayısı"); ax[1].legend(frameon=False, loc="lower right")
    fig.text(0.5, -0.08, "Gri bantlar tampon kareleri gösterir (işlenmedi).", ha="center", color=TXT2)
    save(fig, PUB, "f02_kare_bazli_sayim.png")


def seg_summary():
    s = pd.read_csv(os.path.join(ROOT, "segmentation.csv"), dtype={"sequence": str}, na_values="NA")
    s = s[s.stage == "post"]
    g = s.groupby(["method", "split"]).agg(st_dice=("st_dice", "mean"), mae=("count_error", lambda e: e.abs().mean())).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    sp = ["dev", "val", "test"]; xs = np.arange(3); w = 0.36
    for j, (col, lab) in enumerate([("st_dice", "ST Dice (ortalama)"), ("mae", "Sayım MAE (TRA)")]):
        for k, m in enumerate("AB"):
            v = [g[(g.method == m) & (g.split == q)][col].iloc[0] for q in sp]
            bars = ax[j].bar(xs + (k - .5) * w, v, w - 0.03, color=MC[m], label=f"Yöntem {m}")
            for bx, bv in zip(bars, v):
                ax[j].text(bx.get_x() + bx.get_width() / 2, bv, f"{bv:.2f}", ha="center", va="bottom", fontsize=7, color="#191919")
        ax[j].set_xticks(xs, ["Geliştirme", "Doğrulama", "Test"]); ax[j].set_title(lab)
    ax[0].set_ylim(0.8, 1.0); ax[0].legend(frameon=False, loc="lower left")
    save(fig, PUB, "f03_segmentasyon_ozet.png")


def class_distributions():
    c = pd.read_csv(os.path.join(ROOT, "cells.csv"), dtype={"sequence": str}, na_values="NA")
    c = c[(c.valid == 1) & (c.split == "dev")]
    sel = pd.read_csv(os.path.join(ROOT, "selection.csv"))
    for m in "AB":
        top = sel[(sel.method == m) & (sel.level == "nucleus")].sort_values("rank").feature.tolist()
        x = c[c.method == m]
        show = top[:8]
        fig, ax = plt.subplots(2, 4, figsize=(11, 5))
        for a, f in zip(ax.ravel(), show):
            data = [x[x.label == k][f].replace([np.inf, -np.inf], np.nan).dropna() for k in (0, 1)]
            bp = a.boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
            for patch, k in zip(bp["boxes"], (0, 1)):
                patch.set_facecolor(CC[k]); patch.set_alpha(0.75); patch.set_edgecolor("#ffffff")
            for med in bp["medians"]:
                med.set_color("#191919")
            a.set_xticks([1, 2], ["01", "02"]); a.set_title(f, fontsize=8)
        fig.suptitle(f"Yöntem {m}: Fisher sırasına göre ilk 8 öznitelik (geliştirme, geçerli çekirdekler)")
        fig.tight_layout(); save(fig, PUB, f"f04_sinif_dagilimlari_{m}.png")
        # saçılım: ilk iki öznitelik
        f1, f2 = top[0], top[1]
        fig, a = plt.subplots(figsize=(4.6, 3.8))
        for k in (0, 1):
            y = x[x.label == k]
            a.scatter(y[f1], y[f2], s=10, color=CC[k], alpha=0.5, edgecolors="none", label=f"Sekans {CN[k]}")
        a.set(xlabel=f1, ylabel=f2, title=f"Yöntem {m}: en ayırt edici iki öznitelik")
        a.legend(frameon=False, markerscale=2)
        save(fig, PUB, f"f05_sacilim_{m}.png")
        # korelasyon ısı haritası (Spearman, geliştirme)
        r = x[FEATURES].replace([np.inf, -np.inf], np.nan).corr(method="spearman")
        fig, a = plt.subplots(figsize=(7, 6))
        im = a.imshow(r.values, cmap="RdBu_r", vmin=-1, vmax=1)
        a.set_xticks(range(24), FEATURES, rotation=90, fontsize=7); a.set_yticks(range(24), FEATURES, fontsize=7)
        a.grid(False); fig.colorbar(im, ax=a, fraction=0.04, label="Spearman ρ")
        a.set_title(f"Yöntem {m}: öznitelik korelasyonları (geliştirme)")
        save(fig, PUB, f"f06_korelasyon_{m}.png")
    # ilk 10 sıralaması: A ve B yan yana
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, m in zip(ax, "AB"):
        y = sel[(sel.method == m) & (sel.level == "nucleus")].sort_values("rank").head(10)[::-1]
        cols = [MC[m] if t else "#c8c8c8" for t in y.top10]
        a.barh(y.feature, y.fisher, color=cols, height=0.7)
        for yy, (v, d) in enumerate(zip(y.fisher, y.deferred)):
            a.text(v, yy, f" {v:.3f}" + (" (ertelendi)" if d else ""), va="center", fontsize=7, color="#191919")
        a.set(title=f"Yöntem {m}: Fisher skoru, ilk 10", xlabel="Fisher skoru")
    fig.text(0.5, -0.03, "Renkli çubuk: seçilen ilk 10 içinde; gri: Spearman |ρ| ≥ 0,90 nedeniyle ertelenip seçilmeyen.",
             ha="center", color=TXT2)
    fig.tight_layout(); save(fig, PUB, "f07_fisher_ilk10.png")


def class_axes():
    """Bir yoğunluk, bir şekil, bir doku özelliği: iki sınıf aynı eksende (histogram + kutu), A ve B."""
    c = pd.read_csv(os.path.join(ROOT, "cells.csv"), dtype={"sequence": str}, na_values="NA")
    c = c[(c.valid == 1) & (c.split == "dev")]
    feats = [("int_mean", "Ortalama yoğunluk (gri düzey)"), ("area", "Alan (piksel²)"), ("glcm_dissimilarity", "GLCM farklılık")]
    fig, ax = plt.subplots(4, 3, figsize=(11, 8), gridspec_kw={"height_ratios": [3, 1, 3, 1]})
    for i, m in enumerate("AB"):
        x = c[c.method == m]
        for j, (f, lab) in enumerate(feats):
            v = [x[x.label == k][f].dropna() for k in (0, 1)]
            lo, hi = np.percentile(pd.concat(v), [0.5, 99.5])
            bins = np.linspace(lo, hi, 40)
            a = ax[2 * i, j]
            for k in (0, 1):
                a.hist(v[k].clip(lo, hi), bins=bins, color=CC[k], alpha=0.55, label=f"Sekans {CN[k]}", density=True)
            a.set_title(f"Yöntem {m} · {lab}", fontsize=9); a.set_yticks([]); a.set_xlim(lo, hi)
            b = ax[2 * i + 1, j]
            bp = b.boxplot([v[0], v[1]], orientation="horizontal", widths=0.6, patch_artist=True, showfliers=True,
                           flierprops=dict(markersize=2, alpha=0.3))
            for patch, k in zip(bp["boxes"], (0, 1)):
                patch.set_facecolor(CC[k]); patch.set_alpha(0.75)
            for med in bp["medians"]:
                med.set_color("#191919")
            b.set_yticks([1, 2], ["01", "02"]); b.set_xlim(lo, hi)
    ax[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Geliştirme grubu, geçerli çekirdekler: iki sınıf aynı eksenlerde (histogram ve kutu grafiği)")
    fig.tight_layout(); save(fig, PUB, "f13_sinif_karsilastirma.png")


def experiments_summary():
    M = pd.read_csv(os.path.join(ROOT, "metrics.csv"))
    exps = [f"D{i:02d}" for i in range(1, 17)]
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    xs = np.arange(16); w = 0.38
    for a, sp, title in zip(ax, ["val", "test"], ["Doğrulama", "Test"]):
        for k, m in enumerate("AB"):
            v = [M[(M.method == m) & (M.experiment == e) & (M.split == sp)].balanced_accuracy.iloc[0] for e in exps]
            a.bar(xs + (k - .5) * w, v, w - 0.03, color=MC[m], label=f"Yöntem {m}")
        a.axhline(0.5, color="#999999", lw=1, ls="--")
        a.axvspan(10.5, 13.5, color="#f5f5f5", zorder=0); a.axvspan(14.5, 15.5, color="#f5f5f5", zorder=0)
        a.set(ylabel="Dengeli doğruluk", title=title, ylim=(0.4, 1.02))
    ax[1].set_xticks(xs, exps); ax[0].legend(frameon=False, ncol=2, loc="upper left")
    fig.text(0.5, -0.02, "Gri zemin: kare düzeyi deneyler (D12–D14, D16). Kesik çizgi: şans düzeyi 0,5.", ha="center", color=TXT2)
    save(fig, PUB, "f08_32_deney_ozeti.png")


def confusion():
    M = pd.read_csv(os.path.join(ROOT, "metrics.csv"))
    exps = ["D06", "D07", "D12", "D14", "D15", "D16"]
    fig, ax = plt.subplots(2, 6, figsize=(14, 5.8))
    for i, m in enumerate("AB"):
        for j, e in enumerate(exps):
            r = M[(M.method == m) & (M.experiment == e) & (M.split == "test")].iloc[0]
            cm = np.array([[r.tn, r.fp, r.nd0], [r.fn, r.tp, r.nd1]], dtype=float)
            show = cm if (r.nd0 + r.nd1) > 0 else cm[:, :2]
            a = ax[i, j]
            a.imshow(show / show.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for (yy, xx), v in np.ndenumerate(show):
                frac = v / show[yy].sum()
                a.text(xx, yy, f"{int(v)}", ha="center", va="center", color="#ffffff" if frac > 0.6 else "#191919", fontsize=10)
            a.set_xticks(range(show.shape[1]), ["01", "02", "karar yok"][:show.shape[1]], fontsize=8)
            a.set_yticks([0, 1], ["01", "02"], fontsize=8); a.grid(False)
            a.set_title(f"{m}-{e} (BA {r.balanced_accuracy:.3f})", fontsize=9)
            if j == 0:
                a.set_ylabel("Gerçek")
            if i == 1:
                a.set_xlabel("Tahmin")
    fig.suptitle("Test karışıklık matrisleri (satır: gerçek sınıf, sütun: tahmin)")
    fig.tight_layout(); save(fig, PUB, "f09_test_karisiklik_matrisleri.png")


def glcm_fig():
    g = pd.read_csv(os.path.join(ROOT, "glcm_experiment.csv"), dtype={"sequence": str})
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    labels = ["L16-d1", "L16-d2", "L32-d1", "L32-d2"]
    for a, (col, sd, t) in zip(ax, [("contrast_mean", "contrast_sd", "GLCM kontrast"), ("homogeneity_mean", "homogeneity_sd", "GLCM homojenlik")]):
        xs = np.arange(4); w = 0.2; k = 0
        for m in "AB":
            for q in ("01", "02"):
                y = g[(g.method == m) & (g.sequence == q)].sort_values(["L", "d"])
                a.bar(xs + (k - 1.5) * w, y[col], w - 0.02, yerr=y[sd], capsize=2,
                      color=MC[m], alpha=1.0 if q == "01" else 0.55, label=f"{m} · {q}", error_kw=dict(ecolor="#999999", lw=0.8))
                k += 1
        a.set_xticks(xs, labels); a.set_title(t)
    ax[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.text(0.5, -0.04, "Geliştirmeden seed 31074 ile seçilen 6 kare; hata çubukları standart sapma. Ana deneylerde L=32, d=1.",
             ha="center", color=TXT2)
    save(fig, PUB, "f10_glcm_deneyi.png")


def preprocessing_fig():
    M = pd.read_csv(os.path.join(ROOT, "metrics.csv"))
    fig, ax = plt.subplots(figsize=(6, 3))
    names = [("D07", "Ham"), ("D07_minmax", "Min–maks"), ("D07_clahe", "CLAHE")]
    xs = np.arange(3); w = 0.2; k = 0
    for m in "AB":
        for sp in ("val", "test"):
            v = [M[(M.method == m) & (M.experiment == e) & (M.split == sp)].balanced_accuracy.iloc[0] for e, _ in names]
            ax.bar(xs + (k - 1.5) * w, v, w - 0.02, color=MC[m], alpha=1.0 if sp == "val" else 0.55,
                   label=f"{m} · {'doğrulama' if sp == 'val' else 'test'}")
            k += 1
    ax.set_xticks(xs, [n for _, n in names]); ax.set_ylim(0.45, 0.7); ax.set_ylabel("Dengeli doğruluk")
    ax.set_title("D07 ön işleme kontrolü (maskeler sabit)"); ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, PUB, "f11_on_isleme_kontrolu.png")


def boundary_fig():
    b = pd.read_csv(os.path.join(ROOT, "boundary_summary.csv"))
    b = b[b.method.isin(["A", "B"]) & b.feature.isin(["area", "perimeter", "circularity", "int_mean", "glcm_contrast", "int_entropy"])]
    feats = ["area", "perimeter", "circularity", "int_mean", "glcm_contrast", "int_entropy"]
    fig, ax = plt.subplots(1, 6, figsize=(12, 2.6))
    for a, f in zip(ax, feats):
        v = [b[(b.method == m) & (b.feature == f)].median_absdiff.iloc[0] for m in "AB"]
        a.bar([0, 1], v, 0.6, color=[MC["A"], MC["B"]])
        for x, y in zip([0, 1], v):
            a.text(x, y, f"{y:.3g}", ha="center", va="bottom", fontsize=7)
        a.set_xticks([0, 1], ["A", "B"]); a.set_title(f, fontsize=8)
    fig.suptitle(f"GT ile eşleşen ortak çekirdeklerde |yöntem − GT| medyanı (n = {int(b.n_common.iloc[0])})")
    fig.tight_layout(); save(fig, PUB, "f12_sinir_hatasi.png")


# ------------------------------------------------------------------ görüntü içeren şekiller (özel)
def overlay(raw, mask, color):
    g = np.clip(raw.astype(np.float32) * 4, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, cnt, -1, color, 2)
    return rgb


def mask_comparison():
    """Her sekans için ham, referans (ST), A ve B son işlem öncesi / sonrası; aynı 512 x 512 kesit, aynı ölçek."""
    for s, f in (("01", 31), ("02", 30)):
        raw = cv2.imread(os.path.join(DATA, s, f"t{f:03d}.tif"), 0)
        st = rd(os.path.join(DATA, f"{s}_ST", "SEG", f"man_seg{f:03d}.tif")) > 0
        ms = {(m, k): rd(os.path.join(ROOT, "masks", m, k, s, f"t{f:03d}.png")) > 0 for m in "AB" for k in ("pre", "post")}
        r0, c0 = 256, 256
        cut = lambda a: a[r0:r0 + 512, c0:c0 + 512]
        fig, ax = plt.subplots(1, 6, figsize=(16, 3.2))
        ax[0].imshow(cut(np.clip(raw.astype(np.float32) * 4, 0, 255)), cmap="gray", vmin=0, vmax=255); ax[0].set_title(f"{s} t{f:03d} ham (×4)")
        ax[1].imshow(cut(st), cmap="gray"); ax[1].set_title("Referans (ST)")
        for j, (m, k) in enumerate([("A", "pre"), ("A", "post"), ("B", "pre"), ("B", "post")]):
            ax[2 + j].imshow(cut(ms[(m, k)]), cmap="gray"); ax[2 + j].set_title(f"{m}, son işlem {'öncesi' if k == 'pre' else 'sonrası'}")
        for x in ax:
            x.axis("off")
        save(fig, PRI, f"p03_once_sonra_{s}_t{f:03d}.png")
    for s, f in (("01", 31), ("02", 30)):
        raw = cv2.imread(os.path.join(DATA, s, f"t{f:03d}.tif"), 0)
        st = rd(os.path.join(DATA, f"{s}_ST", "SEG", f"man_seg{f:03d}.tif")) > 0
        a = rd(os.path.join(ROOT, "masks", "A", "post", s, f"t{f:03d}.png")) > 0
        b = rd(os.path.join(ROOT, "masks", "B", "post", s, f"t{f:03d}.png")) > 0
        fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
        ax[0].imshow(np.clip(raw.astype(np.float32) * 4, 0, 255), cmap="gray"); ax[0].set_title(f"{s} t{f:03d} (×4 parlaklık)")
        ax[1].imshow(overlay(raw, st, (255, 255, 255))); ax[1].set_title("ST")
        ax[2].imshow(overlay(raw, a, (37, 125, 224))); ax[2].set_title("Yöntem A")
        ax[3].imshow(overlay(raw, b, (244, 114, 48))); ax[3].set_title("Yöntem B")
        for x in ax:
            x.axis("off")
        save(fig, PRI, f"p01_maske_karsilastirma_{s}_t{f:03d}.png")


def error_gallery():
    """Doğrulamadan hata örnekleri: (1) birleşmiş çekirdek, (2) kaçırılan GT çekirdeği,
    (3) A ve B'nin ikisinin de D07'de yanlış sınıflandırdığı çekirdek."""
    bm = pd.read_csv(os.path.join(ROOT, "boundary_matches.csv"), dtype={"sequence": str}, na_values="NA")
    P = pd.read_csv(os.path.join(ROOT, "predictions.csv"), dtype={"sequence": str, "pred": str})
    cells = pd.read_csv(os.path.join(ROOT, "cells.csv"), dtype={"sequence": str}, na_values="NA")
    tiles, titles = [], []

    def crop(s, f, r0, c0, r1, c1, masks):
        raw = cv2.imread(os.path.join(DATA, s, f"t{f:03d}.tif"), 0)
        pad = 25; r0, c0 = max(0, r0 - pad), max(0, c0 - pad); r1, c1 = min(1024, r1 + pad), min(1024, c1 + pad)
        rgb = cv2.cvtColor(np.clip(raw.astype(np.float32) * 4, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        for mk, col in masks:
            cnt, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cnt, -1, col, 1)
        return rgb[r0:r1, c0:c1]

    # 1) Kaçırılan GT (doğrulama): iki yöntemde de eşleşmeyen GT çekirdeği
    miss = bm[(bm.split == "val") & bm.A_obj.isna()].drop_duplicates(["sequence", "frame"]).head(2)
    for r in miss.itertuples():
        gt = rd(os.path.join(DATA, f"{r.sequence}_GT", "SEG", f"man_seg{r.frame:03d}.tif")) == r.gt_id
        ys, xs = np.where(gt)
        a = rd(os.path.join(ROOT, "masks", "A", "post", r.sequence, f"t{r.frame:03d}.png")) > 0
        b = rd(os.path.join(ROOT, "masks", "B", "post", r.sequence, f"t{r.frame:03d}.png")) > 0
        tiles.append(crop(r.sequence, r.frame, ys.min(), xs.min(), ys.max(), xs.max(),
                          [(gt, (255, 255, 255)), (a, (37, 125, 224)), (b, (244, 114, 48))]))
        titles.append(f"GT eşleşmedi: A" + ("" if r.B_iou == r.B_iou else " ve B") + f" (IoU<0,50)\n{r.sequence} t{r.frame:03d}")
    # 2) Birleşme: TRA'da birden çok işaret içeren A nesnesi (doğrulama, 02)
    for m in "AB":
        found = False
        for sq, f in [(q, ff) for q in ("02", "01") for ff in range(22, 38)]:
            lab = rd(os.path.join(ROOT, "labels", m, sq, f"t{f:03d}.png")).astype(np.int32)
            tra = rd(os.path.join(DATA, f"{sq}_GT", "TRA", f"man_track{f:03d}.tif"))
            for o in np.unique(lab[lab > 0]):
                ids = np.unique(tra[(lab == o) & (tra > 0)])
                if len(ids) >= 2:
                    ys, xs = np.where(lab == o)
                    tiles.append(crop(sq, f, ys.min(), xs.min(), ys.max(), xs.max(),
                                      [(lab == o, (37, 125, 224) if m == "A" else (244, 114, 48)), (tra > 0, (255, 255, 255))]))
                    titles.append(f"Birleşme ({m}): {len(ids)} TRA işareti\n{sq} t{f:03d}")
                    found = True; break
            if found:
                break
    # 3) D07'de iki yöntemin de yanlış sınıfladığı GT çekirdeği (doğrulama)
    pa = P[(P.experiment == "D07") & (P.split == "val")]
    used = set()
    for r in bm[(bm.split == "val")].dropna(subset=["A_obj", "B_obj"]).itertuples():
        x = pa[(pa.method == "A") & (pa.sequence == r.sequence) & (pa.frame == r.frame) & (pa.object_id == float(r.A_obj))]
        y = pa[(pa.method == "B") & (pa.sequence == r.sequence) & (pa.frame == r.frame) & (pa.object_id == float(r.B_obj))]
        if (r.sequence, r.frame) in used:
            continue
        if len(x) and len(y) and int(x.pred.iloc[0]) != r.label and int(y.pred.iloc[0]) != r.label:
            gt = rd(os.path.join(DATA, f"{r.sequence}_GT", "SEG", f"man_seg{r.frame:03d}.tif")) == r.gt_id
            ys, xs = np.where(gt)
            tiles.append(crop(r.sequence, r.frame, ys.min(), xs.min(), ys.max(), xs.max(), [(gt, (255, 255, 255))]))
            titles.append(f"D07 A ve B yanlış\n{r.sequence} t{r.frame:03d} (gerçek {r.sequence})"); used.add((r.sequence, r.frame))
            if sum(t.startswith("D07") for t in titles) >= 2:
                break
    fig, ax = plt.subplots(1, len(tiles), figsize=(2.6 * len(tiles), 3))
    for a, t, ti in zip(np.atleast_1d(ax), tiles, titles):
        a.imshow(t); a.set_title(ti, fontsize=8); a.axis("off")
    fig.suptitle("Hata galerisi (doğrulama). Beyaz: GT veya TRA, mavi: A, turuncu: B", y=1.12)
    save(fig, PRI, "p02_hata_galerisi.png")
    json.dump(titles, open(os.path.join(PRI, "p02_hata_galerisi.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    training_curves(); counts_per_frame(); seg_summary(); class_distributions(); experiments_summary()
    confusion(); class_axes(); glcm_fig(); preprocessing_fig(); boundary_fig(); mask_comparison(); error_gallery()
    print(sorted(os.listdir(PUB)), sorted(os.listdir(PRI)))
