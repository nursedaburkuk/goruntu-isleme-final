"""Her çekirdek için 24 öznitelik (A ve B için aynı fonksiyonlar).

Kurallar (config.json içine de yazılır):
  - Yoğunluk: ham piksel değerleri float64'e çevrilir; yalnızca çekirdek maskesi içi.
    std ddof=0; skew(bias=False); kurtosis(fisher=True, bias=False).
    Entropi: [lo, hi] aralığında 256 eşit kutu, aralık dışı en yakın sınıra kırpılır,
    p>0 terimleri, log2 (bit).
  - Şekil: 8 komşuluk; regionprops perimeter; dairesellik = 4*pi*A/P^2;
    doluluk = A / dışbükey zarf alanı; eksen oranı = major / minor. Sıfır payda -> NaN (NA).
  - GLCM: x = (clip(v, lo, hi) - lo) / (hi - lo); q = min(L-1, floor(L*x)).
    0, 45, 90, 135 derece; iki ucu da çekirdek içinde olan çiftler; simetrik ve toplam 1.
    Ölçüler geçerli yönlerin eşit ağırlıklı ortalaması. Çift yoksa yön geçersiz.
    Korelasyon, sigma=0 olan yönde tanımsızdır; hiçbir yönde tanımlı değilse NaN.
  - Geçerli çekirdek kuralı (önceden belirlendi): kare kenarına (ilk/son satır veya sütun)
    değen nesneler sayımda tutulur, öznitelik analizine alınmaz (valid=0).
"""
import numpy as np
from scipy import stats
from skimage import measure

INTENSITY = ["int_mean", "int_median", "int_std", "int_min", "int_max", "int_skew", "int_kurt", "int_entropy"]
SHAPE = ["area", "perimeter", "circularity", "eccentricity", "solidity", "major_axis", "minor_axis", "axis_ratio"]
TEXTURE = ["glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity", "glcm_energy", "glcm_asm",
           "glcm_correlation", "glcm_joint_entropy", "glcm_max_prob"]
FEATURES = INTENSITY + SHAPE + TEXTURE
ANGLES = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}


def intensity_features(v, lo, hi, bins=256):
    v = v.astype(np.float64)
    out = dict(int_mean=v.mean(), int_median=np.median(v), int_std=v.std(ddof=0), int_min=v.min(),
               int_max=v.max())
    if len(v) > 2 and v.std() > 0:
        out["int_skew"] = float(stats.skew(v, bias=False))
    else:
        out["int_skew"] = np.nan
    if len(v) > 3 and v.std() > 0:
        out["int_kurt"] = float(stats.kurtosis(v, fisher=True, bias=False))
    else:
        out["int_kurt"] = np.nan
    h, _ = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
    p = h[h > 0] / h.sum()
    out["int_entropy"] = float(-(p * np.log2(p)).sum())
    return out


def shape_features(rp):
    a, per = float(rp.area), float(rp.perimeter)
    maj, mino = float(rp.axis_major_length), float(rp.axis_minor_length)
    return dict(area=a, perimeter=per, circularity=4 * np.pi * a / per ** 2 if per > 0 else np.nan,
                eccentricity=float(rp.eccentricity), solidity=float(rp.solidity),
                major_axis=maj, minor_axis=mino, axis_ratio=maj / mino if mino > 0 else np.nan)


def quantize(v, lo, hi, L):
    x = (np.clip(v.astype(np.float64), lo, hi) - lo) / (hi - lo)
    return np.minimum(L - 1, np.floor(L * x)).astype(np.int64)


def glcm_features(q, m, L, d):
    """q: kuantalanmış kırpık görüntü, m: aynı boyutta çekirdek maskesi."""
    H, W = q.shape
    acc = {k: [] for k in TEXTURE}
    ndir = 0
    i_idx, j_idx = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    for dr, dc in ANGLES.values():
        dr, dc = dr * d, dc * d
        r0, r1 = max(0, -dr), min(H, H - dr)
        c0, c1 = max(0, -dc), min(W, W - dc)
        a = q[r0:r1, c0:c1]; b = q[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        ok = m[r0:r1, c0:c1] & m[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        if not ok.any():
            continue
        P = np.zeros((L, L)); np.add.at(P, (a[ok], b[ok]), 1)
        P = P + P.T; P /= P.sum()
        ndir += 1
        diff = i_idx - j_idx
        acc["glcm_contrast"].append((P * diff ** 2).sum())
        acc["glcm_dissimilarity"].append((P * np.abs(diff)).sum())
        acc["glcm_homogeneity"].append((P / (1 + diff ** 2)).sum())
        asm = (P ** 2).sum()
        acc["glcm_asm"].append(asm); acc["glcm_energy"].append(np.sqrt(asm))
        mu_i = (i_idx * P).sum(); mu_j = (j_idx * P).sum()
        si = np.sqrt(((i_idx - mu_i) ** 2 * P).sum()); sj = np.sqrt(((j_idx - mu_j) ** 2 * P).sum())
        if si > 0 and sj > 0:
            acc["glcm_correlation"].append(((i_idx - mu_i) * (j_idx - mu_j) * P).sum() / (si * sj))
        nz = P[P > 0]
        acc["glcm_joint_entropy"].append(-(nz * np.log2(nz)).sum())
        acc["glcm_max_prob"].append(P.max())
    out = {k: float(np.mean(v)) if len(v) else np.nan for k, v in acc.items()}
    out["glcm_valid_dirs"] = ndir
    return out


def nucleus_records(img, lab, lo, hi, L=32, d=1, bins=256, texture_mode="common"):
    """img: ham kare (sayısal), lab: etiket görüntüsü.
    texture_mode='common' ortak [lo,hi] aralığı; 'per_nucleus' D15 çekirdek içi min-maks."""
    H, W = lab.shape
    recs = []
    for rp in measure.regionprops(lab):
        r0, c0, r1, c1 = rp.bbox
        m = rp.image
        crop = img[r0:r1, c0:c1]
        v = crop[m]
        border = int(r0 == 0 or c0 == 0 or r1 == H or c1 == W)
        rec = dict(object_id=int(rp.label), bbox_r0=r0, bbox_c0=c0, bbox_r1=r1, bbox_c1=c1,
                   centroid_r=round(rp.centroid[0], 2), centroid_c=round(rp.centroid[1], 2),
                   border=border, valid=1 - border)
        rec.update(intensity_features(v, lo, hi, bins))
        rec.update(shape_features(rp))
        if texture_mode == "common":
            q = quantize(crop, lo, hi, L)
            rec.update(glcm_features(q, m, L, d))
            rec["nucleus_min"] = float(v.min()); rec["nucleus_max"] = float(v.max())
        else:
            mn, mx = float(v.min()), float(v.max())
            rec["nucleus_min"], rec["nucleus_max"] = mn, mx
            if mx == mn:
                rec.update({k: np.nan for k in TEXTURE}); rec["glcm_valid_dirs"] = 0; rec["constant"] = 1
            else:
                q = quantize(crop, mn, mx, L)
                rec.update(glcm_features(q, m, L, d)); rec["constant"] = 0
        recs.append(rec)
    return recs
