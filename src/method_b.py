"""Yöntem B: Colab'da eğitilen U-Net'in ikili maskeleri (final/31074/binary) + ortak son işlem.

- Son işlem öncesi maske: Colab'ın yazdığı ikili maske (sigmoid >= 0,5), değiştirilmeden kullanılır.
- Süre: aynı ağırlıklar (best_model.pth) bu makinede CPU ile yeniden çalıştırılarak ölçülür
  (normalizasyon + yama tahmini + birleştirme + son işlem + etiketleme). Yöntem A da aynı makinede ölçüldü.
  Yeniden üretilen maske Colab maskesiyle piksel piksel karşılaştırılır.
Çıktılar: masks/B/pre, masks/B/post, labels/B, timing_B.csv
"""
import csv, json, os, sys, time
import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(__file__))
from postprocess import postprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "Fluo-N2DH-GOWT1")
UOUT = os.path.join(ROOT, "unet_final")
P, BS = 256, 8
torch.set_num_threads(2)


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class UNet(nn.Module):  # UNet_Starter.ipynb ile aynı mimari
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([block(a, b) for a, b in [(1, 16), (16, 32), (32, 64), (64, 128)]])
        self.pool = nn.MaxPool2d(2)
        self.bridge = block(128, 256)
        sizes = [128, 64, 32, 16]
        self.up = nn.ModuleList([nn.ConvTranspose2d(2 * b, b, 2, 2) for b in sizes])
        self.decoder = nn.ModuleList([block(2 * b, b) for b in sizes])
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoder:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.bridge(x)
        for up, dec, skip in zip(self.up, self.decoder, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.out(x)


def load_model():
    m = UNet()
    sd = torch.load(os.path.join(UOUT, "best_model.pth"), map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and not any(k.startswith("encoder") for k in sd):
        sd = sd["model"]
    m.load_state_dict(sd); m.eval()
    return m


@torch.inference_mode()
def predict(model, x, lo, hi):
    t = ((torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(0) - lo) / (hi - lo)).clamp(0, 1)
    tiles = t.unfold(1, P, P).unfold(2, P, P).reshape(-1, 1, P, P)
    pred = [(model(tiles[j:j + BS]).sigmoid() >= 0.5).numpy() for j in range(0, len(tiles), BS)]
    W = x.shape[1]
    return np.concatenate(pred).reshape(-1, W // P, P, P).transpose(0, 2, 1, 3).reshape(-1, W)


def main():
    cfg = json.load(open(os.path.join(UOUT, "config.json")))
    lo, hi = cfg["lo"], cfg["hi"]
    model = load_model()
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "split.csv"))) if r["split"] != "buffer"]
    out, mismatch = [], 0
    for r in rows:
        s, f = r["sequence"], int(r["frame"])
        img = cv2.imread(os.path.join(DATA, s, f"t{f:03d}.tif"), cv2.IMREAD_GRAYSCALE)
        colab = cv2.imread(os.path.join(UOUT, "binary", s, f"t{f:03d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        t0 = time.perf_counter()
        mine = predict(model, img, lo, hi)
        _, lab_mine = postprocess(mine)
        ms = (time.perf_counter() - t0) * 1000
        diff = int((mine != colab).sum()); mismatch += diff
        post, labels = postprocess(colab)
        for kind, arr in (("pre", colab), ("post", post)):
            d = os.path.join(ROOT, "masks", "B", kind, s); os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f"t{f:03d}.png"), arr.astype(np.uint8) * 255)
        d = os.path.join(ROOT, "labels", "B", s); os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"t{f:03d}.png"), labels.astype(np.uint16))
        out.append(dict(method="B", sequence=s, frame=f, split=r["split"], objects=int(labels.max()),
                        ms_per_frame=round(ms, 2), pixels_differ_from_colab=diff))
    with open(os.path.join(ROOT, "timing_B.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(len(out), "kare; ortalama ms/kare:", round(np.mean([o["ms_per_frame"] for o in out]), 1),
          "; Colab maskesinden farklı toplam piksel:", mismatch)


if __name__ == "__main__":
    main()
