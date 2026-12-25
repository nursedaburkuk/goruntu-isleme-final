"""Hata türü sayımları (doğrulama ve test, TRA'ya göre): python3 src/error_counts.py -> error_counts.csv
extra   : içinde hiç TRA işareti olmayan tahmin nesnesi (fazladan saptama)
merged  : iki veya daha fazla TRA işareti içeren nesne (birleşme)
frag    : iki veya daha fazla nesneye bölünen TRA işareti (parçalanma)
missed  : hiçbir tahmin pikseliyle örtüşmeyen TRA işareti (kaçırma)"""
import csv, os
import cv2, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(ROOT, 'data', 'Fluo-N2DH-GOWT1')
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, 'split.csv'))) if r['split'] in ('val', 'test')]
out = []
for m in 'AB':
    for r in rows:
        s, f = r['sequence'], int(r['frame'])
        lab = cv2.imread(os.path.join(ROOT, f'labels/{m}/{s}/t{f:03d}.png'), -1).astype(int)
        tra = cv2.imread(os.path.join(D, f'{s}_GT/TRA/man_track{f:03d}.tif'), -1)
        extra = merged = 0
        for o in range(1, lab.max() + 1):
            ids = np.unique(tra[(lab == o) & (tra > 0)])
            extra += len(ids) == 0; merged += len(ids) >= 2
        tids = np.unique(tra[tra > 0])
        frag = sum(len(np.unique(lab[(tra == t) & (lab > 0)])) >= 2 for t in tids)
        missed = sum(not (lab[tra == t] > 0).any() for t in tids)
        out.append(dict(method=m, split=r['split'], sequence=s, frame=f, extra=int(extra), merged=int(merged),
                        frag=int(frag), missed=int(missed)))
pd.DataFrame(out).to_csv(os.path.join(ROOT, 'error_counts.csv'), index=False)
print(pd.DataFrame(out).groupby(['method', 'split', 'sequence'])[['extra', 'merged', 'frag', 'missed']].sum())
