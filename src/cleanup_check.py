"""Son işlem öncesi / sonrası karşılaştırması: python3 src/cleanup_check.py -> cleanup_check.csv
Her TRA işareti için: son işlem öncesi maskeyle örtüşüyor mu (hit_pre), sonrası ile (hit_post);
öncesinde örtüşüp sonrasında örtüşmeyen = son işlemle kaybedilen gerçek çekirdek (lost_by_cleanup)."""
import csv, os
import cv2, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(ROOT, 'data', 'Fluo-N2DH-GOWT1')
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, 'split.csv'))) if r['split'] != 'buffer']
out = []
for m in 'AB':
    for r in rows:
        s, f = r['sequence'], int(r['frame'])
        tra = cv2.imread(os.path.join(D, f'{s}_GT/TRA/man_track{f:03d}.tif'), -1)
        pre = cv2.imread(os.path.join(ROOT, f'masks/{m}/pre/{s}/t{f:03d}.png'), 0) > 0
        post = cv2.imread(os.path.join(ROOT, f'masks/{m}/post/{s}/t{f:03d}.png'), 0) > 0
        ids = np.unique(tra[tra > 0])
        hp = [pre[tra == t].any() for t in ids]; hq = [post[tra == t].any() for t in ids]
        out.append(dict(method=m, split=r['split'], sequence=s, frame=f, markers=len(ids), hit_pre=int(sum(hp)),
                        hit_post=int(sum(hq)), lost_by_cleanup=int(sum(a and not b for a, b in zip(hp, hq))),
                        components_pre=cv2.connectedComponents(pre.astype(np.uint8), connectivity=8)[0] - 1))
d = pd.DataFrame(out); d.to_csv(os.path.join(ROOT, 'cleanup_check.csv'), index=False)
print(d.groupby(['method', 'split'])[['markers', 'hit_pre', 'hit_post', 'lost_by_cleanup']].sum())
