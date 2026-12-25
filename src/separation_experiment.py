"""Ortak ayırma kuralı deneyi (yalnızca doğrulama, TRA sayımı). Çıktı: separation_experiment.csv"""
import sys, os, csv, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from postprocess import postprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(ROOT, 'data', 'Fluo-N2DH-GOWT1')
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, 'split.csv'))) if r['split'] == 'val']
out = []
for m in 'AB':
    for sep in [{'method': 'none'}] + [{'method': 'watershed', 'min_distance': k} for k in (10, 15, 20, 25)]:
        e = {'01': [], '02': []}
        for r in rows:
            s, f = r['sequence'], int(r['frame'])
            pre = cv2.imread(os.path.join(ROOT, f'masks/{m}/pre/{s}/t{f:03d}.png'), 0) > 0
            _, lab = postprocess(pre, sep)
            t = cv2.imread(os.path.join(D, f'{s}_GT/TRA/man_track{f:03d}.tif'), -1)
            e[s].append(int(lab.max()) - len(np.unique(t[t > 0])))
        a = e['01'] + e['02']
        out.append(dict(method=m, separation=sep['method'], min_distance=sep.get('min_distance', ''),
                        mae_01=np.mean(np.abs(e['01'])), bias_01=np.mean(e['01']),
                        mae_02=np.mean(np.abs(e['02'])), bias_02=np.mean(e['02']), mae_all=np.mean(np.abs(a))))
with open(os.path.join(ROOT, 'separation_experiment.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print('yazıldı')
