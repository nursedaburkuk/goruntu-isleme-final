"""Commit 1'den sonra: predictions.csv'den doğrulama ve test metrikleri -> metrics.csv
(karar yok = hata; pozitif sınıf 02 = 1; karışıklık matrisi tn/fp/fn/tp ve karar-yok sütunları)."""
import os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from classify import metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = pd.read_csv(os.path.join(ROOT, "predictions.csv"), dtype={"sequence": str, "pred": str})
rows = []
for (m, e, sp), g in P.groupby(["method", "experiment", "split"]):
    pr = g.pred.map(lambda v: v if v == "karar yok" else int(float(v)))
    rows.append(dict(method=m, experiment=e, split=sp, unit=g.unit.iloc[0], **metrics(g.label, pr)))
M = pd.DataFrame(rows)
order = {f"D{i:02d}": i for i in range(1, 17)}
M["_o"] = M.experiment.map(lambda e: order.get(e, 99))
M = M.sort_values(["method", "split", "_o", "experiment"]).drop(columns="_o")
M.to_csv(os.path.join(ROOT, "metrics.csv"), index=False, na_rep="NA")
print(M[["method", "experiment", "split", "n", "accuracy", "balanced_accuracy", "f1", "decided_rate"]].round(3).to_string(index=False))
