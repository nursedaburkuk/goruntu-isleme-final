"""Yöntem bazlı ara dosyaları teslim dosyalarında birleştirir.

python3 src/merge_outputs.py commit1  -> cells.csv, cells_preprocessing.csv, frames.csv, selection.csv,
                                         class_stats.csv, predictions.csv, training.csv, unet_validation.csv
python3 src/merge_outputs.py commit2  -> segmentation.csv, metrics.csv (evaluate_test.py çıktısı ile)
"""
import os, shutil, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cat(names, out):
    dfs = [pd.read_csv(os.path.join(ROOT, n), dtype={"sequence": str}, na_values="NA", keep_default_na=False)
           for n in names]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(os.path.join(ROOT, out), index=False, na_rep="NA")
    print(out, df.shape)


def add_medians():
    """selection.csv'ye sınıf başına geçerli örnek sayısı ve medyan (geliştirme) eklenir."""
    sel = pd.read_csv(os.path.join(ROOT, "selection.csv"))
    st = pd.read_csv(os.path.join(ROOT, "class_stats.csv"))
    w = st.pivot_table(index=["method", "level", "feature"], columns="label", values=["n_valid", "median"]).reset_index()
    w.columns = ["method", "level", "feature", "median0", "median1", "n_valid0", "n_valid1"]
    sel = sel.drop(columns=[c for c in ("median0", "median1", "n_valid0", "n_valid1") if c in sel.columns])
    sel = sel.merge(w, on=["method", "level", "feature"], how="left")
    sel.to_csv(os.path.join(ROOT, "selection.csv"), index=False, na_rep="NA")
    print("selection.csv + medyanlar", sel.shape)


def commit1():
    cat(["cells_A_raw.csv", "cells_B_raw.csv"], "cells.csv")
    cat(["cells_A_minmax.csv", "cells_A_clahe.csv", "cells_B_minmax.csv", "cells_B_clahe.csv"], "cells_preprocessing.csv")
    cat(["frames_A.csv", "frames_B.csv"], "frames.csv")
    cat(["selection_A.csv", "selection_B.csv"], "selection.csv")
    cat(["stats_A.csv", "stats_B.csv"], "class_stats.csv")
    add_medians()
    cat(["predictions_A.csv", "predictions_B.csv", "predictions_preproc_A.csv", "predictions_preproc_B.csv"],
        "predictions.csv")
    p = pd.read_csv(os.path.join(ROOT, "predictions.csv"), dtype={"sequence": str})
    p["object_id"] = p["object_id"].astype("Int64")
    p[["method", "experiment", "features"]].drop_duplicates().dropna().to_csv(
        os.path.join(ROOT, "experiment_features.csv"), index=False)
    p.drop(columns=["features"]).to_csv(os.path.join(ROOT, "predictions.csv"), index=False, na_rep="NA")
    tr = pd.read_csv(os.path.join(ROOT, "unet_final", "training.csv")); tr.insert(0, "run", "final")
    tp = pd.read_csv(os.path.join(ROOT, "unet_pilot_training.csv")); tp.insert(0, "run", "pilot")
    pd.concat([tp, tr]).to_csv(os.path.join(ROOT, "training.csv"), index=False)
    shutil.copy(os.path.join(ROOT, "unet_final", "validation.csv"), os.path.join(ROOT, "unet_validation.csv"))
    shutil.copy(os.path.join(ROOT, "unet_final", "config.json"), os.path.join(ROOT, "unet_config.json"))
    print("training.csv, unet_validation.csv, unet_config.json")


def commit2():
    cat(["segmentation_A.csv", "segmentation_B.csv"], "segmentation.csv")


if __name__ == "__main__":
    {"commit1": commit1, "commit2": commit2}[sys.argv[1]]()
