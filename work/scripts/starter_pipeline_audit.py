"""Out-of-fold check of the starter pipeline's refresh queue (scripts/ stays untouched).

scripts/03_train_model.py exports probabilities for the same rows the model was trained on.
Here every page is scored by a model that never saw its client, so the numbers are what a new client would get.
Run after `python scripts/run_all.py`:   python work/scripts/starter_pipeline_audit.py
Writes work/outputs/starter_pipeline_audit.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("train_model", ROOT / "scripts" / "03_train_model.py")
train_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_model)


def tie_aware_precision(y: np.ndarray, score: np.ndarray, k: int) -> float:
    """Expected precision@k when rows tied at the cutoff are picked at random (row order must not matter)."""
    k = min(k, len(score))
    cut = np.sort(score)[-k]
    above, tied = score > cut, score == cut
    return float((y[above].sum() + (k - above.sum()) * y[tied].mean()) / k)


def metrics(y: np.ndarray, score: np.ndarray) -> dict:
    out = {"rows": int(len(y)), "base_rate": y.mean(), "auc": roc_auc_score(y, score), "average_precision": average_precision_score(y, score)}
    out |= {f"precision_at_{k}": tie_aware_precision(y, score, k) for k in (50, 100, 1000)}
    return {k: round(float(v), 4) if k != "rows" else v for k, v in out.items()}


def main() -> None:
    if not train_model.FEATURE_PATH.exists() or not train_model.PREDICTION_PATH.exists():
        raise SystemExit("Run `python scripts/run_all.py` first: this audit reads its processed files.")
    frame = pd.read_csv(train_model.FEATURE_PATH)
    exported = pd.read_csv(train_model.PREDICTION_PATH)
    assert (exported.content_id == frame.content_id).all(), "predictions and features are not aligned"
    X, _ = train_model.build_feature_matrix(frame)
    y = frame["is_declining_label"].to_numpy()
    # With no impressions in the previous 30 days a page cannot be labelled "down": those are free correct answers.
    eligible = (frame["impressions_prev_30d"] > 0).to_numpy()

    result = {"note": "in_sample = what scripts/ exports; out_of_fold = 5-fold GroupKFold by client", "models": {}}
    for name in train_model.build_models():
        oof = np.zeros(len(frame))
        for tr, te in GroupKFold(5).split(X, groups=frame["client_id"]):
            model = train_model.build_models()[name].fit(X.iloc[tr], y[tr])
            oof[te] = train_model.predict_probability(model, X.iloc[te])
        used = exported[f"prob_{name}"].to_numpy()
        result["models"][name] = {
            "in_sample": metrics(y, used),
            "out_of_fold": metrics(y, oof),
            "out_of_fold_pages_that_could_decline": metrics(y[eligible], oof[eligible]),
        }
    out = ROOT / "work" / "outputs" / "starter_pipeline_audit.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    for name, views in result["models"].items():
        print(name)
        print(pd.DataFrame(views).T.to_string(), "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
