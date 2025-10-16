!pip install -r requirements.txt
from warpdrive import WarpDrive


wd = WarpDrive()

model = wd.get_args("model")
test_data = wd.get_args("test_data")
# your code here


import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ---------- Load Your New Dataset ----------
# Example: if you have it in a CSV file, use:
# test_data = pd.read_csv("your_new_dataset.csv")

# ---------- Utilities ----------
def _normalize(s: str) -> str:
    import re
    return re.sub(r"\s+", "", str(s).strip().lower())

def _auto_detect_target(df: pd.DataFrame) -> str | None:
    """Heuristic to find a likely binary target; returns None if nothing obvious."""
    preferred = [
        "defaultpaymentnextmonth", "def_flag", "default", "target", "label",
        "y", "response", "bad", "event", "outcome"
    ]
    norm = {c: _normalize(c) for c in df.columns}
    inv  = {v: k for k, v in norm.items()}
    # 1) name-based
    for p in preferred:
        if p in inv:
            col = inv[p]
            vals = pd.to_numeric(df[col], errors="coerce")
            uni = pd.unique(vals.dropna())
            if len(uni) == 2:
                return col
    # 2) any binary-like column
    candidates = []
    for c in df.columns:
        vals = pd.to_numeric(df[c], errors="coerce")
        uni = pd.unique(vals.dropna())
        if len(uni) == 2:
            score = 0
            n = _normalize(c)
            if any(tok in n for tok in ["default","def","label","target","outcome","response","event","bad"]):
                score += 2
            candidates.append((score, c))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    return None

def _resolve_expected_features(model, fallback_cols):
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if hasattr(model, "steps"):
        for _, step in reversed(model.steps):
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)
            if hasattr(step, "get_feature_names_out"):
                try:
                    return list(step.get_feature_names_out())
                except Exception:
                    pass
    return list(fallback_cols)

def _align_to_expected(X: pd.DataFrame, expected_cols: list[str]) -> pd.DataFrame:
    Xc = X.copy()
    for col in expected_cols:
        if col not in Xc.columns:
            Xc[col] = 0
    return Xc.reindex(columns=expected_cols, fill_value=0)

def _looks_like_id(col, s: pd.Series):
    ratio_unique = s.nunique(dropna=True) / max(len(s), 1)
    name_lc = str(col).lower()
    return (ratio_unique > 0.95) or any(tok in name_lc for tok in ["id","uuid","guid"])

def _binary_series(series: pd.Series) -> np.ndarray:
    """Map any 2-unique-value series to {0,1} robustly."""
    vals_num = pd.to_numeric(series, errors="coerce")
    uni = pd.unique(vals_num.dropna())
    if len(uni) == 2:
        lo, hi = np.sort(uni)
        return np.where(vals_num == hi, 1, 0)
    uni_lbl = pd.unique(series.dropna())
    if len(uni_lbl) != 2:
        raise ValueError("Detected target is not binary after coercion.")
    m = {uni_lbl[0]: 0, uni_lbl[1]: 1}
    return series.map(m).astype(int).values

def _model_score_for_ranking(m, X):
    """Return a 1-D array of scores."""
    if hasattr(m, "predict_proba"):
        p = m.predict_proba(X)
        if isinstance(p, np.ndarray) and p.ndim == 2:
            return p[:, -1]
    if hasattr(m, "decision_function"):
        d = np.asarray(m.decision_function(X)).ravel()
        d_min, d_max = float(np.min(d)), float(np.max(d))
        return (d - d_min) / (d_max - d_min + 1e-12)
    yhat = m.predict(X)
    return np.asarray(yhat, dtype=float).ravel()

# ---------- Prepare X_test and y_test ----------
target_col = _auto_detect_target(test_data)
if target_col is None:
    raise ValueError("Could not auto-detect a binary target column in test_data.")

X_all = test_data.drop(columns=[target_col], errors="ignore").copy()
id_like_cols = [c for c in X_all.columns if _looks_like_id(c, X_all[c])]
X_all = X_all.drop(columns=id_like_cols, errors="ignore")

expected_cols = _resolve_expected_features(model, X_all.columns)
X_test = _align_to_expected(X_all, expected_cols)
y_test = _binary_series(test_data[target_col])
scores = _model_score_for_ranking(model, X_test)

# ---------- Concordance / Discordance ----------
df = pd.DataFrame({"actual": y_test, "score": scores})
defaulters = df[df["actual"] == 1]["score"].values
nondef     = df[df["actual"] == 0]["score"].values

if len(defaulters) == 0 or len(nondef) == 0:
    raise ValueError(
        "Concordance/Discordance requires both classes in the test set. "
        f"Found {len(defaulters)} positives and {len(nondef)} negatives."
    )

diff = defaulters[:, None] - nondef
concordant = int(np.sum(diff > 0))
discordant = int(np.sum(diff < 0))
ties       = int(np.sum(diff == 0))
total_pairs = int(len(defaulters) * len(nondef))

concordance_pct = round(100.0 * concordant / total_pairs, 4)
discordance_pct = round(100.0 * discordant / total_pairs, 4)
tie_pct         = round(100.0 * ties / total_pairs, 4)
gini_approx     = round((concordance_pct - discordance_pct) / 100.0, 6)

results_df = pd.DataFrame({
    "Metric": [
        "Target Column Used",
        "Concordant Pairs", "Discordant Pairs", "Tied Pairs", "Total Pairs",
        "Concordance %", "Discordance %", "Tie %", "Gini Approx (C - D)"
    ],
    "Value": [
        target_col,
        concordant, discordant, ties, total_pairs,
        concordance_pct, discordance_pct, tie_pct, gini_approx
    ]
})
wd.save_table(results_df, "Concordant_Discordant_Table")
