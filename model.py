"""
model.py
Random Forest model: training, evaluation, and ranked-server prediction.

Exports
-------
train_model(csv_path)              → (model, accuracy)
train_model_from_df(df)            → (model, accuracy)   ← used by main.py
get_ranked_servers(model, c, m, r) → [(server_id, confidence), ...]
predict_server(model, c, m, r)     → (top_server_id, confidence)
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

FEATURES = ["cpu", "memory", "requests", "cpu_mem_ratio", "requests_per_cpu"]
TARGET   = "best_server"

RF_CONFIG = dict(
    n_estimators      = 120,
    max_depth         = 12,
    min_samples_split = 4,
    random_state      = 42,
    n_jobs            = -1,
)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["cpu_mem_ratio"]    = (df["cpu"]      / df["memory"].replace(0, 1)).round(3)
    df["requests_per_cpu"] = (df["requests"] / df["cpu"].replace(0, 1)   ).round(3)
    return df


def _fit_and_report(df: pd.DataFrame):
    df  = engineer_features(df)
    X   = df[FEATURES]
    y   = df[TARGET]

    # Need at least 2 samples per class for stratification
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

    model = RandomForestClassifier(**RF_CONFIG)
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))

    importances = sorted(
        zip(FEATURES, model.feature_importances_),
        key=lambda x: x[1], reverse=True
    )

    print(f"\n  {'─'*52}")
    print(f"  Random Forest  |  120 trees  |  max_depth=12")
    print(f"  Training rows  : {len(X_train)}")
    print(f"  Test rows      : {len(X_test)}")
    print(f"  Accuracy       : {accuracy * 100:.2f}%")
    print(f"  Feature importances:")
    for feat, imp in importances:
        bar = "█" * int(imp * 28)
        print(f"    {feat:<20}  {bar:<28}  {imp:.3f}")
    print(f"  {'─'*52}\n")

    return model, accuracy


def train_model_from_df(df: pd.DataFrame):
    """Train directly from a DataFrame (used by main.py)."""
    return _fit_and_report(df)


def train_model(csv_path: str = "csv1.csv"):
    """Train from a CSV file path."""
    return _fit_and_report(pd.read_csv(csv_path))


# ── PREDICTION ────────────────────────────────────────────────────────────────

def _input_df(cpu, memory, requests):
    return pd.DataFrame(
        [[cpu, memory, requests,
          round(cpu / max(memory, 1), 3),
          round(requests / max(cpu, 1), 3)]],
        columns=FEATURES
    )


def get_ranked_servers(model, cpu: int, memory: int, requests: int) -> list:
    """Returns [(server_id, confidence), ...] sorted by confidence desc."""
    proba  = model.predict_proba(_input_df(cpu, memory, requests))[0]
    ranked = sorted(zip(model.classes_, proba), key=lambda x: x[1], reverse=True)
    return ranked


def predict_server(model, cpu: int, memory: int, requests: int):
    ranked = get_ranked_servers(model, cpu, memory, requests)
    return int(ranked[0][0]), float(ranked[0][1])

