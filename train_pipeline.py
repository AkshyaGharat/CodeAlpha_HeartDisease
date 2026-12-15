import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


def load_and_clean_data(file_path: str = "heart_disease_uci.csv"):
    df = pd.read_csv(file_path)

    # Binary target: 0 = no heart disease (num == 0), 1 = heart disease present (num > 0)
    y = (df["num"] > 0).astype(int)

    # Drop non-feature ID and raw multi-class target
    X = df.drop(columns=["id", "num"]).copy()

    # Clean invalid 0 values in resting BP and cholesterol
    for col in ["trestbps", "chol"]:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")
            X.loc[X[col] <= 0, col] = np.nan

    # Normalize string/bool columns cleanly while keeping NaNs
    for col in X.columns:
        if X[col].dtype == "object" or str(X[col].dtype) == "bool":
            X[col] = X[col].apply(
                lambda v: np.nan if pd.isna(v) else str(v).strip()
            )

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return X, y, num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols):
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def find_optimal_threshold(y_true, y_prob):
    # Maximize Youden's J = Sensitivity (TPR) + Specificity (1 - FPR) - 1
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.isfinite(thresholds)
    j_scores = tpr[valid] - fpr[valid]
    best_idx = int(np.argmax(j_scores))
    best_t = float(np.clip(thresholds[valid][best_idx], 0.15, 0.85))
    return round(best_t, 2)


def main():
    file_path = "heart_disease_uci.csv"
    X, y, num_cols, cat_cols = load_and_clean_data(file_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=8, n_jobs=1, random_state=42
        ),
    }

    

    metrics_rows = []
    trained_models = {}
    test_probs = {}

    for name, clf in classifiers.items():
        clf.fit(X_train_proc, y_train)
        trained_models[name] = clf

        y_pred_50 = clf.predict(X_test_proc)
        y_prob = clf.predict_proba(X_test_proc)[:, 1]
        test_probs[name] = y_prob

        opt_t = find_optimal_threshold(y_test, y_prob)
        y_pred_opt = (y_prob >= opt_t).astype(int)

        metrics_rows.append(
            {
                "Model": name,
                "Accuracy@0.50": round(accuracy_score(y_test, y_pred_50), 4),
                "Precision@0.50": round(precision_score(y_test, y_pred_50, zero_division=0), 4),
                "Recall@0.50": round(recall_score(y_test, y_pred_50, zero_division=0), 4),
                "F1@0.50": round(f1_score(y_test, y_pred_50, zero_division=0), 4),
                "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
                "Brier": round(brier_score_loss(y_test, y_prob), 4),
                "Opt_Thresh(J)": opt_t,
                "Recall@Opt": round(recall_score(y_test, y_pred_opt, zero_division=0), 4),
                "F1@Opt": round(f1_score(y_test, y_pred_opt, zero_division=0), 4),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    print("=== Heart Disease Model Benchmark (Test Set, n=184) ===")
    print(metrics_df.to_string(index=False))

    # Pick best model by ROC-AUC
    best_model_name = metrics_df.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
    best_thresh = float(
        metrics_df.loc[metrics_df["Model"] == best_model_name, "Opt_Thresh(J)"].iloc[0]
    )

    # Save full bundle for synced Streamlit app
    os.makedirs("artifacts", exist_ok=True)
    bundle = {
        "preprocessor": preprocessor,
        "models": trained_models,
        "feature_names": feature_names,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "column_options": {
            col: sorted(X[col].dropna().unique().tolist(), key=lambda x: str(x))
            for col in cat_cols
        },
        "numeric_defaults": {
            col: float(np.nanmedian(X_train[col])) for col in num_cols
        },
        "metrics_df": metrics_df,
        "best_model_name": best_model_name,
        "default_threshold": best_thresh,
        "X_test_raw": X_test.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "test_probs": test_probs,
    }
    joblib.dump(bundle, "artifacts/heart_model_bundle.joblib")
    print(f"\nSaved synced bundle to artifacts/heart_model_bundle.joblib (Best: {best_model_name}, Opt Threshold: {best_thresh})")


if __name__ == "__main__":
    main()