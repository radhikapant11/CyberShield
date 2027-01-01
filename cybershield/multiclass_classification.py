"""Train and compare multiclass intrusion classifiers for CyberShield.

Run from this directory with: python multiclass_classification.py
The held-out UNSW-NB15 test split is used only for final evaluation.
"""
from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocessing import load_datasets, build_preprocessor


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "analysis_outputs"
RANDOM_STATE = 42


def multiclass_data(train_df, test_df):
    """Separate UNSW-NB15 multiclass labels from model input features."""
    target = "attack_cat"
    drop_columns = [target, "label", "id"]
    train_df = train_df.dropna(subset=[target]).copy()
    test_df = test_df.dropna(subset=[target]).copy()
    X_train = train_df.drop(columns=drop_columns, errors="ignore")
    y_train = train_df[target].astype(str).str.strip()
    X_test = test_df.drop(columns=drop_columns, errors="ignore")
    y_test = test_df[target].astype(str).str.strip()
    return X_train, X_test, y_train, y_test


def make_pipeline(X_train, classifier):
    return Pipeline([
        ("preprocessing", build_preprocessor(X_train)),
        ("classifier", classifier),
    ])


def save_confusion_heatmap(y_true, y_pred, labels, path):
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    # Normalize each actual class row so minority categories remain legible.
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = matrix / row_totals.clip(min=1)
    fig_width = max(10, len(labels) * 1.05)
    fig, ax = plt.subplots(figsize=(fig_width, fig_width * 0.78))
    sns.heatmap(
        normalized, annot=True, fmt=".1%", cmap="Blues", vmin=0, vmax=1,
        xticklabels=labels, yticklabels=labels, ax=ax,
        cbar_kws={"label": "Share of actual class"},
    )
    ax.set_title("Random Forest confusion matrix (row normalized)")
    ax.set_xlabel("Predicted attack category")
    ax.set_ylabel("Actual attack category")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        OUTPUT_DIR / "confusion_matrix_counts.csv", index_label="Actual"
    )


def save_feature_importance(model, path):
    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessing"]
    names = preprocessor.get_feature_names_out()
    importance = pd.DataFrame({
        "Feature": names,
        "Importance": classifier.feature_importances_,
    })
    # Combine one-hot encoded levels so the report ranks original traffic
    # columns (for example, all protocol values roll up to ``proto``).
    categorical_cols = model.named_steps["preprocessing"].transformers_[0][2]
    categorical_cols = sorted(categorical_cols, key=len, reverse=True)

    def source_feature(encoded_name):
        name = encoded_name.split("__", 1)[-1]
        for column in categorical_cols:
            if name == column or name.startswith(f"{column}_"):
                return column
        return name

    importance["Source Feature"] = importance["Feature"].map(source_feature)
    importance = importance.sort_values("Importance", ascending=False)
    importance.to_csv(OUTPUT_DIR / "feature_importance_encoded.csv", index=False)
    grouped = (importance.groupby("Source Feature", as_index=False)["Importance"]
              .sum().sort_values("Importance", ascending=False))
    grouped.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    top = grouped.head(20).sort_values("Importance")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top["Feature"], top["Importance"], color="#2878B5")
    ax.set_title("Top 20 UNSW-NB15 traffic features")
    ax.set_xlabel("Mean decrease in impurity")
    ax.set_ylabel("Encoded traffic feature")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    train_df, test_df = load_datasets()
    X_train, X_test, y_train, y_test = multiclass_data(train_df, test_df)
    print("\nAttack categories:", sorted(y_train.unique()))
    print(f"Training rows: {len(y_train):,}; held-out test rows: {len(y_test):,}")

    # Tune only on training data. The held-out test split is not involved in CV.
    rf_pipeline = make_pipeline(
        X_train,
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),
    )
    # A stratified sample keeps CV practical on this large training split;
    # the selected pipeline is then refit on all training rows.
    X_tune, _, y_tune, _ = train_test_split(
        X_train, y_train, train_size=min(10000, len(y_train)),
        random_state=RANDOM_STATE, stratify=y_train,
    )
    search = RandomizedSearchCV(
        estimator=rf_pipeline,
        param_distributions={
            "classifier__n_estimators": [80, 120, 180],
            "classifier__max_depth": [None, 20, 30],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__max_features": ["sqrt", 0.5, 0.75],
        },
        n_iter=4,
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        refit=True,
    )
    print("\nTuning Random Forest (4 candidates, 3-fold stratified CV on 10,000 training rows)...")
    search.fit(X_tune, y_tune)
    tuned_rf = search.best_estimator_
    print("Refitting the selected Random Forest on all training rows...")
    tuned_rf.fit(X_train, y_train)
    print("Best CV macro F1:", round(search.best_score_, 4))
    print("Best Random Forest parameters:", search.best_params_)
    pd.DataFrame([{"CV macro F1": search.best_score_, **search.best_params_}]).to_csv(
        OUTPUT_DIR / "random_forest_best_params.csv", index=False
    )

    models = {
        "Decision Tree": make_pipeline(X_train, DecisionTreeClassifier(
            random_state=RANDOM_STATE, class_weight="balanced"
        )),
        "Random Forest (tuned)": tuned_rf,
        "Logistic Regression": make_pipeline(X_train, LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        )),
    }
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise SystemExit(
            "XGBoost is required for the four-model comparison. Install project "
            "dependencies with: pip install -r requirements.txt"
        ) from error

    # XGBoost supports multiclass labels as integer class IDs.
    categories = sorted(y_train.unique())
    category_to_id = {category: idx for idx, category in enumerate(categories)}
    id_to_category = {idx: category for category, idx in category_to_id.items()}
    xgb_pipeline = make_pipeline(X_train, XGBClassifier(
        objective="multi:softprob",
        num_class=len(categories),
        n_estimators=350,
        max_depth=8,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ))
    models["XGBoost"] = xgb_pipeline

    results = []
    predictions = {}
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        if name == "XGBoost":
            model.fit(X_train, y_train.map(category_to_id))
            predicted_ids = model.predict(X_test).astype(int)
            y_pred = pd.Series([id_to_category[i] for i in predicted_ids], index=y_test.index)
        else:
            model.fit(X_train, y_train)
            y_pred = pd.Series(model.predict(X_test), index=y_test.index)
        predictions[name] = y_pred
        results.append({
            "Model": name,
            "Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
            "Balanced Accuracy (%)": round(balanced_accuracy_score(y_test, y_pred) * 100, 2),
            "Macro F1": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "Weighted F1": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        })
        print(classification_report(y_test, y_pred, zero_division=0))

    results_df = pd.DataFrame(results).sort_values("Macro F1", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    # Keep the legacy location up to date for existing project workflows.
    results_df.to_csv(BASE_DIR / "model_comparison.csv", index=False)
    print("\nMODEL COMPARISON\n", results_df.to_string(index=False))

    labels = sorted(set(y_test) | set(predictions["Random Forest (tuned)"]))
    save_confusion_heatmap(
        y_test, predictions["Random Forest (tuned)"], labels,
        OUTPUT_DIR / "confusion_matrix_heatmap.png",
    )
    save_feature_importance(tuned_rf, OUTPUT_DIR / "feature_importance.png")
    joblib.dump(tuned_rf, BASE_DIR / "cybershield_multiclass_model.joblib")
    print(f"\nTuned Random Forest saved to {BASE_DIR / 'cybershield_multiclass_model.joblib'}")
    print(f"Analysis charts and reports saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
