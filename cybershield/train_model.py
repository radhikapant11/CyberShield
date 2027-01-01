
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from preprocessing import (
    load_datasets,
    prepare_binary_data,
    build_preprocessor
)


def main():
    # 1. Load and prepare the dataset
    train_df, test_df = load_datasets()

    X_train, X_test, y_train, y_test = prepare_binary_data(
        train_df, test_df
    )

    # 2. Define the ML algorithms
    classifiers = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    }

    results = []

    # 3. Train and evaluate each model
    for name, classifier in classifiers.items():
        print(f"\n{'=' * 50}")
        print(f"Training {name}...")
        print("=" * 50)

        # Create a fresh preprocessor for each model
        model = Pipeline(steps=[
            ("preprocessing", build_preprocessor(X_train)),
            ("classifier", classifier)
        ])

        model.fit(X_train, y_train)

        # Predict on the separate test set
        y_pred = model.predict(X_test)

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(
            y_test, y_pred, zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy (%)": round(accuracy * 100, 2),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-Score": round(f1, 4)
        })

        print(f"Accuracy: {accuracy * 100:.2f}%")
        print("\nClassification Report:")
        print(classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            zero_division=0
        ))

    # 4. Compare all models
    results_df = pd.DataFrame(results)

    print("\n\nFINAL MODEL COMPARISON")
    print(results_df.to_string(index=False))

    # Save results for the project report
    results_df.to_csv("model_comparison.csv", index=False)
    print("\nResults saved to model_comparison.csv")


if __name__ == "__main__":
    main()
