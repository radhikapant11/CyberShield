
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocessing import (
    load_datasets,
    prepare_binary_data,
    build_preprocessor
)


def main():
    # 1. Load datasets
    train_df, test_df = load_datasets()

    # 2. Prepare features and labels
    X_train, X_test, y_train, y_test = prepare_binary_data(
        train_df, test_df
    )

    # 3. Create preprocessing transformer
    preprocessor = build_preprocessor(X_train)

    # 4. Build the Decision Tree pipeline
    model = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("classifier", DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        ))
    ])

    # 5. Train the model
    print("\nTraining Decision Tree model...")
    model.fit(X_train, y_train)
    print("Training completed!")

    # 6. Predict on test data
    y_pred = model.predict(X_test)

    # 7. Evaluate model performance
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))


if __name__ == "__main__":
    main()
