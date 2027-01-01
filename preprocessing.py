
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


# Find the dataset files, including inside nested folders
def find_dataset_file(filename):
    dataset_dir = Path("dataset")

    matches = list(dataset_dir.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} inside the dataset folder."
        )

    return matches[0]


# Load training and testing data
def load_datasets():
    train_path = find_dataset_file("UNSW_NB15_training-set.csv")
    test_path = find_dataset_file("UNSW_NB15_testing-set.csv")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print("Datasets loaded successfully!")
    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)

    return train_df, test_df


# Separate input features and target labels
def prepare_binary_data(train_df, test_df):
    target = "label"
    columns_to_drop = ["label", "attack_cat", "id"]

    X_train = train_df.drop(
        columns=columns_to_drop, errors="ignore"
    )
    y_train = train_df[target].astype(int)

    X_test = test_df.drop(
        columns=columns_to_drop, errors="ignore"
    )
    y_test = test_df[target].astype(int)

    print("Input features prepared.")
    print("Training features:", X_train.shape[1])
    print("Testing features:", X_test.shape[1])

    return X_train, X_test, y_train, y_test


# Create preprocessing steps for numerical and categorical features
def build_preprocessor(X_train):
    categorical_cols = X_train.select_dtypes(
        include=["object", "category", "str"]
    ).columns.tolist()

    numerical_cols = [
        col for col in X_train.columns
        if col not in categorical_cols
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols
            ),
            ("numerical", "passthrough", numerical_cols)
        ]
    )

    print("Categorical features:", categorical_cols)
    print("Numerical features:", len(numerical_cols))

    return preprocessor

if __name__ == "__main__":
    print("Starting preprocessing...")

    train_df, test_df = load_datasets()

    X_train, X_test, y_train, y_test = prepare_binary_data(
        train_df, test_df
    )

    preprocessor = build_preprocessor(X_train)

    print("\nPreprocessing setup completed successfully!")