from pathlib import Path
from shutil import copy2

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)


def _safe_mode(series, default):
    mode = series.mode(dropna=True)
    if len(mode) > 0:
        return mode.iloc[0]
    return default


def preprocess_train_test(train_df, test_df):
    train_df = train_df.copy()
    train_df["is_train"] = 1

    if test_df is None:
        combined = train_df
    else:
        test_df = test_df.copy()
        test_df["is_train"] = 0
        combined = pd.concat([train_df, test_df], ignore_index=True)

    # Drop columns we don't need for these models
    combined = combined.drop(
        columns=["PassengerId", "Name", "Ticket", "Cabin"],
        errors="ignore",
    )

    # Fill missing values
    if "Age" in combined.columns:
        combined["Age"] = combined["Age"].fillna(combined["Age"].median())
    if "Fare" in combined.columns:
        combined["Fare"] = combined["Fare"].fillna(combined["Fare"].median())
    if "Embarked" in combined.columns:
        combined["Embarked"] = combined["Embarked"].fillna(
            _safe_mode(combined["Embarked"], default="S")
        )

    # Encode categorical variables
    if "Sex" in combined.columns:
        combined["Sex"] = combined["Sex"].map({"male": 0, "female": 1})

    if "Embarked" in combined.columns:
        combined = pd.get_dummies(
            combined, columns=["Embarked"], drop_first=True, prefix="Embarked"
        )

    # Make one-hot columns int (clean and consistent)
    embarked_cols = [c for c in combined.columns if c.startswith("Embarked_")]
    if embarked_cols:
        combined[embarked_cols] = combined[embarked_cols].astype(int)

    train_processed = combined[combined["is_train"] == 1].drop(columns=["is_train"])
    test_processed = None
    if test_df is not None:
        test_processed = combined[combined["is_train"] == 0].drop(
            columns=["is_train", "Survived"], errors="ignore"
        )
    return train_processed, test_processed


def _read_first_existing_csv(paths):
    for path in paths:
        if path.is_file():
            return pd.read_csv(path)
    return None


def load_or_build_preprocessed():
    # Simple rule (no optional logic):
    # Copy raw Kaggle CSV files from titanic/ into data/ and use them.
    # Your project has "titanic/" next to the "HW2/" folder.
    src_train = ROOT.parent / "titanic" / "train.csv"
    src_test = ROOT.parent / "titanic" / "test.csv"
    if not src_train.is_file():
        raise FileNotFoundError(f"Missing required file: {src_train}")
    if not src_test.is_file():
        raise FileNotFoundError(f"Missing required file: {src_test}")

    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    dst_train = data_dir / "train.csv"
    dst_test = data_dir / "test.csv"

    copy2(src_train, dst_train)
    copy2(src_test, dst_test)
    print("Copied data files into HW2/data/")
    print(f"- Train: {dst_train}")
    print(f"- Test:  {dst_test}")

    train_raw = pd.read_csv(dst_train)
    test_raw = pd.read_csv(dst_test)
    print("Loaded raw CSV data. Running preprocessing now.")

    train_processed, test_processed = preprocess_train_test(train_raw, test_raw)

    pre_dir = data_dir / "preprocessed"
    pre_dir.mkdir(parents=True, exist_ok=True)
    pre_train = pre_dir / "processed_train.csv"
    pre_test = pre_dir / "processed_test.csv"
    train_processed.to_csv(pre_train, index=False)
    test_processed.to_csv(pre_test, index=False)
    print("Saved preprocessed CSV files into HW2/data/preprocessed/")
    print(f"- {pre_train}")
    print(f"- {pre_test}")

    return train_processed, test_processed


def _cv_report(model_name, scores):
    mean = float(scores.mean())
    std = float(scores.std())
    ci = float(std * 2)
    print(f"\n{model_name} 5-Fold CV Scores: {scores}")
    print(f"{model_name} Average Accuracy: {mean:.4f}")
    print(f"{model_name} Standard Deviation: {std:.4f}")
    print(f"{model_name} 95% Confidence Interval: {mean:.4f} (+/- {ci:.4f})")
    return {
        "five_fold_mean_accuracy": mean,
        "five_fold_std_accuracy": std,
        "five_fold_ci_plus_minus": ci,
        "fold_scores": scores.tolist(),
    }


def main():
    print("=== Task 1 — Titanic ===")
    print("Goal: preprocess data, fine-tune models, do 5-fold CV, and compare DT vs RF.\n")

    train_data, test_data = load_or_build_preprocessed()
    if "Survived" not in train_data.columns:
        raise KeyError("Processed training data must include 'Survived' column.")

    # Features and target
    x_train = train_data.drop(columns=["Survived"])
    y_train = train_data["Survived"]

    print("=== Data Summary ===")
    print(f"Training set shape: {train_data.shape}")
    print(f"Training features ({len(x_train.columns)}): {list(x_train.columns)}")
    print(f"Missing values in training data: {int(train_data.isnull().sum().sum())}")
    print(f"Survival rate: {float(y_train.mean()):.2%}")

    # 1.2 Fine-tune Decision Tree
    print("\n" + "=" * 60)
    print("Task 1.2: Learn and fine-tune a Decision Tree, then plot it")
    print("=" * 60)

    dt_param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [3, 5, 7, 10],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    print("\nTuning Decision Tree using GridSearchCV (this may take a bit)...")
    dt_grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid=dt_param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    dt_grid.fit(x_train, y_train)
    best_dt = dt_grid.best_estimator_
    print(f"Best Decision Tree settings: {dt_grid.best_params_}")
    print(f"Best CV score during tuning: {dt_grid.best_score_:.4f}")

    print("\nPlotting the tuned Decision Tree...")
    fig, ax = plt.subplots(figsize=(14, 9))
    plot_tree(
        best_dt,
        feature_names=x_train.columns,
        class_names=["Not Survived", "Survived"],
        filled=True,
        ax=ax,
    )
    plt.tight_layout()
    tree_png = OUT / "task1_decision_tree.png"
    fig.savefig(tree_png, dpi=150)
    plt.close(fig)
    print(f"Saved decision tree plot to: {tree_png}")

    # 1.3 5-fold CV for tuned Decision Tree
    print("\n" + "=" * 60)
    print("Task 1.3: 5-Fold Cross-Validation (tuned Decision Tree)")
    print("=" * 60)
    dt_cv_scores = cross_val_score(best_dt, x_train, y_train, cv=5, scoring="accuracy")
    dt_report = _cv_report("Decision Tree", dt_cv_scores)

    # 1.4 Fine-tune Random Forest + 5-fold CV
    print("\n" + "=" * 60)
    print("Task 1.4: Fine-tune Random Forest and do 5-Fold Cross-Validation")
    print("=" * 60)

    rf_param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [5, 7, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "criterion": ["gini", "entropy"],
    }

    print("\nTuning Random Forest using GridSearchCV (this may take a bit)...")
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid=rf_param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    rf_grid.fit(x_train, y_train)
    best_rf = rf_grid.best_estimator_
    print(f"Best Random Forest settings: {rf_grid.best_params_}")

    rf_cv_scores = cross_val_score(best_rf, x_train, y_train, cv=5, scoring="accuracy")
    rf_report = _cv_report("Random Forest", rf_cv_scores)

    # 1.5 Comparison and analysis
    print("\n" + "=" * 60)
    print("Task 1.5: Compare Decision Tree vs Random Forest")
    print("=" * 60)

    dt_mean = dt_report["five_fold_mean_accuracy"]
    rf_mean = rf_report["five_fold_mean_accuracy"]
    winner = "Random Forest" if rf_mean > dt_mean else "Decision Tree"
    diff = abs(rf_mean - dt_mean)

    print(f"\nDecision Tree average accuracy: {dt_mean:.4f}")
    print(f"Random Forest average accuracy: {rf_mean:.4f}")
    print(f"Winner (higher average accuracy): {winner}")
    print(f"Accuracy difference: {diff:.4f} ({diff*100:.2f}%)\n")

    observations = [
        "Decision Trees are easy to understand (very interpretable), but they can overfit.",
        "Random Forests combine many trees, which usually reduces overfitting and improves stability.",
        "If the accuracy difference is small, both models are competitive on this dataset.",
    ]
    print("Observations and conclusions:")
    for i, line in enumerate(observations, start=1):
        print(f"{i}) {line}")

    print("\nFinished Task 1.")
    print(f"Decision tree plot: {tree_png}")


if __name__ == "__main__":
    main()
