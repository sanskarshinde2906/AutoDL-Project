import pandas as pd


def data_understanding(df: pd.DataFrame, target_column: str):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")

    if target_column not in df.columns:
        raise ValueError("Target column not found")

    num_rows, num_columns = df.shape

    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    # Target type detection
    if df[target_column].dtype in ["object", "category"]:
        problem_type = "classification"
    else:
        problem_type = "classification" if df[target_column].nunique() <= 20 else "regression"

    summary = {
        "num_rows": num_rows,
        "num_columns": num_columns,
        "num_categorical_columns": len(categorical_cols),
        "num_numerical_columns": len(numerical_cols),
        "target_column": target_column,
        "problem_type": problem_type,
        "duplicate_rows": df.duplicated().sum()
    }

    cols_to_drop = []
    missing_report = []

    for col in df.columns:
        missing_pct = (df[col].isnull().sum() / num_rows) * 100

        missing_report.append({
            "column_name": col,
            "missing_percentage": round(missing_pct, 2)
        })

        if missing_pct > 70:
            cols_to_drop.append(col)

    cleaned_df = df.drop(columns=cols_to_drop) if cols_to_drop else df.copy()

    #numberical columns descirbe 
    numerical_description = cleaned_df[numerical_cols].describe()

    # Constant columns
    constant_cols = [col for col in cleaned_df.columns if cleaned_df[col].nunique() <= 1]

    # High-cardinality categorical columns
    high_cardinality_cols = [
        col for col in categorical_cols
        if cleaned_df[col].nunique() > 50
    ]

    # Pie-chart ready data (value counts)
    categorical_value_counts = {}
    for col in categorical_cols:
        if col not in high_cardinality_cols:
            categorical_value_counts[col] = cleaned_df[col].value_counts()

    missing_report = pd.DataFrame(missing_report)

    extra_info = {
        "dropped_columns": cols_to_drop,
        'numerical_description': numerical_description,
        "constant_columns": constant_cols,
        "high_cardinality_columns": high_cardinality_cols,
        "categorical_value_counts": categorical_value_counts
    }

    return cleaned_df, summary, missing_report, extra_info

