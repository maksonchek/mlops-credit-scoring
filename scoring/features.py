"""Признаки одной заявки по истории операций до обращения за кредитом."""
import pandas as pd

TRANSACTION_FIELDS = ["transaction_number", "amnt", "hour_diff", "days_before", "hour", "mcc", "operation_type", "currency", "day_of_week"]


def calculate_features(transactions, context):
    rows = transactions.drop_duplicates(["app_id", "transaction_number"])
    limits = context["clip_limits"]
    amount = rows.amnt.where(rows.amnt > 0).clip(upper=limits["amnt"])
    gap = rows.hour_diff.where(rows.hour_diff >= 0).clip(upper=limits["hour_diff"])
    by_app = rows.app_id

    features = pd.DataFrame(index=by_app.unique())
    features["gap_median"] = gap.groupby(by_app).median()
    features["gap_mean"] = gap.groupby(by_app).mean()
    features["amount_median"] = amount.groupby(by_app).median()
    features["amount_std"] = amount.groupby(by_app).std()
    features["mcc_unique"] = rows.mcc.groupby(by_app).nunique()
    features["n_7"] = (rows.days_before <= 7).groupby(by_app).sum()
    features["night_share"] = rows.hour.between(0, 5).groupby(by_app).mean()

    for days in (30, 90):
        features[f"share_{days}"] = (rows.days_before <= days).groupby(by_app).mean()
    for column, codes in {"operation_type": [2], "currency": [2], "mcc": [2, 4, 9], "day_of_week": [6]}.items():
        for code in codes:
            features[f"share_{column}_{code}"] = (rows[column] == code).groupby(by_app).mean()

    features.index.name = "app_id"
    return features[context["features"]].astype("float32")
