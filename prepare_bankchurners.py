"""Общая подготовка данных для ноутбуков BankChurners."""

from pathlib import Path

import pandas as pd


def load_bankchurners():
    """Загрузить данные, сохранив идентификаторы клиентов как строки."""
    dataset_path = Path(__file__).resolve().parent / "data" / "BankChurners.csv"
    return pd.read_csv(
        dataset_path, 
        dtype={"CLIENTNUM": str},
        usecols=lambda column: not column.startswith("Naive_Bayes_Classifier_"),
    )


def correct_credit_limits(table):
    """Вернуть исправленную копию и маску строк с расхождениями."""
    expected_limit = table["Avg_Open_To_Buy"] + table["Total_Revolving_Bal"]
    limit_mismatch = (table["Credit_Limit"] - expected_limit).abs() > 0.01
    cleaned = table.copy()
    cleaned.loc[limit_mismatch, "Credit_Limit"] = expected_limit
    return cleaned, limit_mismatch


def quarterly_decline_summary(table):
    """Посчитать, у скольких клиентов показатель IV квартала ниже I."""
    quarterly_ratios = table[
        ["Total_Amt_Chng_Q4_Q1", "Total_Ct_Chng_Q4_Q1"]
    ].rename(columns={
        "Total_Amt_Chng_Q4_Q1": "Сумма операций",
        "Total_Ct_Chng_Q4_Q1": "Число операций",
    })
    declined_counts = (quarterly_ratios < 1).sum()
    return pd.DataFrame({
        "Клиенты со снижением": declined_counts,
        "Всего клиентов": len(table),
        "Доля со снижением, %": 100 * declined_counts / len(table),
    })


def add_activity_segments(table):
    """Вернуть копию со статусом ухода, оборотами и группами активности."""
    df_clean = table.copy()
    df_clean["left_clients"] = df_clean["Attrition_Flag"] == "Attrited Customer"
    df_clean["Left_Total_Trans_Amt"] = df_clean["Total_Trans_Amt"].where(df_clean["left_clients"], 0)
    df_clean["Existing_Total_Trans_Amt"] = df_clean["Total_Trans_Amt"].where(~df_clean["left_clients"], 0)

    df_clean["Segment"] = "82 и больше"
    df_clean.loc[df_clean["Total_Trans_Ct"] <= 81, "Segment"] = "46–81"
    df_clean.loc[df_clean["Total_Trans_Ct"] <= 45, "Segment"] = "До 45"
    return df_clean
