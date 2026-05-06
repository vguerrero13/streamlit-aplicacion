"""
funciones_modelo.py
-------------------
Funciones personalizadas usadas internamente por los pipelines de sklearn.
IMPORTANTE: deben estar disponibles en __main__ al momento de cargar los .pkl
con joblib. Por eso este módulo se importa con 'from funciones_modelo import *'
en streamlit_app.py.
"""

import numpy as np
import pandas as pd


def random_noise(dataframe):
    return np.random.normal(size=(len(dataframe),))


def lag_features(dataframe, lags):
    if isinstance(dataframe, np.ndarray):
        dataframe = pd.DataFrame(
            dataframe,
            columns=["País", "Categoría Tarjeta", "Ventas"]
            + [f"feature_{i}" for i in range(3, dataframe.shape[1])],
        )
    for lag in lags:
        dataframe[f"Ventas_lag_{lag}"] = (
            dataframe.groupby(["País", "Categoría Tarjeta"])["Ventas"].transform(
                lambda x: x.shift(lag)
            )
            + random_noise(dataframe)
        )
    return dataframe


def lag_features_fn(dataframe):
    return lag_features(dataframe, [91, 98, 105, 112, 119, 126, 182, 364, 546, 728])


def roll_mean_features(dataframe, windows):
    if isinstance(dataframe, np.ndarray):
        dataframe = pd.DataFrame(
            dataframe,
            columns=["País", "Categoría Tarjeta", "Ventas"]
            + [f"feature_{i}" for i in range(3, dataframe.shape[1])],
        )
    for window in windows:
        dataframe[f"Ventas_roll_mean_{window}"] = (
            dataframe.groupby(["País", "Categoría Tarjeta"])["Ventas"].transform(
                lambda x: x.shift(1)
                .rolling(window=window, min_periods=10, win_type="triang")
                .mean()
            )
            + random_noise(dataframe)
        )
    return dataframe


def roll_mean_features_fn(dataframe):
    return roll_mean_features(dataframe, [365, 546, 730])


def ewm_features(dataframe, alphas, lags):
    if isinstance(dataframe, np.ndarray):
        dataframe = pd.DataFrame(
            dataframe,
            columns=["País", "Categoría Tarjeta", "Ventas"]
            + [f"feature_{i}" for i in range(3, dataframe.shape[1])],
        )
    for alpha in alphas:
        for lag in lags:
            dataframe[
                f"Ventas_ewm_alpha_{str(alpha).replace('.', '')}_lag_{lag}"
            ] = dataframe.groupby(["País", "Categoría Tarjeta"])["Ventas"].transform(
                lambda x: x.shift(lag).ewm(alpha=alpha).mean()
            )
    return dataframe


def ewm_features_fn(dataframe):
    return ewm_features(
        dataframe,
        [0.99, 0.95, 0.9, 0.8, 0.7, 0.5],
        [91, 98, 105, 112, 180, 270, 365, 546, 728],
    )


def create_date_features_manually(df):
    df["nro_mes"]     = df["Fecha Pedido"].dt.month
    df["dia_mes"]     = df["Fecha Pedido"].dt.day
    df["dia_anio"]    = df["Fecha Pedido"].dt.dayofyear
    df["semana_anio"] = df["Fecha Pedido"].dt.isocalendar().week.astype(int)
    df["dia_semana"]  = df["Fecha Pedido"].dt.dayofweek + 1
    df["anio"]        = df["Fecha Pedido"].dt.year
    df["fin_semana"]  = df["Fecha Pedido"].dt.weekday // 4
    df["trimestre"]   = df["Fecha Pedido"].dt.quarter
    df["inicio_mes"]  = df["Fecha Pedido"].dt.is_month_start.astype(int)
    df["fin_mes"]     = df["Fecha Pedido"].dt.is_month_end.astype(int)
    df["inicio_trim"] = df["Fecha Pedido"].dt.is_quarter_start.astype(int)
    df["fin_trim"]    = df["Fecha Pedido"].dt.is_quarter_end.astype(int)
    df["inicio_anio"] = df["Fecha Pedido"].dt.is_year_start.astype(int)
    df["fin_anio"]    = df["Fecha Pedido"].dt.is_year_end.astype(int)
    df["estacion"]    = np.where(df["nro_mes"].isin([12, 1, 2, 3, 4]), 2, 1)
    return df
