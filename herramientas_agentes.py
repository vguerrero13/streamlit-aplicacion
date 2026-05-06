import os
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from typing import Dict, Any


BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODELO_ABANDONO_PATH = os.path.join(MODELS_DIR, "pipeline_modelo_abandono.pkl")
MODELO_VENTAS_PATH   = os.path.join(MODELS_DIR, "pipeline_modelo_ventas.pkl")

CATEGORIAS_TARJETA = ['Azul', 'Plata', 'Oro', 'Platino']
PAISES = [
    'Argentina', 'Chile', 'Colombia', 'Costa Rica', 'Ecuador',
    'El Salvador', 'Estados Unidos', 'Guatemala', 'Perú', 'Uruguay'
]

# Modelos cargados de forma lazy (solo cuando se necesitan)
_modelo_abandono = None
_modelo_ventas   = None


def _get_modelo_abandono():
    global _modelo_abandono
    if _modelo_abandono is None:
        if not os.path.exists(MODELO_ABANDONO_PATH):
            raise FileNotFoundError(f"Modelo no encontrado: {MODELO_ABANDONO_PATH}")
        _modelo_abandono = joblib.load(MODELO_ABANDONO_PATH)
    return _modelo_abandono


def _get_modelo_ventas():
    global _modelo_ventas
    if _modelo_ventas is None:
        if not os.path.exists(MODELO_VENTAS_PATH):
            raise FileNotFoundError(f"Modelo no encontrado: {MODELO_VENTAS_PATH}")
        _modelo_ventas = joblib.load(MODELO_VENTAS_PATH)
    return _modelo_ventas


# ── Helpers ──────────────────────────────────────────────────────────────────

def _to_dataframe(datos: Dict[str, Any]) -> pd.DataFrame:
    if not isinstance(datos, dict):
        raise ValueError("Los datos de entrada deben ser un dict.")
    return pd.DataFrame([datos])


def _create_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['nro_mes']     = df['Fecha Pedido'].dt.month
    df['dia_mes']     = df['Fecha Pedido'].dt.day
    df['dia_anio']    = df['Fecha Pedido'].dt.dayofyear
    df['semana_anio'] = df['Fecha Pedido'].dt.isocalendar().week.astype(int)
    df['dia_semana']  = df['Fecha Pedido'].dt.dayofweek + 1
    df['anio']        = df['Fecha Pedido'].dt.year
    df['fin_semana']  = df['Fecha Pedido'].dt.weekday // 4
    df['trimestre']   = df['Fecha Pedido'].dt.quarter
    df['inicio_mes']  = df['Fecha Pedido'].dt.is_month_start.astype(int)
    df['fin_mes']     = df['Fecha Pedido'].dt.is_month_end.astype(int)
    df['inicio_trim'] = df['Fecha Pedido'].dt.is_quarter_start.astype(int)
    df['fin_trim']    = df['Fecha Pedido'].dt.is_quarter_end.astype(int)
    df['inicio_anio'] = df['Fecha Pedido'].dt.is_year_start.astype(int)
    df['fin_anio']    = df['Fecha Pedido'].dt.is_year_end.astype(int)
    df['estacion']    = np.where(df['nro_mes'].isin([12, 1, 2, 3, 4]), 2, 1)
    return df


# ── Predicciones ─────────────────────────────────────────────────────────────

def predecir_abandono(datos_cliente: Dict[str, Any]) -> Dict[str, Any]:
    modelo = _get_modelo_abandono()
    df     = _to_dataframe(datos_cliente)
    pred   = modelo.predict(df)[0]

    probabilidad = None
    if hasattr(modelo, "predict_proba"):
        try:
            probabilidad = float(modelo.predict_proba(df)[0][0])
        except Exception:
            probabilidad = None

    if probabilidad is not None:
        nivel = "alto" if probabilidad >= 0.70 else "medio" if probabilidad >= 0.40 else "bajo"
    else:
        nivel = "bajo" if int(pred) == 1 else "alto"

    return {
        "prediccion_abandono":  int(pred),
        "etiqueta_abandono":    "No Abandona" if int(pred) == 1 else "Abandona",
        "probabilidad_abandono": round(probabilidad, 4) if probabilidad is not None else None,
        "nivel_riesgo_abandono": nivel,
    }


def predecir_ventas(datos_ventas: Dict[str, Any]) -> Dict[str, Any]:
    modelo = _get_modelo_ventas()

    df = pd.DataFrame([{
        'Fecha Pedido':      datos_ventas['Fecha Pedido'],
        'Categoría Tarjeta': datos_ventas['Categoría Tarjeta'],
        'País':              datos_ventas['País'],
    }])
    df['Fecha Pedido'] = pd.to_datetime(df['Fecha Pedido'])

    le_cat = LabelEncoder().fit(CATEGORIAS_TARJETA)
    le_pai = LabelEncoder().fit(PAISES)
    df['Categoría Tarjeta'] = le_cat.transform(df['Categoría Tarjeta']) + 1
    df['País']              = le_pai.transform(df['País']) + 1
    df = _create_date_features(df)
    X  = df.drop(columns=['Fecha Pedido'])

    pred = modelo.predict(X)[0]
    return {
        "prediccion_ventas": round(float(np.expm1(pred)), 2),
        "categoria_tarjeta": datos_ventas['Categoría Tarjeta'],
        "pais":              datos_ventas['País'],
        "fecha":             str(datos_ventas['Fecha Pedido']),
    }
