"""
pagina_ventas.py
----------------
Página de pronóstico de ventas.
  1. El usuario define parámetros (fechas, categorías, países).
  2. Presiona "Generar Pronóstico" → el modelo ML calcula las predicciones.
  3. Se muestran métricas, gráfico y tabla.
  4. Si el Agente de IA está configurado, aparece el botón "Analizar con IA"
     que genera un análisis estratégico del forecast.
"""

from itertools import product

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.preprocessing import LabelEncoder

# ── Colores de marca ──────────────────────────────────────────────────────────
C1 = "#215895"
C2 = "#056d80"
C3 = "#00c8c0"
C4 = "#f9b62d"

CATEGORIAS  = ["Azul", "Plata", "Oro", "Platino"]
PAISES      = ["Argentina", "Chile", "Colombia", "Costa Rica", "Ecuador",
               "El Salvador", "Estados Unidos", "Guatemala", "Perú", "Uruguay"]


# ── Carga del modelo ──────────────────────────────────────────────────────────

@st.cache_resource
def _cargar_modelo():
    return joblib.load("models/pipeline_model.pkl")


# ── Feature engineering de fechas ────────────────────────────────────────────

def _date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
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


# ── Generador del forecast ────────────────────────────────────────────────────

def _generar_forecast(pipeline, fecha_inicio, fecha_fin, categorias, paises):
    fechas        = pd.date_range(start=fecha_inicio, end=fecha_fin)
    combinaciones = list(product(fechas, categorias, paises))
    df            = pd.DataFrame(combinaciones, columns=["Fecha Pedido", "Categoría Tarjeta", "País"])

    le_cat = LabelEncoder().fit(CATEGORIAS)
    le_pai = LabelEncoder().fit(PAISES)

    df["Categoría Tarjeta"] = le_cat.transform(df["Categoría Tarjeta"]) + 1
    df["País"]              = le_pai.transform(df["País"]) + 1
    df["Ventas"]            = np.nan
    df                      = _date_features(df)

    X      = df.drop(columns=["Fecha Pedido", "Ventas"])
    preds  = np.expm1(pipeline.predict(X))
    df["Ventas"] = preds

    df["Categoría Tarjeta"] = le_cat.inverse_transform(df["Categoría Tarjeta"] - 1)
    df["País"]              = le_pai.inverse_transform(df["País"] - 1)

    return df[["Fecha Pedido", "País", "Categoría Tarjeta", "Ventas"]]


# ── Entrada principal ─────────────────────────────────────────────────────────

def mostrar():
    pipeline = _cargar_modelo()

    # Header
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, {C2}, {C3});
                padding: 24px 28px; border-radius: 14px; margin-bottom: 20px;">
        <h2 style="color: white; margin: 0;">📈 Pronóstico de Ventas</h2>
        <p style="color: rgba(255,255,255,0.85); margin: 6px 0 0 0;">
            Modelo XGBoost · Proyección por segmento de tarjeta, país y período
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Parámetros ────────────────────────────────────────────────────────────
    st.markdown(f"<h3 style='color:{C4};'>⚙️ Parámetros del Pronóstico</h3>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3, gap="large")
    with col1:
        fecha_inicio = st.date_input("📅 Fecha de inicio",
                                     value=pd.to_datetime("2024-01-01"),
                                     min_value=pd.to_datetime("2024-01-01"))
        fecha_fin    = st.date_input("📅 Fecha de fin",
                                     value=pd.to_datetime("2024-02-28"),
                                     min_value=fecha_inicio)
    with col2:
        categorias = st.multiselect("💳 Categorías de Tarjeta", CATEGORIAS, default=["Oro"])
    with col3:
        paises = st.multiselect("🌎 Países", PAISES, default=["Costa Rica"])

    if not categorias:
        st.warning("Seleccione al menos una Categoría de Tarjeta.")
        return
    if not paises:
        st.warning("Seleccione al menos un País.")
        return

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("📊 Generar Pronóstico", type="primary"):
        with st.spinner("Calculando pronóstico..."):
            resultado = _generar_forecast(pipeline, fecha_inicio, fecha_fin, categorias, paises)
            st.session_state["vt_resultado"] = resultado.to_dict("records")
            st.session_state["vt_params"]    = {
                "fecha_inicio": str(fecha_inicio),
                "fecha_fin":    str(fecha_fin),
                "categorias":   categorias,
                "paises":       paises,
            }
            # Limpiar análisis anterior si cambian los parámetros
            st.session_state.pop("vt_analisis_ia", None)

    # ── Resultados ────────────────────────────────────────────────────────────
    if "vt_resultado" not in st.session_state:
        return

    resultado = pd.DataFrame(st.session_state["vt_resultado"])
    params    = st.session_state.get("vt_params", {})

    # KPIs
    ventas_agrupadas = (
        resultado
        .groupby(["Fecha Pedido", "Categoría Tarjeta", "País"])["Ventas"]
        .sum()
        .reset_index()
    )
    ventas_agrupadas["Segmento"] = (
        ventas_agrupadas["Categoría Tarjeta"] + " · " + ventas_agrupadas["País"]
    )

    por_segmento  = ventas_agrupadas.groupby("Segmento")["Ventas"].sum()
    total_ventas  = resultado["Ventas"].sum()
    prom_diario   = resultado.groupby("Fecha Pedido")["Ventas"].sum().mean()
    mejor_seg     = por_segmento.idxmax()
    peor_seg      = por_segmento.idxmin()
    mejor_val     = por_segmento.max()
    peor_val      = por_segmento.min()

    st.divider()
    st.markdown(f"<h3 style='color:{C4};'>📊 Resumen del Pronóstico</h3>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    m1.metric("💰 Ventas Totales",    f"${total_ventas:,.0f}")
    m2.metric("📅 Promedio Diario",   f"${prom_diario:,.0f}")
    m3.metric("🏆 Mejor Segmento",    mejor_seg, f"${mejor_val:,.0f}")
    m4.metric("⚠️ Menor Segmento",    peor_seg,  f"${peor_val:,.0f}")

    # Gráfico
    st.markdown(f"<h3 style='color:{C4}; margin-top:24px;'>📉 Gráfico de Tendencia</h3>",
                unsafe_allow_html=True)

    paleta = [C1, C2, C3, C4, "#8884d8", "#82ca9d", "#ff7b72", "#ffa657"]
    fig = px.line(
        ventas_agrupadas, x="Fecha Pedido", y="Ventas", color="Segmento",
        title="Pronóstico de Ventas por Segmento",
        color_discrete_sequence=paleta,
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Tabla y descarga
    with st.expander("📋 Ver tabla de datos completa"):
        st.dataframe(resultado, use_container_width=True)

    csv_out = resultado.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Descargar CSV", data=csv_out,
                       file_name="pronostico_ventas.csv", mime="text/csv")

    # ── Agente IA ─────────────────────────────────────────────────────────────
    st.divider()

    if not st.session_state.get("agente_activo"):
        st.info("💡 Configura el **Agente de IA** en la página **Inicio** "
                "para obtener análisis estratégico del forecast.")
        return

    st.markdown(f"""
    <div style="border: 1px solid {C3}; border-radius: 14px;
                padding: 18px 22px; background: rgba(0,200,192,0.04); margin-bottom: 16px;">
        <h3 style="color:{C3}; margin: 0 0 6px 0;">🤖 Análisis Estratégico con Agente IA</h3>
        <p style="color:#aaa; margin:0; font-size:0.9rem;">
            El agente interpreta el forecast y genera recomendaciones comerciales accionables.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚀 Analizar Forecast con IA", type="secondary"):
        resumen = f"""
Período analizado  : {params.get('fecha_inicio')} al {params.get('fecha_fin')}
Categorías         : {', '.join(params.get('categorias', []))}
Países             : {', '.join(params.get('paises', []))}
Días proyectados   : {resultado['Fecha Pedido'].nunique()}
Combinaciones      : {len(params.get('categorias', [])) * len(params.get('paises', []))}

Totales:
  · Ventas totales proyectadas  : ${total_ventas:,.2f}
  · Promedio de ventas diario   : ${prom_diario:,.2f}

Segmentos:
  · Mejor segmento  : {mejor_seg} → ${mejor_val:,.2f} en el período
  · Menor segmento  : {peor_seg}  → ${peor_val:,.2f} en el período

Ventas por segmento (total del período):
{por_segmento.sort_values(ascending=False).to_string()}
"""
        import base64
        with open("images/Robot.gif", "rb") as _f:
            _gif_b64 = base64.b64encode(_f.read()).decode()
        _gif = st.empty()
        _gif.markdown(
            f'<img src="data:image/gif;base64,{_gif_b64}" width="120">',
            unsafe_allow_html=True,
        )
        with st.spinner("🤖 El agente está analizando el forecast... esto puede tomar unos minutos."):
            try:
                from agentes import ejecutar_agente_ventas
                analisis = ejecutar_agente_ventas(resumen, st.session_state["llm_config"])
                st.session_state["vt_analisis_ia"] = analisis
            except Exception as e:
                st.error(f"Error al ejecutar el agente: {e}")
                st.exception(e)
        _gif.empty()

    # Mostrar análisis persistido
    if "vt_analisis_ia" in st.session_state:
        analisis = st.session_state["vt_analisis_ia"]
        if analisis and analisis.strip():
            st.markdown(f"""
            <div style="border-left: 4px solid {C3}; padding: 4px 0 4px 16px; margin-top: 16px;">
                <h4 style="color:{C3};">Análisis del Agente</h4>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(analisis)
        else:
            st.warning("El agente no generó texto. Verificá que Ollama esté corriendo.")
