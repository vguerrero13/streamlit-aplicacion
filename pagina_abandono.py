"""
pagina_abandono.py
------------------
Página de predicción de abandono de cliente.
  · Tab 1 — Análisis Individual: formulario + predicción ML + agente IA (si configurado)
  · Tab 2 — Análisis por Lote:  carga CSV + predicción en batch (sin IA)
"""

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# ── Colores de marca ──────────────────────────────────────────────────────────
C1 = "#215895"
C2 = "#056d80"
C3 = "#00c8c0"
C4 = "#f9b62d"


# ── Carga del modelo ──────────────────────────────────────────────────────────

@st.cache_resource
def _cargar_modelo():
    return joblib.load("models/pipeline_modelo_abandono.pkl")


# ── UI helpers ────────────────────────────────────────────────────────────────

def _colores_riesgo(nivel: str):
    """Devuelve (icono, color_borde, color_fondo) según nivel de riesgo."""
    return {
        "alto":  ("🔴", "#ff4444", "rgba(255,68,68,0.08)"),
        "medio": ("🟡", "#ffaa00", "rgba(255,170,0,0.08)"),
        "bajo":  ("🟢", "#00cc66", "rgba(0,204,102,0.08)"),
    }.get(nivel, ("⚪", "#888888", "rgba(136,136,136,0.08)"))


def _card_resultado(pred: dict):
    """Renderiza la tarjeta con el resultado de la predicción ML."""
    nivel    = pred.get("nivel_riesgo_abandono", "")
    etiq     = pred.get("etiqueta_abandono", "")
    prob     = pred.get("probabilidad_abandono")
    prob_str = f"{prob * 100:.1f}%" if prob is not None else "N/D"
    icono, color_borde, color_fondo = _colores_riesgo(nivel)

    st.markdown(f"""
    <div style="background: {color_fondo}; border-left: 5px solid {color_borde};
                padding: 20px 24px; border-radius: 12px; margin: 16px 0;">
        <div style="display: flex; align-items: center; gap: 16px; flex-wrap: wrap;">
            <span style="font-size: 2.4rem;">{icono}</span>
            <div>
                <div style="font-size: 1.7rem; font-weight: 700; color: {color_borde};">
                    {etiq}
                </div>
                <div style="color: {color_borde}; font-size: 0.95rem; margin-top: 6px;">
                    Nivel de riesgo: <strong>{nivel.upper()}</strong>
                    &nbsp;·&nbsp;
                    Probabilidad de abandono: <strong>{prob_str}</strong>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _card_agente(analisis: str):
    """Renderiza la tarjeta con el análisis del agente de IA."""
    if not analisis or not analisis.strip():
        st.warning("⚠️ El agente no generó texto. Verificá que Ollama esté corriendo.")
        return

    st.markdown(f"""
    <div style="border: 1px solid {C3}; border-radius: 14px;
                padding: 6px 22px 20px 22px; margin-top: 24px;
                background: rgba(0,200,192,0.04);">
        <h3 style="color: {C3}; margin: 16px 0 4px 0;">🤖 Análisis del Agente de IA</h3>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(analisis)


# ── Tab Individual ────────────────────────────────────────────────────────────

def _tab_individual(pipeline):
    st.markdown(f"<p style='color:{C3}; font-size:0.92rem; margin-bottom:18px;'>"
                "Complete los datos del cliente y presione <strong>Predecir</strong>. "
                "Si el Agente de IA está configurado, el análisis aparecerá automáticamente.</p>",
                unsafe_allow_html=True)

    # ── Formulario ────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown(f"<p style='color:{C4}; font-weight:600; margin-bottom:4px;'>📋 Información Personal</p>",
                    unsafe_allow_html=True)
        edad              = st.slider("Edad del Cliente", 18, 100, 35, key="ind_edad")
        genero            = st.selectbox("Género", ["Masculino", "Femenino"], key="ind_gen")
        personas_cargo    = st.slider("Personas a Cargo", 0, 10, 0, key="ind_pc")
        nivel_educativo   = st.selectbox("Nivel Educativo",
                                         ["Secundaria", "Graduado", "Sin Educación",
                                          "Desconocido", "Universidad", "Postgrado", "Doctorado"],
                                         key="ind_edu")
        estado_civil      = st.selectbox("Estado Civil", ["Casado", "Soltero", "Desconocido"], key="ind_ec")
        rango_ingresos    = st.selectbox("Rango de Ingresos",
                                         ["$60K - $80K", "Menos de $40K", "$80K - $120K",
                                          "$40K - $60K", "Más de $120K", "Desconocido"],
                                         key="ind_ri")
        categoria_tarjeta = st.selectbox("Categoría Tarjeta",
                                         ["Azul", "Plata", "Oro", "Platino"], key="ind_cat")
        antiguedad_cuenta = st.number_input("Antigüedad de la Cuenta (meses)", 1, 120, 12, key="ind_ant")

    with col2:
        st.markdown(f"<p style='color:{C4}; font-weight:600; margin-bottom:4px;'>🏦 Actividad Bancaria</p>",
                    unsafe_allow_html=True)
        total_productos   = st.number_input("Total de Productos Bancarios", 1, 10, 3, key="ind_prod")
        meses_inactivos   = st.number_input("Meses Inactivos en el Último Año", 0, 12, 1, key="ind_mi")
        frecuencia        = st.number_input("Frecuencia de Contacto con el Banco", 0, 10, 2, key="ind_fr")

    with col3:
        st.markdown(f"<p style='color:{C4}; font-weight:600; margin-bottom:4px;'>💳 Información de Crédito</p>",
                    unsafe_allow_html=True)
        limite_credito    = st.number_input("Límite de Crédito", 0.0, value=5000.0, key="ind_lc")
        saldo_pendiente   = st.number_input("Saldo Pendiente de Tarjeta", 0.0, value=1000.0, key="ind_sp")
        promedio_credito  = st.number_input("Promedio de Crédito Disponible", 0.0, value=4000.0, key="ind_pcd")
        monto_tx          = st.number_input("Monto Total de Transacciones", 0.0, value=500.0, key="ind_mt")
        numero_tx         = st.number_input("Número Total de Transacciones", 0, value=20, key="ind_nt")
        pct_uso           = st.number_input("Porcentaje de Uso de Crédito", 0.0, 1.0, 0.5,
                                            step=0.01, key="ind_pu")

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍 Predecir", type="primary"):
        datos = {
            "Edad Cliente":                    edad,
            "Genero":                          genero,
            "Cant. Personas a Cargo":          personas_cargo,
            "Nivel Educativo":                 nivel_educativo,
            "Estado Civil":                    estado_civil,
            "Rango Ingresos":                  rango_ingresos,
            "Categoria Tarjeta":               categoria_tarjeta,
            "Antiguedad Cuenta":               antiguedad_cuenta,
            "Total Productos Bancarios":       total_productos,
            "Meses Inactivos Ultimo Año":      meses_inactivos,
            "Frecuencia de Contacto al Banco": frecuencia,
            "Limite Credito":                  limite_credito,
            "Saldo Pendiente Tarjeta":         saldo_pendiente,
            "Promedio Credito Disponible":     promedio_credito,
            "Monto Total Transacciones":       monto_tx,
            "Numero Total Transacciones":      numero_tx,
            "Porcentaje Uso Credito":          pct_uso,
        }

        agente_activo = st.session_state.get("agente_activo", False)
        llm_config    = st.session_state.get("llm_config", {})

        if agente_activo:
            import base64
            with open("images/Robot.gif", "rb") as _f:
                _gif_b64 = base64.b64encode(_f.read()).decode()
            _gif = st.empty()
            _gif.markdown(
                f'<img src="data:image/gif;base64,{_gif_b64}" width="120">',
                unsafe_allow_html=True,
            )
            with st.spinner("🤖 Prediciendo y generando análisis con el Agente de IA..."):
                try:
                    from agentes import ejecutar_agente_abandono
                    resultado = ejecutar_agente_abandono(datos, llm_config)
                    st.session_state["ab_pred"]    = resultado["prediccion"]
                    st.session_state["ab_analisis"] = resultado["analisis"]
                except Exception as e:
                    # Fallback: solo ML
                    pred_raw = pipeline.predict(pd.DataFrame([datos]))[0]
                    st.session_state["ab_pred"] = {
                        "prediccion_abandono":    int(pred_raw),
                        "etiqueta_abandono":      "No Abandona" if int(pred_raw) == 1 else "Abandona",
                        "nivel_riesgo_abandono":  "bajo" if int(pred_raw) == 1 else "alto",
                        "probabilidad_abandono":  None,
                    }
                    st.session_state["ab_analisis"] = None
                    st.warning(f"⚠️ El agente no pudo ejecutarse (solo ML): {e}")
            _gif.empty()
        else:
            pred_raw = pipeline.predict(pd.DataFrame([datos]))[0]
            try:
                prob = float(pipeline.predict_proba(pd.DataFrame([datos]))[0][0])
                nivel = "alto" if prob >= 0.7 else "medio" if prob >= 0.4 else "bajo"
            except Exception:
                prob  = None
                nivel = "bajo" if int(pred_raw) == 1 else "alto"

            st.session_state["ab_pred"] = {
                "prediccion_abandono":   int(pred_raw),
                "etiqueta_abandono":     "No Abandona" if int(pred_raw) == 1 else "Abandona",
                "nivel_riesgo_abandono": nivel,
                "probabilidad_abandono": prob,
            }
            st.session_state["ab_analisis"] = None

    # ── Mostrar resultados persistidos ────────────────────────────────────────
    if "ab_pred" in st.session_state:
        st.divider()
        st.markdown("### 📊 Resultado de la Predicción")
        _card_resultado(st.session_state["ab_pred"])

        analisis = st.session_state.get("ab_analisis")
        if analisis:
            _card_agente(analisis)
        elif st.session_state.get("agente_activo") is False:
            st.info("💡 Configura el Agente de IA en **Inicio** para obtener análisis detallado.")


# ── Tab Lote ──────────────────────────────────────────────────────────────────

def _tab_lote(pipeline):
    st.info("📁 Sube un CSV con los datos de múltiples clientes. "
            "El análisis de IA **no se aplica** en modo lote.", icon="ℹ️")

    uploaded = st.file_uploader("Seleccione un archivo CSV", type=["csv"])

    if uploaded is not None:
        data = pd.read_csv(uploaded)

        st.markdown("#### Vista previa de los datos")
        st.dataframe(data.head(), use_container_width=True)

        with st.spinner("Generando predicciones..."):
            preds = pipeline.predict(data)
            data["Predicción"] = preds
            data["Predicción"] = data["Predicción"].map({1: "No Abandona", 0: "Abandona"})

        col_g, col_t = st.columns([1, 1], gap="large")

        with col_g:
            counts = data["Predicción"].value_counts().reset_index()
            counts.columns = ["Predicción", "Cantidad"]
            fig = px.pie(
                counts, values="Cantidad", names="Predicción",
                title="Distribución de Predicciones",
                color_discrete_map={"No Abandona": C3, "Abandona": "#ff4444"},
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_t:
            st.markdown("#### Resultados (primeros 20)")
            cols_show = ["Predicción"] + [c for c in data.columns if c != "Predicción"]
            st.dataframe(data[cols_show].head(20), use_container_width=True)

        csv_out = data.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Descargar CSV con predicciones",
            data=csv_out,
            file_name="predicciones_abandono.csv",
            mime="text/csv",
            type="primary",
        )


# ── Entrada principal de la página ────────────────────────────────────────────

def mostrar():
    pipeline = _cargar_modelo()

    # Header
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, {C1}, {C2});
                padding: 24px 28px; border-radius: 14px; margin-bottom: 20px;">
        <h2 style="color: white; margin: 0;">📉 Predicción de Abandono de Cliente</h2>
        <p style="color: rgba(255,255,255,0.8); margin: 6px 0 0 0;">
            Modelo Random Forest · Análisis individual con Agente IA · Análisis por lote (CSV)
        </p>
    </div>
    """, unsafe_allow_html=True)

    tab_ind, tab_lote = st.tabs(["🧑 Análisis Individual + IA", "📁 Análisis por Lote (CSV)"])

    with tab_ind:
        _tab_individual(pipeline)

    with tab_lote:
        _tab_lote(pipeline)
