"""
streamlit_app.py
----------------
Punto de entrada principal de la aplicación.
Responsabilidades:
  · Configurar la página (page_config, CSS global)
  · Inicializar session_state (config IA)
  · Mostrar el sidebar y enrutar a la página correcta

Páginas:
  · pagina_inicio.py   → Bienvenida + configuración del Agente IA
  · pagina_abandono.py → Predicción de abandono (individual + lote)
  · pagina_ventas.py   → Pronóstico de ventas + análisis IA
"""

import streamlit as st

# IMPORTANTE: estas funciones deben estar en __main__ para que joblib pueda
# deserializar correctamente los modelos .pkl que las usan internamente.
from funciones_modelo import (
    random_noise,
    lag_features, lag_features_fn,
    roll_mean_features, roll_mean_features_fn,
    ewm_features, ewm_features_fn,
    create_date_features_manually,
)

# ── Configuración de página ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Aplicación de Predicciones",
    page_icon="images/growup.png",
    layout="wide",
)

# ── CSS global ────────────────────────────────────────────────────────────────
C1 = "#215895"
C2 = "#056d80"
C3 = "#00c8c0"
C4 = "#f9b62d"

st.markdown(f"""
<style>
/* ── Botones primarios ── */
button[data-testid="stBaseButton-primary"] {{
    background-color: {C2} !important;
    color: white !important;
    border-radius: 8px !important;
    border: none !important;
    font-weight: 600 !important;
}}
button[data-testid="stBaseButton-primary"]:hover {{
    background-color: {C3} !important;
    color: white !important;
}}

/* ── Botones secundarios ── */
button[data-testid="stBaseButton-secondary"] {{
    background-color: transparent !important;
    color: {C3} !important;
    border: 1px solid {C3} !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}}
button[data-testid="stBaseButton-secondary"]:hover {{
    background-color: {C3} !important;
    color: #000 !important;
}}

/* ── Tags de multiselect ── */
span[data-baseweb="tag"] {{
    background-color: {C2} !important;
    color: white !important;
}}

/* ── Slider thumb ── */
div[data-testid="stSliderThumbValue"] {{ color: {C1}; }}
div[role="slider"] {{ background-color: {C1}; }}

/* ── File uploader ── */
section[data-testid="stFileUploaderDropzone"] {{
    background-color: rgba(33,88,149,0.12);
    border: 2px dashed {C2};
    border-radius: 10px;
}}

/* ── Tabs ── */
button[data-baseweb="tab"][aria-selected="true"] {{
    color: {C3} !important;
    border-bottom: 2px solid {C3} !important;
}}

/* ── Métricas ── */
div[data-testid="stMetricValue"] {{
    font-size: 1.4rem !important;
    font-weight: 700 !important;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #0f1a2e 0%, #0d2137 100%);
}}

/* ── Quitar bordes de imágenes en sidebar ── */
[data-testid="stSidebar"] img {{
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}}

/* ── Quitar bordes rojos de elementos Streamlit ── */
[data-testid="stImage"] {{
    border: none !important;
}}

/* ── Expander ── */
details summary {{
    color: {C3} !important;
    font-weight: 600;
}}

/* ── Selectbox sidebar ── */
[data-testid="stSidebar"] .stSelectbox label {{
    display: none;
}}
</style>
""", unsafe_allow_html=True)

# ── Inicializar sesión ────────────────────────────────────────────────────────
# (carga config_ia.json → session_state si aún no existe)
import pagina_inicio
pagina_inicio.inicializar_sesion()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.image("images/Logo Grow Up Data Analytics.png", width=160)
st.sidebar.markdown("---")

# Indicador de estado del agente IA
if st.session_state.get("agente_activo"):
    cfg = st.session_state.get("llm_config", {})
    st.sidebar.markdown(f"""
    <div style="background:rgba(0,200,192,0.15); border:1px solid {C3};
                border-radius:8px; padding:8px 12px; font-size:0.82rem; color:{C3};">
        🤖 <strong>Agente IA activo</strong><br>
        <span style="color:#aaa;">{cfg.get('model','')}</span>
    </div>
    """, unsafe_allow_html=True)
else:
    st.sidebar.markdown(f"""
    <div style="background:rgba(249,182,45,0.1); border:1px solid {C4};
                border-radius:8px; padding:8px 12px; font-size:0.82rem; color:{C4};">
        ⚠️ <strong>Agente IA</strong> no configurado
    </div>
    """, unsafe_allow_html=True)

st.sidebar.markdown("---")

PAGINAS = {
    "🏠  Inicio":                     "inicio",
    "📉  Predicción de Abandono":     "abandono",
    "📈  Pronóstico de Ventas":       "ventas",
}

seleccion = st.sidebar.selectbox(
    "Navegación",
    list(PAGINAS.keys()),
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<p style='color:#666; font-size:0.78rem; text-align:center;'>GrowUp · Aplicación de Predicciones</p>",
    unsafe_allow_html=True,
)

# ── Enrutamiento ──────────────────────────────────────────────────────────────
pagina = PAGINAS[seleccion]

if pagina == "inicio":
    pagina_inicio.mostrar()

elif pagina == "abandono":
    import pagina_abandono
    pagina_abandono.mostrar()

elif pagina == "ventas":
    import pagina_ventas
    pagina_ventas.mostrar()
