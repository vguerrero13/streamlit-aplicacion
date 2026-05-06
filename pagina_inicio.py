"""
pagina_inicio.py
----------------
Pantalla de bienvenida + configuración del Agente de IA (Ollama local o nube).

Estrategia multi-usuario (Streamlit Cloud):
  · La config se guarda SOLO en st.session_state → cada usuario tiene la suya.
  · Si el dueño de la app configuró st.secrets["llm"], se usa como valores por
    defecto para pre-rellenar el formulario (los usuarios pueden sobreescribirlos).
  · No se escribe ningún archivo en disco.

Para pre-configurar defaults en Streamlit Cloud, agregar en App Settings → Secrets:
    [llm]
    base_url = "https://api.groq.com/openai/v1"
    model    = "groq/llama-3.3-70b-versatile"
    api_key  = "tu-api-key"
"""

import streamlit as st

# ── Colores de marca ──────────────────────────────────────────────────────────
C1 = "#215895"   # Azul oscuro
C2 = "#056d80"   # Teal
C3 = "#00c8c0"   # Cyan
C4 = "#f9b62d"   # Dorado


# ── Config helpers ────────────────────────────────────────────────────────────

def _defaults_desde_secrets() -> dict:
    """Lee los valores por defecto desde st.secrets si están configurados."""
    try:
        llm = st.secrets["llm"]
        return {
            "base_url": llm.get("base_url", ""),
            "model":    llm.get("model", "ollama/gpt-oss:120b"),
            "api_key":  llm.get("api_key", ""),
        }
    except Exception:
        return {"base_url": "", "model": "ollama/gpt-oss:120b", "api_key": ""}


def inicializar_sesion():
    """Llama esta función al inicio de cada ejecución para hidratar session_state.
    Cada usuario obtiene su propia configuración aislada por sesión.
    """
    if "llm_config" not in st.session_state:
        config = _defaults_desde_secrets()
        st.session_state["llm_config"]    = config
        st.session_state["agente_activo"] = bool(config.get("base_url", "").strip())


# ── Página principal ──────────────────────────────────────────────────────────

def mostrar():
    inicializar_sesion()

    # ── Hero banner ───────────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, {C1} 0%, {C2} 60%, {C3} 100%);
                padding: 36px 32px; border-radius: 18px; margin-bottom: 28px; text-align: center;">
        <h1 style="color: white; margin: 0; font-size: 2.3rem; font-weight: 700;">
            🏦 Aplicación de Predicciones
        </h1>
        <p style="color: rgba(255,255,255,0.88); margin: 10px 0 0 0; font-size: 1.15rem;">
            Machine Learning + Agentes de IA para análisis bancario inteligente
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Tarjetas de modelos ───────────────────────────────────────────────────
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown(f"""
        <div style="border: 2px solid {C1}; border-radius: 14px; padding: 22px;
                    background: rgba(33,88,149,0.08); min-height: 180px;">
            <h3 style="color: {C1}; margin: 0 0 10px 0;">📉 Predicción de Abandono</h3>
            <p style="margin: 0 0 12px 0; color: #121212; font-size: 0.95rem;">
                Identifica clientes con riesgo de abandono bancario usando Random Forest.
            </p>
            <ul style="margin: 0; padding-left: 18px; color: #303030; font-size: 0.9rem; line-height: 1.9;">
                <li>Análisis individual con formulario</li>
                <li>Análisis por lote cargando CSV</li>
                <li>Agente de IA integrado en predicción individual</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div style="border: 2px solid {C2}; border-radius: 14px; padding: 22px;
                    background: rgba(5,109,128,0.08); min-height: 180px;">
            <h3 style="color: {C2}; margin: 0 0 10px 0;">📈 Pronóstico de Ventas</h3>
            <p style="margin: 0 0 12px 0; color: #121212; font-size: 0.95rem;">
                Proyecta ventas por tarjeta, país y período usando XGBoost.
            </p>
            <ul style="margin: 0; padding-left: 18px; color: #303030; font-size: 0.9rem; line-height: 1.9;">
                <li>Múltiples combinaciones de segmentos</li>
                <li>Gráfico de tendencia temporal</li>
                <li>Análisis estratégico de IA sobre el forecast</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()

    # ── Configuración del Agente IA ───────────────────────────────────────────
    st.markdown(f"""
    <h2 style="color: {C3}; margin-bottom: 6px;">⚙️ Configuración del Agente de IA</h2>
    <p style="color: #aaa; margin-bottom: 16px;">
        Conecta la app a Ollama (local o en la nube) para activar los análisis de IA.
        Si no configuras la conexión, la app funciona igual pero <strong>sin análisis de IA</strong>.
    </p>
    """, unsafe_allow_html=True)

    # Estado actual
    agente_activo = st.session_state.get("agente_activo", False)
    if agente_activo:
        cfg = st.session_state["llm_config"]
        st.success(
            f"✅ **Agente activo** — Modelo: `{cfg.get('model', '')}` | URL: `{cfg.get('base_url', '')}`"
        )
    else:
        st.warning(
            "⚠️ **Agente de IA no configurado.** "
            "La app funciona solo con predicciones de ML."
        )

    # Formulario de configuración
    with st.expander(
        "🔧 Configurar conexión" if not agente_activo else "🔧 Editar configuración",
        expanded=not agente_activo
    ):
        st.markdown(f"""
        <div style="background: rgba(0,200,192,0.06); border-left: 3px solid {C3};
                    padding: 12px 16px; border-radius: 6px; margin-bottom: 16px; font-size: 0.9rem;">
            <strong style="color: {C3};">Opciones de conexión disponibles:</strong><br><br>
            ☁️ <strong>Ollama Cloud (recomendado):</strong>
                URL <code>https://ollama.com</code> · Modelo <code>ollama/gpt-oss:120b</code> · API Key de ollama.com<br><br>
            🖥️ <strong>Local (Ollama instalado en tu PC):</strong>
                URL <code>http://localhost:11434</code> · Modelo <code>ollama/mistral</code> · API Key <code>ollama</code><br><br>
            ☁️ <strong>Groq (free tier):</strong>
                URL <code>https://api.groq.com/openai/v1</code> · Modelo <code>groq/mixtral-8x7b-32768</code> · API Key de groq.com<br><br>
            ☁️ <strong>OpenRouter (free tier):</strong>
                URL <code>https://openrouter.ai/api/v1</code> · Modelo <code>openrouter/mistralai/mistral-7b-instruct:free</code>
        </div>
        """, unsafe_allow_html=True)

        cfg_actual = st.session_state.get("llm_config", {})

        url_input = st.text_input(
            "🌐 URL del servidor",
            value=cfg_actual.get("base_url", ""),
            placeholder="http://localhost:11434",
            help="URL base de la API. Déjala vacía para deshabilitar los agentes.",
        )
        model_input = st.text_input(
            "🤖 Nombre del modelo",
            value=cfg_actual.get("model", "ollama/gpt-oss:120b"),
            placeholder="ollama/mistral",
            help="Formato: proveedor/modelo  (ej: ollama/mistral · groq/mixtral-8x7b-32768)",
        )
        key_input = st.text_input(
            "🔑 API Key",
            value=cfg_actual.get("api_key", ""),
            placeholder="ollama  (para uso local) · tu-api-key  (para la nube)",
            type="password",
            help="Para Ollama local usa 'ollama'. Para servicios en nube ingresa tu clave.",
        )

        btn_col1, btn_col2, _ = st.columns([1.5, 1.5, 3])

        with btn_col1:
            if st.button("💾 Guardar", type="primary", use_container_width=True):
                nueva = {
                    "base_url": url_input.strip(),
                    "model":    model_input.strip() or "ollama/mistral",
                    "api_key":  key_input.strip() or "ollama",
                }
                st.session_state["llm_config"]    = nueva
                st.session_state["agente_activo"] = bool(url_input.strip())
                if url_input.strip():
                    st.success("✅ Configuración guardada. Agentes de IA activados.")
                else:
                    st.info("ℹ️ Sin URL configurada. La app funciona sin agentes de IA.")
                st.rerun()

        with btn_col2:
            if st.button("🗑️ Desactivar IA", use_container_width=True):
                vacia = {"base_url": "", "model": "ollama/gpt-oss:120b", "api_key": ""}
                st.session_state["llm_config"]    = vacia
                st.session_state["agente_activo"] = False
                st.rerun()

    # ── Instrucciones de uso ──────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"<h3 style='color: {C4};'>🚀 ¿Cómo usar la aplicación?</h3>", unsafe_allow_html=True)

    pasos = [
        ("1", C1, "Configura la conexión de IA", "Completa los campos de arriba si querés análisis con agentes. Si no, la app funciona igual con solo ML."),
        ("2", C2, "Selecciona un modelo en el menú lateral", "Elige entre Predicción de Abandono o Pronóstico de Ventas según tu necesidad."),
        ("3", C3, "Ingresa los datos y presiona el botón", "En abandono: usa el formulario individual o sube un CSV. En ventas: define el período y segmentos."),
        ("4", C4, "Revisa los resultados", "Verás las métricas del modelo ML y, si la IA está configurada, el análisis ejecutivo del agente."),
    ]

    cols = st.columns(4, gap="medium")
    for col, (num, color, titulo, desc) in zip(cols, pasos):
        with col:
            st.markdown(f"""
            <div style="border: 1px solid {color}; border-radius: 12px; padding: 16px;
                        background: rgba(255,255,255,0.02); text-align: center; min-height: 150px;">
                <div style="font-size: 1.8rem; color: {color}; font-weight: 700;">{num}</div>
                <div style="font-weight: 600; color: {color}; margin: 6px 0; font-size: 0.9rem;">{titulo}</div>
                <div style="color: #aaa; font-size: 0.82rem; line-height: 1.4;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
