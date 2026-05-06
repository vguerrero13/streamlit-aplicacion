"""
agentes.py
----------
Agentes CrewAI con LLM configurado dinámicamente (Ollama local o en la nube).

NOTA: Los imports de crewai son lazy (dentro de cada función) para que si crewai
falla al cargar en el ejecutable empaquetado, el resto de la app siga funcionando.

Funciones exportadas:
  - ejecutar_agente_abandono(datos_abandono, llm_config) -> dict
  - ejecutar_agente_ventas(resumen_forecast, llm_config)  -> str
"""

import os

# Evitar que LiteLLM intente conectarse a OpenAI por defecto
os.environ.setdefault("OPENAI_API_KEY", "NA")
os.environ.setdefault("OPENAI_API_BASE", "http://localhost:11434")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extraer_texto(crew_output) -> str:
    """Extrae el texto plano del objeto CrewOutput de forma segura."""
    if hasattr(crew_output, "raw"):
        return crew_output.raw or ""
    if hasattr(crew_output, "output"):
        return crew_output.output or ""
    return str(crew_output)


def _crear_llm(config: dict):
    """Crea el LLM con la configuración del usuario (local o nube)."""
    from crewai import LLM
    return LLM(
        model=config.get("model", "ollama/mistral"),
        base_url=config.get("base_url", "http://localhost:11434"),
        api_key=config.get("api_key", "ollama"),
        temperature=0.3,
    )


# ── Agente de Abandono ────────────────────────────────────────────────────────

def ejecutar_agente_abandono(datos_abandono: dict, llm_config: dict) -> dict:
    """
    Predice el abandono con el modelo ML y genera análisis ejecutivo con IA.

    Retorna dict con:
      - prediccion : resultado del modelo ML
      - analisis   : texto markdown generado por el agente
    """
    from crewai import Agent, Task, Crew, Process
    from herramientas_agentes import predecir_abandono

    prediccion = predecir_abandono(datos_abandono)

    nivel    = prediccion.get("nivel_riesgo_abandono", "")
    etiq     = prediccion.get("etiqueta_abandono", "")
    prob     = prediccion.get("probabilidad_abandono")
    prob_str = f"{prob * 100:.1f}%" if prob is not None else "N/D"

    llm = _crear_llm(llm_config)

    agente = Agent(
        role="Especialista en Retención de Clientes Bancarios",
        goal="Analizar el perfil de riesgo del cliente y proponer un plan de retención ejecutivo.",
        backstory=(
            "Eres un experto en churn bancario con 10 años de experiencia en Latinoamérica. "
            "Combinas análisis de datos con estrategia comercial para generar planes de acción "
            "precisos que el equipo de ventas puede implementar de inmediato."
        ),
        verbose=True,
        llm=llm,
    )

    tarea = Task(
        description=f"""
Analiza el siguiente resultado del modelo de predicción de abandono bancario:

- **Predicción del modelo:** {etiq}
- **Probabilidad de abandono:** {prob_str}
- **Nivel de riesgo:** {nivel.upper()}
- **Perfil del cliente:** {datos_abandono}

Redacta un análisis ejecutivo estructurado con estos apartados usando bullets:

**🎯 Diagnóstico del Riesgo**
Explica qué significa este nivel de riesgo en términos de negocio y qué tan urgente es actuar.

**👤 Factores Críticos del Perfil**
Identifica los 3-4 factores del perfil del cliente que más influyen en este resultado y por qué.

**💼 Impacto Comercial**
Estima el impacto financiero y relacional si este cliente abandona (valor del cliente, efecto reputacional).

**✅ Plan de Acción Prioritario**
Lista 4-5 acciones concretas ordenadas por prioridad inmediata para retener al cliente.

**📅 Hoja de Ruta**
Define 3 pasos con plazos: hoy, en 1 semana y en 1 mes.
""",
        expected_output="Análisis ejecutivo estructurado con bullets sobre el riesgo de abandono del cliente.",
        agent=agente,
    )

    crew = Crew(
        agents=[agente],
        tasks=[tarea],
        process=Process.sequential,
        verbose=True,
    )

    return {
        "prediccion": prediccion,
        "analisis":   _extraer_texto(crew.kickoff()),
    }


# ── Agente de Ventas ──────────────────────────────────────────────────────────

def ejecutar_agente_ventas(resumen_forecast: str, llm_config: dict) -> str:
    """
    Genera análisis estratégico sobre el resumen de un forecast ya calculado.

    resumen_forecast : string con estadísticas del pronóstico (total, segmentos, etc.)
    Retorna          : texto markdown del análisis del agente
    """
    from crewai import Agent, Task, Crew, Process

    llm = _crear_llm(llm_config)

    agente = Agent(
        role="Analista Comercial de Tarjetas Bancarias en Latinoamérica",
        goal="Interpretar proyecciones de ventas y proponer estrategias comerciales accionables.",
        backstory=(
            "Eres un analista comercial senior con profundo conocimiento del mercado de tarjetas "
            "bancarias en Latinoamérica. Tu fortaleza es convertir datos de forecasting en "
            "estrategias claras que el equipo comercial puede ejecutar de inmediato."
        ),
        verbose=True,
        llm=llm,
    )

    tarea = Task(
        description=f"""
Analiza el siguiente pronóstico de ventas de tarjetas bancarias generado por un modelo de ML:

{resumen_forecast}

Redacta un análisis estratégico con estos apartados usando bullets:

**📈 Lectura del Pronóstico**
Interpreta el total proyectado y el comportamiento esperado del período en términos de negocio.

**🏆 Segmentos con Mayor Oportunidad**
Identifica los segmentos (categoría + país) con mejor proyección y explica por qué son prioritarios.

**⚠️ Segmentos que Requieren Atención**
Menciona qué segmentos proyectan menor rendimiento y posibles causas subyacentes.

**🎯 Estrategias Comerciales Recomendadas**
Lista 4-5 estrategias concretas para maximizar ventas en el período proyectado.

**📌 KPIs a Monitorear**
Define 3-4 indicadores clave que el equipo debe seguir de cerca durante el período.
""",
        expected_output="Análisis estratégico estructurado con bullets sobre el pronóstico de ventas.",
        agent=agente,
    )

    crew = Crew(
        agents=[agente],
        tasks=[tarea],
        process=Process.sequential,
        verbose=True,
    )

    return _extraer_texto(crew.kickoff())
