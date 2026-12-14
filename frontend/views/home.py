"""Vista A: Inicio / Dashboard de AgroVision."""
import streamlit as st

from backend.services.pipeline import RNAPBackendService
from frontend.components.ui_helpers import render_status_badge


def _navigate_to(page: str) -> None:
    st.session_state["nav_page"] = page


def render_home(backend: RNAPBackendService) -> None:
    st.title("AgroVision — Vigilancia Agrícola y Pronóstico Hídrico")
    st.markdown(
        "Plataforma inteligente para apoyar la detección temprana de enfermedades foliares, "
        "identificar imágenes atípicas fuera de distribución y pronosticar la evapotranspiración "
        "de referencia (**ET0**) a 7 días."
    )

    st.markdown("### Módulos principales")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="agro-card">
                <h4>Diagnóstico foliar</h4>
                <p>Clasifica fotografías de hojas de maíz en enfermedades conocidas
                (mancha gris, roya común, tizón norteño o hoja sana) y muestra mapas Grad-CAM.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Ir a Diagnóstico foliar",
            use_container_width=True,
            key="go_leaf",
            on_click=_navigate_to,
            args=("Diagnóstico foliar",),
        )

        st.markdown(
            """
            <div class="agro-card" style="margin-top: 1rem;">
                <h4>Pronóstico hídrico (7 días)</h4>
                <p>Analiza los últimos 30 días de variables meteorológicas para proyectar
                la evapotranspiración (ET0) de la próxima semana mediante redes recurrentes.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Ir a Pronóstico hídrico",
            use_container_width=True,
            key="go_water",
            on_click=_navigate_to,
            args=("Pronóstico hídrico",),
        )

    with col2:
        st.markdown(
            """
            <div class="agro-card">
                <h4>Detección de anomalías (OOD)</h4>
                <p>Evalúa con un Autoencoder Variacional (VAE) si una fotografía es atípica
                o corresponde a una condición no vista durante el entrenamiento.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Ir a Detección de anomalías",
            use_container_width=True,
            key="go_ood",
            on_click=_navigate_to,
            args=("Detección de anomalías",),
        )

        st.markdown(
            """
            <div class="agro-card" style="margin-top: 1rem;">
                <h4>Resultados y evaluación</h4>
                <p>Consulta las métricas experimentales reales de los modelos entrenados,
                curvas de entrenamiento y tablas comparativas.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Ir a Resultados y evaluación",
            use_container_width=True,
            key="go_eval",
            on_click=_navigate_to,
            args=("Resultados y evaluación",),
        )

    st.divider()
    st.markdown("### Estado de los modelos del sistema")
    statuses = backend.get_system_status()
    cols = st.columns(2)
    for idx, status in enumerate(statuses.values()):
        with cols[idx % 2]:
            badge = render_status_badge(status.status)
            st.markdown(
                f"""
                <div class="agro-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <strong>{status.name} ({status.unit})</strong>
                        {badge}
                    </div>
                    <p style="margin:0.45rem 0 0 0; font-size:0.9rem; color:#495057;">
                        {status.detail}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
