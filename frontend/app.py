"""Aplicación principal de Streamlit: AgroVision (Capa 3 — Presentación)."""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402

from backend.services.pipeline import RNAPBackendService  # noqa: E402
from frontend.components.ui_helpers import inject_custom_css  # noqa: E402
from frontend.views.anomaly_detection import render_anomaly_detection  # noqa: E402
from frontend.views.evaluation import render_evaluation  # noqa: E402
from frontend.views.home import render_home  # noqa: E402
from frontend.views.leaf_diagnosis import render_leaf_diagnosis  # noqa: E402
from frontend.views.water_forecast import render_water_forecast  # noqa: E402

PAGES = [
    "Inicio",
    "Diagnóstico foliar",
    "Detección de anomalías",
    "Pronóstico hídrico",
    "Resultados y evaluación",
]


@st.cache_resource(show_spinner="Inicializando servicios de modelos...")
def get_backend_service() -> RNAPBackendService:
    return RNAPBackendService(root_dir=ROOT_DIR)


def main() -> None:
    st.set_page_config(
        page_title="AgroVision — Vigilancia Agrícola",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
        st.session_state["nav_page"] = "Inicio"

    backend = get_backend_service()

    with st.sidebar:
        st.markdown("## 🌱 AgroVision")
        st.caption("Equipo 5 — Redes Neuronales y Aprendizaje Profundo")
        st.divider()

        st.radio(
            "Navegación",
            options=PAGES,
            key="nav_page",
        )

        st.divider()
        st.markdown("**Resumen del backend**")
        statuses = backend.get_system_status()
        ready_count = sum(1 for s in statuses.values() if s.available)
        st.caption(f"Módulos activos: {ready_count} / {len(statuses)}")
        for s in statuses.values():
            icon = "🟢" if s.available else ("🔴" if s.status == "error" else "🟡")
            st.caption(f"{icon} {s.unit}: {s.name}")

        st.divider()
        st.warning(
            "**Aviso ético.** AgroVision apoya al agrónomo, no lo reemplaza. "
            "Se entrenó con fotos de laboratorio y no se ha validado en campo. "
            "La alerta de anomalía solo sugiere revisar la hoja. "
            "La ET0 es de referencia para un solo punto del Valle de Comayagua.",
            icon="⚠️",
        )

    page = st.session_state["nav_page"]
    if page == "Inicio":
        render_home(backend)
    elif page == "Diagnóstico foliar":
        render_leaf_diagnosis(backend)
    elif page == "Detección de anomalías":
        render_anomaly_detection(backend)
    elif page == "Pronóstico hídrico":
        render_water_forecast(backend)
    elif page == "Resultados y evaluación":
        render_evaluation(backend)


if __name__ == "__main__":
    main()
