"""Vista B: Diagnóstico foliar (UD6 CNN + Grad-CAM y UD7 Transfer Learning / LoRA)."""
import plotly.express as px
import streamlit as st
from PIL import Image

from backend.schemas.responses import ClassificationResponse
from backend.services.pipeline import RNAPBackendService
from frontend.components.ui_helpers import (
    ALLOWED_IMAGE_TYPES,
    format_class_name,
    list_test_sample_images,
    validate_and_load_image,
)


def _render_single_classification(res: ClassificationResponse) -> None:
    if not res.available:
        st.warning(res.message)
        if res.error:
            st.caption(f"Detalle técnico: {res.error}")
        return

    if res.error:
        st.error(f"{res.message} ({res.error})")
        return

    c1, c2 = st.columns(2)
    c1.metric("Diagnóstico estimado", format_class_name(res.predicted_class))
    conf_pct = f"{res.confidence * 100:.1f}%" if res.confidence is not None else "N/D"
    c2.metric("Nivel de confianza", conf_pct)
    st.caption(f"Modelo utilizado: {res.model_used}")

    if res.probabilities:
        labels = [format_class_name(k) for k in res.probabilities.keys()]
        probs = [v * 100.0 for v in res.probabilities.values()]
        fig = px.bar(
            x=probs,
            y=labels,
            orientation="h",
            labels={"x": "Probabilidad (%)", "y": "Clase"},
            title="Distribución de probabilidades por clase",
        )
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    if res.gradcam is not None:
        st.markdown("**Mapa de atención (Grad-CAM)**")
        st.image(res.gradcam, caption="Regiones relevantes para la predicción", use_container_width=True)
    else:
        st.info("El mapa Grad-CAM no está disponible para este modelo.")


def render_leaf_diagnosis(backend: RNAPBackendService) -> None:
    st.title("Diagnóstico foliar")
    st.markdown(
        "Sube una fotografía de una hoja de cultivo para identificar posibles enfermedades "
        "mediante los modelos de clasificación visual."
    )

    statuses = backend.get_system_status()
    ud6_ready = statuses["cnn_ud6"].available
    ud7_ready = statuses["transfer_ud7"].available

    if not ud6_ready and not ud7_ready:
        st.info(
            "Los modelos clasificadores de la **UD6 (CNN propia + Grad-CAM)** y **UD7 (Transfer Learning / LoRA)** "
            "se encuentran pendientes de integración en el repositorio. Puedes probar la carga y validación "
            "de imágenes desde aquí; cuando los modelos estén disponibles, los resultados aparecerán automáticamente."
        )

    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        uploaded = st.file_uploader(
            "Selecciona una fotografía de hoja (JPG, PNG o WEBP, máx. 10 MB)",
            type=ALLOWED_IMAGE_TYPES,
            key="leaf_uploader",
        )
        image, err = validate_and_load_image(uploaded)
        if err:
            st.error(err)

        samples = list_test_sample_images(backend.root_dir, limit_per_class=2)
        if samples and image is None:
            with st.expander("O seleccionar una imagen real del conjunto de prueba"):
                sel_class = st.selectbox(
                    "Clase de prueba",
                    options=list(samples.keys()),
                    format_func=format_class_name,
                    key="leaf_sample_class",
                )
                sel_path = st.selectbox(
                    "Archivo",
                    options=samples[sel_class],
                    format_func=lambda p: p.name,
                    key="leaf_sample_file",
                )
                if st.checkbox("Usar imagen seleccionada del conjunto de prueba", key="leaf_use_sample"):
                    image = Image.open(sel_path).convert("RGB")

        model_option = st.radio(
            "Modo de clasificación",
            options=[
                "Automático (mejor disponible)",
                "CNN propia (UD6)",
                "Transfer Learning / LoRA (UD7)",
                "Comparar UD6 vs UD7",
            ],
            key="leaf_model_mode",
        )

        analyze_clicked = st.button(
            "Analizar hoja",
            type="primary",
            disabled=image is None,
            use_container_width=True,
        )

    with col_right:
        if image is not None:
            st.image(image, caption="Vista previa de la imagen cargada", use_container_width=True)
        else:
            st.markdown(
                """
                <div class="agro-card">
                    <h4>Sin imagen seleccionada</h4>
                    <p>Carga una fotografía en el panel izquierdo para previsualizarla y ejecutar el diagnóstico.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if analyze_clicked and image is not None:
        with st.spinner("Ejecutando análisis foliar..."):
            if model_option == "Comparar UD6 vs UD7":
                results = backend.compare_classifiers(image)
                st.session_state["leaf_result"] = ("compare", results)
            else:
                mode_map = {
                    "Automático (mejor disponible)": "auto",
                    "CNN propia (UD6)": "cnn",
                    "Transfer Learning / LoRA (UD7)": "transfer",
                }
                res = backend.analyze_leaf(image, model_name=mode_map[model_option])
                st.session_state["leaf_result"] = ("single", res)
            st.session_state["leaf_ood"] = backend.detect_anomaly(image)  # para la fusión tardía

    if "leaf_result" in st.session_state:
        st.divider()
        st.subheader("Resultado del diagnóstico")
        kind, payload = st.session_state["leaf_result"]
        if kind == "single":
            _render_single_classification(payload)
        else:
            c_ud6, c_ud7 = st.columns(2)
            with c_ud6:
                st.markdown("#### CNN propia (UD6)")
                _render_single_classification(payload["cnn_ud6"])
            with c_ud7:
                st.markdown("#### Transfer Learning / LoRA (UD7)")
                _render_single_classification(payload["transfer_ud7"])
