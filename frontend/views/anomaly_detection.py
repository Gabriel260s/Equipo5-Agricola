"""Vista C: Detección de anomalías / OOD (UD8 VAE)."""
import numpy as np
import plotly.express as px
import streamlit as st
from PIL import Image

from backend.services.pipeline import RNAPBackendService
from frontend.components.ui_helpers import (
    ALLOWED_IMAGE_TYPES,
    format_class_name,
    list_test_sample_images,
    validate_and_load_image,
)


def render_anomaly_detection(backend: RNAPBackendService) -> None:
    st.title("Detección de anomalías (OOD)")
    st.markdown(
        "Evalúa si una fotografía pertenece a las clases conocidas por el sistema o si se trata "
        "de una imagen **fuera de distribución (OOD)** utilizando un Autoencoder Variacional (UD8)."
    )

    with st.expander("¿Qué significa una alerta OOD?", expanded=False):
        st.markdown(
            "- **Imagen dentro de distribución:** El VAE logra reconstruir las características de la hoja con un error bajo, "
            "lo que indica que se parece a las categorías conocidas durante el entrenamiento.\n"
            "- **Alerta OOD (fuera de distribución):** El puntaje de anomalía supera el umbral calibrado "
            "(percentil 95 de validación). Esto **no identifica una enfermedad específica**, sino que advierte "
            "que la imagen es atípica (por ejemplo, una plaga inédita, otro cultivo, desenfoque o iluminación extrema) "
            "y requiere revisión humana."
        )

    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        uploaded = st.file_uploader(
            "Sube una fotografía para evaluar anomalías (JPG, PNG o WEBP, máx. 10 MB)",
            type=ALLOWED_IMAGE_TYPES,
            key="ood_uploader",
        )
        image, err = validate_and_load_image(uploaded)
        if err:
            st.error(err)

        samples = list_test_sample_images(backend.root_dir, limit_per_class=2)
        if samples and image is None:
            with st.expander("O seleccionar una imagen real del conjunto de prueba"):
                st.caption(
                    "Nota: en el experimento UD8, 'Roya común' fue la clase inédita (OOD) no vista en entrenamiento."
                )
                sel_class = st.selectbox(
                    "Clase de prueba",
                    options=list(samples.keys()),
                    format_func=format_class_name,
                    key="ood_sample_class",
                )
                sel_path = st.selectbox(
                    "Archivo",
                    options=samples[sel_class],
                    format_func=lambda p: p.name,
                    key="ood_sample_file",
                )
                if st.checkbox("Usar imagen seleccionada del conjunto de prueba", key="ood_use_sample"):
                    image = Image.open(sel_path).convert("RGB")

        detect_clicked = st.button(
            "Evaluar anomalía (OOD)",
            type="primary",
            disabled=image is None,
            use_container_width=True,
        )

    with col_right:
        if image is not None:
            st.image(image, caption="Imagen a evaluar", use_container_width=True)
        else:
            st.markdown(
                """
                <div class="agro-card">
                    <h4>Sin imagen seleccionada</h4>
                    <p>Carga una fotografía o selecciona una muestra de prueba para calcular su puntuación de anomalía.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if detect_clicked and image is not None:
        with st.spinner("Evaluando con el VAE..."):
            res = backend.detect_anomaly(image)
            st.session_state["ood_result"] = res

    if "ood_result" in st.session_state:
        res = st.session_state["ood_result"]
        st.divider()
        st.subheader("Resultado de detección OOD")

        if not res.available:
            st.warning(res.message)
            if res.error:
                st.caption(f"Detalle técnico: {res.error}")
            return

        if res.error:
            st.error(f"{res.message} ({res.error})")
            return

        if res.is_anomaly:
            st.error(
                "**Alerta OOD detectada:** Esta imagen no coincide con las clases conocidas "
                "y no debe interpretarse como un diagnóstico de enfermedad confirmado."
            )
        else:
            st.success(
                "**Imagen dentro de distribución:** La apariencia es consistente con las clases conocidas."
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Estado OOD", "Anómala (OOD)" if res.is_anomaly else "Normal")
        m2.metric("Puntaje de anomalía", f"{res.anomaly_score:.3f}")
        m3.metric("Umbral calibrado (p95)", f"{res.threshold:.3f}")

        if res.known_classes:
            known_fmt = ", ".join(format_class_name(c) for c in res.known_classes)
            st.caption(f"Clases conocidas por el VAE: {known_fmt}")

        if res.original_resized is not None and res.reconstruction is not None:
            st.markdown("#### Reconstrucción del VAE de píxeles (128×128 px, solo ilustrativa)")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(
                    np.clip(res.original_resized, 0.0, 1.0),
                    caption="Imagen original (entrada al VAE)",
                    use_container_width=True,
                )
            with c2:
                st.image(
                    np.clip(res.reconstruction, 0.0, 1.0),
                    caption="Reconstrucción del VAE",
                    use_container_width=True,
                )
            with c3:
                if res.error_map is not None:
                    fig = px.imshow(
                        res.error_map,
                        color_continuous_scale="Inferno",
                        labels={"color": "Error MSE"},
                    )
                    fig.update_layout(
                        margin=dict(l=0, r=0, t=0, b=0),
                        height=250,
                        xaxis_visible=False,
                        yaxis_visible=False,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("Mapa de error (zonas donde falla la reconstrucción)")
