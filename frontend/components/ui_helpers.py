"""Componentes reutilizables de interfaz para AgroVision."""
from pathlib import Path
from typing import Optional

import streamlit as st
from PIL import Image, UnidentifiedImageError

MAX_IMAGE_MB = 10
ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]

CLASS_LABELS = {
    "mancha_gris": "Mancha gris (Cercospora)",
    "roya_comun": "Roya común",
    "tizon_norteno": "Tizón norteño",
    "sana": "Hoja sana",
}


def format_class_name(raw_name: Optional[str]) -> str:
    if not raw_name:
        return "Desconocida"
    return CLASS_LABELS.get(raw_name, raw_name.replace("_", " ").capitalize())


def inject_custom_css() -> None:
    """Aplica estilos limpios y modernos a la aplicación."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .agro-card {
            background-color: rgba(128, 128, 128, 0.08);  /* gris transparente: sigue el tema claro u oscuro */
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }
        .agro-card h4 {
            margin: 0 0 0.4rem 0;
        }
        .agro-badge-ready {
            display: inline-block;
            background-color: #d8f3dc;
            color: #1b4332;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .agro-badge-pending {
            display: inline-block;
            background-color: #fff3cd;
            color: #7c5800;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .agro-badge-error {
            display: inline-block;
            background-color: #f8d7da;
            color: #842029;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(status: str) -> str:
    if status == "ready":
        return '<span class="agro-badge-ready">Disponible</span>'
    if status == "error":
        return '<span class="agro-badge-error">Error de carga</span>'
    return '<span class="agro-badge-pending">Pendiente</span>'


def validate_and_load_image(uploaded_file) -> tuple[Optional[Image.Image], Optional[str]]:
    """Valida formato y tamaño de una imagen cargada por el usuario."""
    if uploaded_file is None:
        return None, None

    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_IMAGE_MB:
        return None, f"La imagen supera el límite de {MAX_IMAGE_MB} MB ({size_mb:.2f} MB)."

    try:
        image = Image.open(uploaded_file)
        image.verify()
        uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert("RGB")
        return image, None
    except (UnidentifiedImageError, Exception) as exc:
        return None, f"No se pudo leer la imagen. Verifica que sea JPG, PNG o WEBP válido ({exc})."


def list_test_sample_images(root_dir: Path, limit_per_class: int = 3) -> dict[str, list[Path]]:
    """Lista algunas imágenes reales del split de prueba para facilitar pruebas rápidas."""
    test_dir = root_dir / "data" / "vision" / "test"
    samples: dict[str, list[Path]] = {}
    if not test_dir.exists():
        return samples
    for class_dir in sorted(test_dir.iterdir()):
        if class_dir.is_dir():
            imgs = sorted(
                p for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )[:limit_per_class]
            if imgs:
                samples[class_dir.name] = imgs
    return samples
