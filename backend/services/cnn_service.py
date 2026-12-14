"""Servicio de clasificación foliar con CNN propia y Grad-CAM (UD6).

Contrato esperado para el integrante responsable de la UD6:
1. Definir la arquitectura en `backend/models/cnn.py`.
2. Guardar el checkpoint entrenado en `models/checkpoints/cnn_ud6.pt`.
3. Implementar la carga e inferencia en `CNNService.predict(image)` devolviendo
   `ClassificationResponse` con:
   - predicted_class: str (ej. "mancha_gris", "roya_comun", "tizon_norteno", "sana")
   - confidence: float en [0, 1]
   - probabilities: dict[str, float]
   - gradcam: np.ndarray RGB (H, W, 3) en [0, 1] o uint8, si está disponible.
"""
from pathlib import Path
from typing import Optional

from PIL import Image

from backend.schemas.responses import ClassificationResponse, ModelStatus


class CNNService:
    """Adaptador de inferencia para la CNN propia de la UD6."""

    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = Path(checkpoint_path)
        self.model = None
        self.load_error: Optional[str] = None
        self._check_availability()

    def _check_availability(self) -> None:
        if not self.checkpoint_path.exists():
            self.load_error = (
                f"Modelo UD6 pendiente: no se encontró el checkpoint en {self.checkpoint_path}."
            )
            return
        self.load_error = (
            "Checkpoint detectado, pero falta integrar la arquitectura CNN y Grad-CAM "
            "del módulo UD6 en backend/models/cnn.py."
        )

    def is_available(self) -> bool:
        return self.model is not None

    def get_status(self) -> ModelStatus:
        return ModelStatus(
            name="CNN Propia + Grad-CAM",
            unit="UD6",
            available=self.is_available(),
            status="ready" if self.is_available() else "pending",
            detail=self.load_error or "Listo.",
            checkpoint_path=str(self.checkpoint_path),
        )

    def predict(self, image: Image.Image) -> ClassificationResponse:
        if not isinstance(image, Image.Image):
            return ClassificationResponse(
                available=self.is_available(),
                model_used="CNN Propia (UD6)",
                message="La entrada debe ser una imagen válida (PIL.Image).",
                error="Entrada inválida.",
            )

        return ClassificationResponse(
            available=False,
            model_used="CNN Propia (UD6)",
            message=(
                "El clasificador CNN propio (UD6) aún no está integrado en el repositorio. "
                "Consulta la documentación de contratos para conectarlo."
            ),
            error=self.load_error,
        )
