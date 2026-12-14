"""Servicio de clasificación foliar con Transfer Learning y PEFT/LoRA (UD7).

Contrato esperado para el integrante responsable de la UD7:
1. Definir el cargador del backbone + adaptadores LoRA en `backend/models/transfer.py`.
2. Guardar los adaptadores/pesos en `models/lora_adapters/`.
3. Implementar la inferencia en `TransferService.predict(image)` devolviendo
   `ClassificationResponse` con predicted_class, confidence, probabilities y gradcam (opcional).
"""
from pathlib import Path
from typing import Optional

from PIL import Image

from backend.schemas.responses import ClassificationResponse, ModelStatus


class TransferService:
    """Adaptador de inferencia para Transfer Learning + LoRA de la UD7."""

    def __init__(self, adapters_dir: Path):
        self.adapters_dir = Path(adapters_dir)
        self.model = None
        self.load_error: Optional[str] = None
        self._check_availability()

    def _has_adapter_files(self) -> bool:
        if not self.adapters_dir.exists():
            return False
        return any(p.name != ".gitkeep" for p in self.adapters_dir.iterdir())

    def _check_availability(self) -> None:
        if not self._has_adapter_files():
            self.load_error = (
                f"Modelo UD7 pendiente: no se encontraron adaptadores LoRA en {self.adapters_dir}."
            )
            return
        self.load_error = (
            "Archivos detectados en lora_adapters, pero falta integrar la carga del modelo "
            "UD7 en backend/models/transfer.py."
        )

    def is_available(self) -> bool:
        return self.model is not None

    def get_status(self) -> ModelStatus:
        return ModelStatus(
            name="Transfer Learning + LoRA",
            unit="UD7",
            available=self.is_available(),
            status="ready" if self.is_available() else "pending",
            detail=self.load_error or "Listo.",
            checkpoint_path=str(self.adapters_dir),
        )

    def predict(self, image: Image.Image) -> ClassificationResponse:
        if not isinstance(image, Image.Image):
            return ClassificationResponse(
                available=self.is_available(),
                model_used="Transfer Learning / LoRA (UD7)",
                message="La entrada debe ser una imagen válida (PIL.Image).",
                error="Entrada inválida.",
            )

        return ClassificationResponse(
            available=False,
            model_used="Transfer Learning / LoRA (UD7)",
            message=(
                "El clasificador de Transfer Learning / LoRA (UD7) aún no está integrado en el "
                "repositorio. Consulta la documentación de contratos para conectarlo."
            ),
            error=self.load_error,
        )
