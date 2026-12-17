"""Servicio de detección de anomalías OOD basado en el VAE de la UD8."""
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from backend.models.vae import preparar_imagen
from backend.schemas.responses import AnomalyResponse, ModelStatus
from backend.services.ood import DetectorOOD
from backend.services.ood_caracteristicas import DetectorCaracteristicas


class VAEService:
    """Envuelve DetectorOOD con validación de entradas, caché de modelo y manejo de errores."""

    def __init__(self, checkpoint_path: Path, caracteristicas_path: Optional[Path] = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.detector: Optional[DetectorOOD] = None
        self.caracteristicas: Optional[DetectorCaracteristicas] = None  # decide la alerta cuando existe
        if caracteristicas_path and Path(caracteristicas_path).exists():
            try:
                self.caracteristicas = DetectorCaracteristicas(caracteristicas_path)
            except Exception:
                self.caracteristicas = None
        self.load_error: Optional[str] = None
        self._load_model()

    def _load_model(self) -> None:
        if not self.checkpoint_path.exists():
            self.load_error = f"Checkpoint no encontrado en {self.checkpoint_path}"
            return
        try:
            self.detector = DetectorOOD(self.checkpoint_path)
            self.load_error = None
        except Exception as exc:
            self.detector = None
            self.load_error = f"Error al cargar el VAE ({self.checkpoint_path.name}): {exc}"

    def is_available(self) -> bool:
        return self.detector is not None

    def get_status(self) -> ModelStatus:
        if self.detector is not None:
            clases = ", ".join(self.detector.clases_conocidas)
            return ModelStatus(
                name="VAE Convolucional (OOD)",
                unit="UD8",
                available=True,
                status="ready",
                detail=f"Listo. Clases conocidas: {clases}. Umbral p95: {self.detector.umbral:.5f}."
                + (" Alerta por VAE sobre características de la CNN propia." if self.caracteristicas else ""),
                checkpoint_path=str(self.checkpoint_path),
            )
        return ModelStatus(
            name="VAE Convolucional (OOD)",
            unit="UD8",
            available=False,
            status="error" if self.checkpoint_path.exists() else "pending",
            detail=self.load_error or "Modelo OOD no disponible.",
            checkpoint_path=str(self.checkpoint_path),
        )

    def detect(self, image: Image.Image) -> AnomalyResponse:
        if self.detector is None:
            return AnomalyResponse(
                available=False,
                message="El detector de anomalías (UD8) no está disponible.",
                error=self.load_error,
            )

        if not isinstance(image, Image.Image):
            return AnomalyResponse(
                available=True,
                message="La entrada debe ser una imagen válida (PIL.Image).",
                error="Tipo de entrada inválido para detección de anomalías.",
            )

        try:
            resultado = self.detector.evaluar(image)
            original_tensor = preparar_imagen(image)
            original_np = original_tensor.permute(1, 2, 0).cpu().numpy()
            recon_np = np.clip(resultado["reconstruccion"], 0.0, 1.0)
            error_map = ((recon_np - original_np) ** 2).mean(axis=2)

            if self.caracteristicas is not None:  # la alerta la decide el VAE sobre las caracteristicas de la CNN
                alerta = self.caracteristicas.evaluar(image)
                es_inedita, score, umbral = bool(alerta["es_inedita"]), alerta["error"], alerta["umbral"]
                clases = alerta["clases_conocidas"]
            else:
                es_inedita = bool(resultado["es_inedita"])
                score = float(resultado["error_reconstruccion"])
                umbral = float(resultado["umbral"])
                clases = resultado["clases_conocidas"]

            if es_inedita:
                msg = (
                    f"Alerta OOD: el puntaje de anomalía ({score:.3f}) supera el umbral ({umbral:.3f}). "
                    "No se parece a las clases conocidas."
                )
            else:
                msg = f"Imagen dentro de distribución: puntaje ({score:.3f}) por debajo del umbral ({umbral:.3f})."

            return AnomalyResponse(
                available=True,
                is_anomaly=es_inedita,
                anomaly_score=score,
                threshold=umbral,
                known_classes=list(clases),
                reconstruction=recon_np,
                error_map=error_map,
                original_resized=original_np,
                message=msg,
            )
        except Exception as exc:
            return AnomalyResponse(
                available=True,
                message="No se pudo completar la detección de anomalías.",
                error=str(exc),
            )
