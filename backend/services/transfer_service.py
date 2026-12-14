"""Servicio de clasificación foliar con Transfer Learning y PEFT/LoRA (UD7)."""
from pathlib import Path
from typing import Optional

import torch
from PIL import Image

from backend.models.lora import ClasificadorHoja, preparar_imagen
from backend.schemas.responses import ClassificationResponse, ModelStatus
from backend.services.diagnostico_lora import ClasificadorLoRA


class TransferService:
    """Gestiona la inferencia de UD7 (LoRA en lora_adapters o Transfer Learning gradual/cabeza)."""

    def __init__(self, adapters_dir: Path, checkpoints_dir: Optional[Path] = None):
        self.adapters_dir = Path(adapters_dir)
        self.checkpoints_dir = Path(checkpoints_dir) if checkpoints_dir else self.adapters_dir.parent / "checkpoints"
        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

        self.lora_classifier: Optional[ClasificadorLoRA] = None
        self.vit_model: Optional[ClasificadorHoja] = None
        self.classes: list[str] = []
        self.active_variant: str = "Transfer Learning / LoRA (UD7)"
        self.active_checkpoint: Optional[Path] = None
        self.load_error: Optional[str] = None
        self._load_model()

    def _find_lora_file(self) -> Optional[Path]:
        if not self.adapters_dir.exists():
            return None
        candidates = sorted(
            p for p in self.adapters_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".pt", ".pth"}
        )
        return candidates[0] if candidates else None

    def _load_model(self) -> None:
        # 1. Priorizar adaptadores LoRA si existen en models/lora_adapters/
        lora_file = self._find_lora_file()
        if lora_file is not None:
            try:
                self.lora_classifier = ClasificadorLoRA(lora_file, dispositivo=self.dispositivo)
                self.classes = list(self.lora_classifier.clases)
                self.active_variant = "ViT + LoRA (UD7)"
                self.active_checkpoint = lora_file
                self.load_error = None
                return
            except Exception as exc:
                self.load_error = f"Error al cargar adaptador LoRA ({lora_file.name}): {exc}"

        # 2. Respaldo funcional: checkpoint completo de descongelación gradual (ud7_gradual.pt)
        gradual_ckpt = self.checkpoints_dir / "ud7_gradual.pt"
        if gradual_ckpt.exists():
            try:
                guardado = torch.load(gradual_ckpt, map_location="cpu", weights_only=True)
                self.classes = list(guardado["clases"])
                modelo = ClasificadorHoja(
                    guardado["backbone"], len(self.classes), preentrenado=False
                )
                modelo.load_state_dict(guardado["modelo"])
                modelo.to(self.dispositivo).eval()
                self.vit_model = modelo
                self.active_variant = "ViT Transfer Learning Gradual (UD7)"
                self.active_checkpoint = gradual_ckpt
                self.load_error = None
                return
            except Exception as exc:
                self.load_error = f"Error al cargar {gradual_ckpt.name}: {exc}"

        # 3. Último recurso: solo cabeza entrenada (requiere descargar pesos base de timm)
        cabeza_ckpt = self.checkpoints_dir / "ud7_cabeza.pt"
        if cabeza_ckpt.exists():
            try:
                guardado = torch.load(cabeza_ckpt, map_location="cpu", weights_only=True)
                self.classes = list(guardado["clases"])
                modelo = ClasificadorHoja(
                    guardado["backbone"], len(self.classes), preentrenado=True
                )
                faltan = modelo.load_state_dict(guardado["pesos"], strict=False)
                if faltan.unexpected_keys:
                    raise ValueError(f"Claves inesperadas: {faltan.unexpected_keys[:3]}")
                modelo.to(self.dispositivo).eval()
                self.vit_model = modelo
                self.active_variant = "ViT Transfer Learning Cabeza (UD7)"
                self.active_checkpoint = cabeza_ckpt
                self.load_error = None
                return
            except Exception as exc:
                self.load_error = f"Error al cargar {cabeza_ckpt.name}: {exc}"

        if self.load_error is None:
            self.load_error = (
                f"Modelo UD7 pendiente: no se encontraron adaptadores LoRA en {self.adapters_dir} "
                f"ni checkpoints en {self.checkpoints_dir}."
            )

    def is_available(self) -> bool:
        return self.lora_classifier is not None or self.vit_model is not None

    def get_status(self) -> ModelStatus:
        if self.is_available():
            clases_txt = ", ".join(self.classes)
            lora_note = (
                ""
                if self.lora_classifier is not None
                else " (usando checkpoint gradual; adaptador LoRA aún pendiente en lora_adapters/)"
            )
            return ModelStatus(
                name=self.active_variant,
                unit="UD7",
                available=True,
                status="ready",
                detail=f"Listo. Clases: {clases_txt}.{lora_note}",
                checkpoint_path=str(self.active_checkpoint),
            )
        return ModelStatus(
            name="Transfer Learning + LoRA",
            unit="UD7",
            available=False,
            status="error" if (self.checkpoints_dir / "ud7_gradual.pt").exists() else "pending",
            detail=self.load_error or "Modelo UD7 no disponible.",
            checkpoint_path=str(self.adapters_dir),
        )

    def predict(self, image: Image.Image) -> ClassificationResponse:
        if not self.is_available():
            return ClassificationResponse(
                available=False,
                model_used=self.active_variant,
                message="El clasificador Transfer Learning / LoRA (UD7) no está disponible.",
                error=self.load_error,
            )

        if not isinstance(image, Image.Image):
            return ClassificationResponse(
                available=True,
                model_used=self.active_variant,
                message="La entrada debe ser una imagen válida (PIL.Image).",
                error="Entrada inválida.",
            )

        try:
            if self.lora_classifier is not None:
                res = self.lora_classifier.evaluar(image)
                return ClassificationResponse(
                    available=True,
                    model_used=self.active_variant,
                    predicted_class=res["clase"],
                    confidence=res["confianza"],
                    probabilities=res["probabilidades"],
                    gradcam=None,
                    message=f"Clasificación completada con {self.active_variant} ({res['clase']}).",
                )

            assert self.vit_model is not None
            x = preparar_imagen(image).unsqueeze(0).to(self.dispositivo)
            with torch.no_grad():
                probabilidades = torch.softmax(self.vit_model(x), dim=1)[0].cpu()
            indice = int(probabilidades.argmax())
            pred_class = self.classes[indice]
            return ClassificationResponse(
                available=True,
                model_used=self.active_variant,
                predicted_class=pred_class,
                confidence=float(probabilidades[indice]),
                probabilities={c: float(p) for c, p in zip(self.classes, probabilidades)},
                gradcam=None,
                message=f"Clasificación completada con {self.active_variant} ({pred_class}).",
            )
        except Exception as exc:
            return ClassificationResponse(
                available=True,
                model_used=self.active_variant,
                message="Error durante la inferencia del modelo UD7.",
                error=str(exc),
            )
