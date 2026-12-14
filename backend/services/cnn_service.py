"""Servicio de clasificación foliar con CNN propia y Grad-CAM (UD6)."""
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from backend.models.ud6_resnet import UD6LightResNet
from backend.schemas.responses import ClassificationResponse, ModelStatus

DEFAULT_CLASSES = ["mancha_gris", "roya_comun", "sana", "tizon_norteno"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _apply_jet_colormap(cam: np.ndarray) -> np.ndarray:
    """Mapea un mapa [0, 1] (H, W) a RGB estilo Jet en [0, 1] sin depender de matplotlib."""
    r = np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


class CNNService:
    """Inferencia y Grad-CAM para la CNN residual ligera (UD6LightResNet)."""

    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = Path(checkpoint_path)
        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.model: Optional[UD6LightResNet] = None
        self.classes: list[str] = list(DEFAULT_CLASSES)
        self.img_size: int = 224
        self.load_error: Optional[str] = None
        self._load_model()

    def _load_model(self) -> None:
        if not self.checkpoint_path.exists():
            self.load_error = (
                f"Modelo UD6 pendiente: no se encontró el checkpoint en {self.checkpoint_path}."
            )
            return
        try:
            ckpt = torch.load(
                self.checkpoint_path, map_location=self.dispositivo, weights_only=True
            )
            self.classes = list(ckpt.get("classes", DEFAULT_CLASSES))
            self.img_size = int(ckpt.get("img_size", 224))
            model = UD6LightResNet(num_classes=len(self.classes))
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self.dispositivo)
            model.eval()
            self.model = model
            self.load_error = None
        except Exception as exc:
            self.model = None
            self.load_error = f"Error al cargar {self.checkpoint_path.name}: {exc}"

    def is_available(self) -> bool:
        return self.model is not None

    def get_status(self) -> ModelStatus:
        if self.model is not None:
            clases_txt = ", ".join(self.classes)
            return ModelStatus(
                name="CNN Propia + Grad-CAM",
                unit="UD6",
                available=True,
                status="ready",
                detail=f"Listo (UD6LightResNet, {self.img_size}×{self.img_size}). Clases: {clases_txt}.",
                checkpoint_path=str(self.checkpoint_path),
            )
        return ModelStatus(
            name="CNN Propia + Grad-CAM",
            unit="UD6",
            available=False,
            status="error" if self.checkpoint_path.exists() else "pending",
            detail=self.load_error or "Modelo UD6 no disponible.",
            checkpoint_path=str(self.checkpoint_path),
        )

    def _preprocess(self, image: Image.Image) -> tuple[torch.Tensor, np.ndarray]:
        resized = image.convert("RGB").resize(
            (self.img_size, self.img_size), Image.Resampling.BILINEAR
        )
        rgb_float = np.asarray(resized, dtype=np.float32) / 255.0
        norm = (rgb_float - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).to(self.dispositivo)
        return tensor, rgb_float

    def _compute_gradcam_overlay(
        self, input_tensor: torch.Tensor, base_rgb: np.ndarray, class_idx: int
    ) -> Optional[np.ndarray]:
        if self.model is None or not hasattr(self.model, "target_layer"):
            return None

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def fwd_hook(_module, _inp, out):
            activations.append(out.detach())

        def bwd_hook(_module, _grad_in, grad_out):
            gradients.append(grad_out[0].detach())

        h_fwd = self.model.target_layer.register_forward_hook(fwd_hook)
        h_bwd = self.model.target_layer.register_full_backward_hook(bwd_hook)
        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(input_tensor)
            logits[:, class_idx].backward()

            act = activations[-1]
            grad = gradients[-1]
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(
                cam,
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam.squeeze().cpu().numpy()
            if cam_np.max() > cam_np.min():
                cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
            else:
                cam_np = np.zeros_like(cam_np)

            heatmap = _apply_jet_colormap(cam_np)
            overlay = np.clip(0.58 * base_rgb + 0.42 * heatmap, 0.0, 1.0)
            return overlay
        finally:
            h_fwd.remove()
            h_bwd.remove()

    def predict(self, image: Image.Image) -> ClassificationResponse:
        if self.model is None:
            return ClassificationResponse(
                available=False,
                model_used="CNN Propia (UD6)",
                message="El clasificador CNN propio (UD6) no está disponible.",
                error=self.load_error,
            )

        if not isinstance(image, Image.Image):
            return ClassificationResponse(
                available=True,
                model_used="CNN Propia (UD6)",
                message="La entrada debe ser una imagen válida (PIL.Image).",
                error="Entrada inválida.",
            )

        try:
            x, base_rgb = self._preprocess(image)
            with torch.no_grad():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

            pred_idx = int(np.argmax(probs))
            pred_class = self.classes[pred_idx]
            confidence = float(probs[pred_idx])
            prob_dict = {c: float(p) for c, p in zip(self.classes, probs)}

            gradcam_overlay = self._compute_gradcam_overlay(x, base_rgb, pred_idx)

            return ClassificationResponse(
                available=True,
                model_used="CNN Propia + Grad-CAM (UD6)",
                predicted_class=pred_class,
                confidence=confidence,
                probabilities=prob_dict,
                gradcam=gradcam_overlay,
                message=f"Clasificación completada con UD6LightResNet ({pred_class}).",
            )
        except Exception as exc:
            return ClassificationResponse(
                available=True,
                model_used="CNN Propia (UD6)",
                message="Error durante la inferencia del modelo UD6.",
                error=str(exc),
            )
