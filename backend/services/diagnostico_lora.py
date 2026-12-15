"""UD7 en la Capa 2: diagnostica la enfermedad de la hoja con el ViT preentrenado + LoRA."""
import torch

from backend.models.gradcam_vit import gradcam_vit, superponer
from backend.models.lora import ClasificadorHoja, aplicar_lora, preparar_imagen


class ClasificadorLoRA:
    def __init__(self, ruta_adaptadores, dispositivo=None):
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        guardado = torch.load(ruta_adaptadores, map_location="cpu", weights_only=True)
        self.clases = guardado["clases"]
        self.modelo = ClasificadorHoja(guardado["backbone"], len(self.clases))
        aplicar_lora(self.modelo, guardado["rango"], guardado["alpha"], 0.0, tuple(guardado["objetivos"]))
        faltan = self.modelo.load_state_dict(guardado["pesos"], strict=False)
        if faltan.unexpected_keys:
            raise ValueError(f"Pesos que no encajan en el modelo: {faltan.unexpected_keys[:3]}")
        self.modelo.to(self.dispositivo).eval()

    def evaluar(self, imagen, con_gradcam=True):
        x = preparar_imagen(imagen)
        if con_gradcam:
            cam, indice, probabilidades = gradcam_vit(self.modelo, x)
            mapa = superponer(x, cam)
        else:
            with torch.no_grad():
                probabilidades = torch.softmax(self.modelo(x.unsqueeze(0).to(self.dispositivo)), dim=1)[0].cpu()
            indice, mapa = int(probabilidades.argmax()), None
        return {
            "clase": self.clases[indice],
            "confianza": float(probabilidades[indice]),
            "probabilidades": {c: float(p) for c, p in zip(self.clases, probabilidades)},
            "gradcam": mapa,  # arreglo HxWx3 en [0, 1] con el Grad-CAM de la clase predicha
        }
