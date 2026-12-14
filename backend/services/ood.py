"""UD8 en la Capa 2: avisa cuando una hoja no se parece a ninguna clase conocida."""
import torch

from backend.models.vae import VAEConv, error_reconstruccion, preparar_imagen


class DetectorOOD:
    def __init__(self, ruta_checkpoint, dispositivo=None):
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        guardado = torch.load(ruta_checkpoint, map_location=self.dispositivo, weights_only=True)
        self.modelo = VAEConv(latente=guardado["latente"]).to(self.dispositivo)
        self.modelo.load_state_dict(guardado["modelo"])
        self.modelo.eval()
        self.umbral = guardado["umbral"]
        self.clases_conocidas = guardado["clases_conocidas"]

    def evaluar(self, imagen):
        x = preparar_imagen(imagen).unsqueeze(0).to(self.dispositivo)
        error, reconstruccion, _ = error_reconstruccion(self.modelo, x)
        error = float(error.item())
        return {
            "error_reconstruccion": error,
            "umbral": self.umbral,
            "es_inedita": error > self.umbral,
            "clases_conocidas": self.clases_conocidas,
            "reconstruccion": reconstruccion[0].permute(1, 2, 0).cpu().numpy(),
        }
