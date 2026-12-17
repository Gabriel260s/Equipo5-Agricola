"""UD8: avisa cuando una hoja no se parece a las conocidas, con un VAE sobre las caracteristicas de la CNN propia."""
import torch
from torchvision import transforms

from backend.models.ud6_resnet import UD6LightResNet
from backend.models.vae_caracteristicas import VAECaracteristicas, puntaje

PREPARAR = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class DetectorCaracteristicas:
    def __init__(self, ruta_checkpoint, dispositivo=None):
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        g = torch.load(ruta_checkpoint, map_location=self.dispositivo, weights_only=True)
        self.clases_conocidas, self.umbral = g["clases_conocidas"], g["umbral"]
        self.media, self.desv = g["media"].to(self.dispositivo), g["desv"].to(self.dispositivo)
        self.cnn = UD6LightResNet(num_classes=len(self.clases_conocidas)).to(self.dispositivo)
        self.cnn.load_state_dict(g["cnn"])
        self.vae = VAECaracteristicas(self.media.shape[0], g["latente"]).to(self.dispositivo)
        self.vae.load_state_dict(g["vae"])
        self.cnn.eval()
        self.vae.eval()

    @torch.no_grad()
    def evaluar(self, imagen):
        x = PREPARAR(imagen.convert("RGB")).unsqueeze(0).to(self.dispositivo)
        z = (self.cnn.caracteristicas(x) - self.media) / self.desv
        error = float(puntaje(self.vae, z).item())
        return {"error": error, "umbral": self.umbral, "es_inedita": error > self.umbral,
                "clases_conocidas": self.clases_conocidas}
