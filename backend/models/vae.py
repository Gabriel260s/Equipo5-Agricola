"""UD8: autoencoder variacional convolucional para detectar hojas fuera de distribucion."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

TAM = 128  # las fotos de PlantVillage vienen en 256x256 y se reducen a la mitad
LATENTE = 128


def preparar_imagen(imagen):
    imagen = imagen.convert("RGB").resize((TAM, TAM), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(imagen, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0


def bloque_bajada(entrada, salida):
    return nn.Sequential(nn.Conv2d(entrada, salida, 4, stride=2, padding=1),
                         nn.BatchNorm2d(salida), nn.LeakyReLU(0.2))


def bloque_subida(entrada, salida):
    return nn.Sequential(nn.ConvTranspose2d(entrada, salida, 4, stride=2, padding=1),
                         nn.BatchNorm2d(salida), nn.LeakyReLU(0.2))


class VAEConv(nn.Module):
    def __init__(self, latente=LATENTE):
        super().__init__()
        self.codificador = nn.Sequential(bloque_bajada(3, 32), bloque_bajada(32, 64), bloque_bajada(64, 128),
                                         bloque_bajada(128, 256), bloque_bajada(256, 256), nn.Flatten())
        self.mu = nn.Linear(256 * 4 * 4, latente)
        self.logvar = nn.Linear(256 * 4 * 4, latente)

        self.entrada_decodificador = nn.Linear(latente, 256 * 4 * 4)
        self.decodificador = nn.Sequential(bloque_subida(256, 256), bloque_subida(256, 128), bloque_subida(128, 64),
                                           bloque_subida(64, 32), nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
                                           nn.Sigmoid())

    def codificar(self, x):
        h = self.codificador(x)
        return self.mu(h), self.logvar(h)

    def decodificar(self, z):
        return self.decodificador(self.entrada_decodificador(z).view(-1, 256, 4, 4))

    def forward(self, x):
        mu, logvar = self.codificar(x)
        # reparametrizacion: z = mu + sigma * ruido
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return self.decodificar(z), mu, logvar


def perdida_vae(reconstruccion, objetivo, mu, logvar, beta=1.0):
    recon = F.mse_loss(reconstruccion, objetivo, reduction="sum") / objetivo.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / objetivo.size(0)
    return recon + beta * kl, recon, kl


@torch.no_grad()
def error_reconstruccion(modelo, x):
    modelo.eval()
    reconstruccion, mu, _ = modelo(x)
    return ((reconstruccion - x) ** 2).mean(dim=(1, 2, 3)), reconstruccion, mu
