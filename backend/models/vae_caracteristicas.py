"""UD8: VAE sobre las caracteristicas de una CNN, para detectar hojas desconocidas."""
import torch
import torch.nn as nn


class VAECaracteristicas(nn.Module):
    def __init__(self, entrada=256, latente=32):
        super().__init__()
        self.codificador = nn.Sequential(nn.Linear(entrada, 128), nn.ReLU(), nn.Linear(128, 2 * latente))
        self.decodificador = nn.Sequential(nn.Linear(latente, 128), nn.ReLU(), nn.Linear(128, entrada))

    def forward(self, x):
        mu, logvar = self.codificador(x).chunk(2, dim=1)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return self.decodificador(z), mu, logvar


@torch.no_grad()
def puntaje(vae, x):
    """Error de reconstruccion de cada vector de caracteristicas; mas alto significa mas raro."""
    return ((vae(x)[0] - x) ** 2).sum(1)
