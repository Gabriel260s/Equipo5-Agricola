"""UD7: backbone preentrenado de timm con adaptadores LoRA para diagnosticar la hoja de maiz."""
import math

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image

TAM = 224  # el ViT preentrenado espera fotos de 224x224
BACKBONE = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
CLASES = ["mancha_gris", "roya_comun", "sana", "tizon_norteno"]
OBJETIVOS_LORA = ("attn.qkv", "attn.proj")  # capas lineales de la atencion donde se agregan los adaptadores


def preparar_imagen(imagen):
    """Devuelve la foto como tensor uint8 de 3x224x224; se normaliza dentro del modelo."""
    imagen = imagen.convert("RGB").resize((TAM, TAM), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(imagen, dtype=np.uint8).copy()).permute(2, 0, 1)


class LoRALinear(nn.Module):
    """W x + (alpha / r) * B A x, con W congelada y solo A y B entrenables (Hu et al., 2022)."""

    def __init__(self, base, rango=8, alpha=16, dropout=0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rango, self.alpha = rango, alpha
        self.escala = alpha / rango
        self.lora_A = nn.Parameter(torch.empty(rango, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rango))  # B en cero: al inicio no cambia nada
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.escala


def aplicar_lora(modelo, rango=8, alpha=16, dropout=0.1, objetivos=OBJETIVOS_LORA):
    """Cambia las capas lineales cuyo nombre termina en un objetivo por su version con LoRA."""
    cambiadas = []
    for nombre, modulo in list(modelo.named_modules()):
        for hijo_nombre, hijo in list(modulo.named_children()):
            completo = f"{nombre}.{hijo_nombre}" if nombre else hijo_nombre
            if isinstance(hijo, nn.Linear) and completo.endswith(objetivos):
                setattr(modulo, hijo_nombre, LoRALinear(hijo, rango, alpha, dropout))
                cambiadas.append(completo)
    if not cambiadas:
        raise ValueError(f"Ninguna capa lineal coincide con {objetivos}; usa un backbone tipo ViT")
    return cambiadas


class ClasificadorHoja(nn.Module):
    """Backbone de timm que recibe la foto en uint8 y la normaliza con la media y desviacion de su preentrenamiento."""

    def __init__(self, backbone=BACKBONE, n_clases=len(CLASES), preentrenado=True):
        super().__init__()
        self.red = timm.create_model(backbone, pretrained=preentrenado, num_classes=n_clases)
        cfg = self.red.pretrained_cfg
        self.register_buffer("media", torch.tensor(cfg.get("mean", (0.5, 0.5, 0.5))).view(1, 3, 1, 1))
        self.register_buffer("desv", torch.tensor(cfg.get("std", (0.5, 0.5, 0.5))).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.float() / 255.0 if x.dtype == torch.uint8 else x
        return self.red((x - self.media) / self.desv)


def contar_parametros(modelo):
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return entrenables, total


def pesos_entrenables(modelo):
    """Solo lo que se entreno con LoRA: adaptadores y cabeza. El backbone se vuelve a bajar de timm."""
    return {k: v.detach().cpu() for k, v in modelo.named_parameters() if v.requires_grad}
