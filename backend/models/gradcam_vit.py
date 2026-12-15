"""UD7: Grad-CAM para el ViT (cabeza, gradual o LoRA).

En un ViT no hay mapas convolucionales, asi que se usan los tokens de los parches. La capa objetivo es la
norma de entrada (norm1) del ultimo bloque: ahi cada token de parche todavia influye en el token CLS, que es
el que lee la cabeza. Los gradientes de la clase se promedian sobre los parches para dar un peso por canal,
y el mapa de 14x14 parches se reescala a 224x224 (Chefer et al., 2021; jacobgil/pytorch-grad-cam).
"""
import numpy as np
import torch
import torch.nn.functional as F

from backend.models.lora import TAM


def capa_objetivo(modelo):
    """norm1 del ultimo bloque del ViT dentro de ClasificadorHoja."""
    return modelo.red.blocks[-1].norm1


def mapa_jet(cam):
    """Mapa [0, 1] (H, W) a RGB estilo Jet en [0, 1], sin matplotlib."""
    r = np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def gradcam_vit(modelo, x, clase=None):
    """Devuelve (mapa HxW en [0, 1], indice de la clase usada, probabilidades) para una foto.

    x: tensor uint8 de 3x224x224 (como sale de preparar_imagen) o de 1x3x224x224.
    clase: indice de la clase a explicar; si es None se usa la clase predicha.
    """
    if x.dim() == 3:
        x = x.unsqueeze(0)
    dispositivo = next(modelo.parameters()).device
    # la foto entra como float con gradiente, asi el grafo existe aunque el backbone este congelado
    entrada = (x.float() / 255.0 if x.dtype == torch.uint8 else x.float()).to(dispositivo).requires_grad_(True)

    guardado = {}

    def al_avanzar(_modulo, _entrada, salida):
        guardado["act"] = salida
        salida.register_hook(lambda g: guardado.__setitem__("grad", g))

    estaba_entrenando = modelo.training
    modelo.eval()
    gancho = capa_objetivo(modelo).register_forward_hook(al_avanzar)
    try:
        with torch.enable_grad(), torch.autocast(device_type=dispositivo.type, enabled=False):
            logits = modelo(entrada)
            probabilidades = torch.softmax(logits.detach(), dim=1)[0].cpu()
            if clase is None:
                clase = int(probabilidades.argmax())
            modelo.zero_grad(set_to_none=True)
            logits[0, clase].backward()
    finally:
        gancho.remove()
        modelo.train(estaba_entrenando)

    prefijo = getattr(modelo.red, "num_prefix_tokens", 1)  # CLS (y registros, si el backbone los tiene)
    act = guardado["act"][0, prefijo:].detach()   # (parches, canales)
    grad = guardado["grad"][0, prefijo:].detach()
    pesos = grad.mean(dim=0)                       # un peso por canal
    cam = torch.relu((act * pesos).sum(dim=-1))    # (parches,)
    alto, ancho = modelo.red.patch_embed.grid_size
    cam = cam.reshape(1, 1, alto, ancho)
    cam = F.interpolate(cam, size=(TAM, TAM), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)
    return cam, clase, probabilidades


def superponer(x, cam, peso=0.42):
    """Mezcla la foto (tensor uint8 3x224x224) con el mapa Jet. Devuelve un arreglo HxWx3 en [0, 1]."""
    if x.dim() == 4:
        x = x[0]
    foto = x.permute(1, 2, 0).cpu().numpy().astype(np.float32) / 255.0
    return np.clip((1 - peso) * foto + peso * mapa_jet(cam), 0.0, 1.0)
