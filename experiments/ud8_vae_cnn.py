"""UD8: VAE sobre las caracteristicas de una CNN propia entrenada sin la roya (SEED = 42)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.models.ud6_resnet import UD6LightResNet  # noqa: E402
from backend.models.vae_caracteristicas import VAECaracteristicas, puntaje  # noqa: E402
from train_ud6 import get_transforms, run_epoch  # noqa: E402
from ud8_vae_vit import entrenar  # noqa: E402

INEDITA = "roya_comun"


def cargar(split, transformar, inedita=False):
    """Fotos de las clases conocidas, o solo las de la clase inedita, con etiquetas 0 a 2."""
    datos = datasets.ImageFolder(ROOT / "data" / "vision" / split, transform=transformar)
    conocidas = [c for c in datos.classes if c != INEDITA]
    datos.target_transform = lambda c: conocidas.index(datos.classes[c]) if datos.classes[c] in conocidas else -1
    indices = [i for i, (_, c) in enumerate(datos.samples) if (datos.classes[c] == INEDITA) == inedita]
    return Subset(datos, indices), conocidas


@torch.no_grad()
def caracteristicas(red, datos, dispositivo):
    red.eval()
    return torch.cat([red.caracteristicas(x.to(dispositivo)).cpu() for x, _ in DataLoader(datos, 128)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epocas-cnn", type=int, default=15)
    parser.add_argument("--latente", type=int, default=32)
    parser.add_argument("--epocas", type=int, default=300)
    parser.add_argument("--semillas", type=int, default=5)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "checkpoints" / "ud8_vae_cnn.pt")
    args = parser.parse_args()

    torch.manual_seed(42)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    entrenamiento, evaluacion = get_transforms()
    train, conocidas = cargar("train", entrenamiento)
    val, _ = cargar("val", evaluacion)

    # 1. CNN propia con las tres clases conocidas, sin una sola foto de roya
    red = UD6LightResNet(num_classes=len(conocidas)).to(dispositivo)
    optimizador = torch.optim.AdamW(red.parameters(), lr=1e-3, weight_decay=1e-4)
    programador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=args.epocas_cnn, eta_min=1e-6)
    criterio = nn.CrossEntropyLoss(label_smoothing=0.1)
    for epoca in range(args.epocas_cnn):
        run_epoch(red, DataLoader(train, 32, shuffle=True), criterio, dispositivo, optimizador)
        _, exactitud = run_epoch(red, DataLoader(val, 64), criterio, dispositivo)
        programador.step()
        print(f"CNN epoca {epoca + 1}: exactitud en validacion {exactitud:.3f}", flush=True)

    # 2. caracteristicas de la CNN, normalizadas con la media y la desviacion de entrenamiento
    f = {s: caracteristicas(red, cargar(s, evaluacion)[0], dispositivo) for s in ("train", "val", "test")}
    f_inedita = caracteristicas(red, cargar("test", evaluacion, inedita=True)[0], dispositivo)
    media, desv = f["train"].mean(0), f["train"].std(0) + 1e-6
    x = {s: ((v - media) / desv).to(dispositivo) for s, v in f.items()}
    x_inedita = ((f_inedita - media) / desv).to(dispositivo)

    # 3. VAE sobre esas caracteristicas; el umbral es el percentil 95 del error en validacion
    filas = []
    for semilla in range(42, 42 + args.semillas):
        vae = entrenar(x["train"], semilla, args.latente, args.epocas, 0.1, 1e-3, dispositivo)
        e_val, e_test, e_ined = (puntaje(vae, v).cpu().numpy() for v in (x["val"], x["test"], x_inedita))
        umbral = float(np.percentile(e_val, 95))
        auroc = roc_auc_score(np.r_[np.zeros(len(e_test)), np.ones(len(e_ined))], np.r_[e_test, e_ined])
        filas.append({"semilla": semilla, "auroc": auroc, "deteccion": float((e_ined > umbral).mean()),
                      "falsas_alarmas": float((e_test > umbral).mean())})
        print(filas[-1])
        if semilla == 42:  # la primera semilla es la que usa la aplicacion
            torch.save({"cnn": red.state_dict(), "vae": vae.state_dict(), "media": media.cpu(), "desv": desv.cpu(),
                        "umbral": umbral, "latente": args.latente, "clases_conocidas": conocidas}, args.checkpoint)

    resumen = {k: [round(float(np.mean([r[k] for r in filas])), 4), round(float(np.std([r[k] for r in filas])), 4)]
               for k in ("auroc", "deteccion", "falsas_alarmas")}
    resumen.update(modelo="UD8 VAE sobre caracteristicas de la CNN propia", semillas=args.semillas, por_semilla=filas)
    (ROOT / "experiments" / "ud8_vae_cnn_metricas.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    print({k: resumen[k] for k in ("auroc", "deteccion", "falsas_alarmas")})


if __name__ == "__main__":
    main()
