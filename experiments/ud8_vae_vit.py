"""UD8: VAE sobre las caracteristicas de un ViT preentrenado para detectar la roya como hoja desconocida (SEED = 42)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.models.vae_caracteristicas import VAECaracteristicas, puntaje  # noqa: E402
BACKBONE = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
CONOCIDAS = ["mancha_gris", "sana", "tizon_norteno"]
INEDITA = "roya_comun"


def extractor(dispositivo):
    modelo = timm.create_model(BACKBONE, pretrained=True, num_classes=0).to(dispositivo).eval()
    return modelo, timm.data.create_transform(**timm.data.resolve_data_config({}, model=modelo))


@torch.no_grad()
def caracteristicas(modelo, transformar, fotos, dispositivo):
    salida = []
    for i in range(0, len(fotos), 64):
        lote = torch.stack([transformar(f.convert("RGB")) for f in fotos[i:i + 64]]).to(dispositivo)
        salida.append(modelo(lote).cpu())
    return torch.cat(salida)


def cargar(split, clases):
    return [Image.open(r) for c in clases for r in sorted((ROOT / "data" / "vision" / split / c).iterdir())]


def entrenar(x_train, semilla, latente, epocas, ruido, beta, dispositivo):
    torch.manual_seed(semilla)
    vae = VAECaracteristicas(x_train.shape[1], latente).to(dispositivo)
    optimizador = torch.optim.AdamW(vae.parameters(), 1e-3, weight_decay=1e-3)
    for _ in range(epocas):
        vae.train()
        for lote in torch.randperm(len(x_train), device=dispositivo).split(128):
            x = x_train[lote]
            recon, mu, logvar = vae(x + ruido * torch.randn_like(x))
            kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1).mean()
            perdida = ((recon - x) ** 2).sum(1).mean() + beta * kl
            optimizador.zero_grad()
            perdida.backward()
            optimizador.step()
    return vae.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latente", type=int, default=32)
    parser.add_argument("--epocas", type=int, default=300)
    parser.add_argument("--ruido", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1e-3)
    parser.add_argument("--semillas", type=int, default=5, help="se reportan la media y la desviacion")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "checkpoints" / "ud8_vae_vit.pt")
    args = parser.parse_args()

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    backbone, transformar = extractor(dispositivo)
    f = {s: caracteristicas(backbone, transformar, cargar(s, CONOCIDAS), dispositivo) for s in ("train", "val", "test")}
    f_inedita = caracteristicas(backbone, transformar, cargar("test", [INEDITA]), dispositivo)
    media, desv = f["train"].mean(0), f["train"].std(0) + 1e-6
    x = {s: ((v - media) / desv).to(dispositivo) for s, v in f.items()}
    x_inedita = ((f_inedita - media) / desv).to(dispositivo)

    filas = []
    for semilla in range(42, 42 + args.semillas):
        vae = entrenar(x["train"], semilla, args.latente, args.epocas, args.ruido, args.beta, dispositivo)
        e_val, e_test, e_ined = (puntaje(vae, v).cpu().numpy() for v in (x["val"], x["test"], x_inedita))
        umbral = float(np.percentile(e_val, 95))
        auroc = roc_auc_score(np.r_[np.zeros(len(e_test)), np.ones(len(e_ined))], np.r_[e_test, e_ined])
        filas.append({"semilla": semilla, "auroc": auroc, "deteccion": float((e_ined > umbral).mean()),
                      "falsas_alarmas": float((e_test > umbral).mean())})
        print(filas[-1])
        if semilla == 42:  # la primera semilla es la que se guarda para la aplicacion
            torch.save({"modelo": vae.state_dict(), "media": media, "desv": desv, "umbral": umbral,
                        "latente": args.latente, "backbone": BACKBONE}, args.checkpoint)

    resumen = {k: [round(float(np.mean([r[k] for r in filas])), 4), round(float(np.std([r[k] for r in filas])), 4)]
               for k in ("auroc", "deteccion", "falsas_alarmas")}
    resumen.update(modelo="UD8 VAE sobre caracteristicas del ViT", latente=args.latente, epocas=args.epocas,
                   ruido=args.ruido, beta=args.beta, semillas=args.semillas, por_semilla=filas)
    (ROOT / "experiments" / "ud8_vae_vit_metricas.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    print({k: resumen[k] for k in ("auroc", "deteccion", "falsas_alarmas")})


if __name__ == "__main__":
    main()
