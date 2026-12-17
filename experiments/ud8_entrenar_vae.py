"""UD8: entrena el VAE con las clases conocidas y mide si detecta la clase inedita (SEED = 42)."""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.models.vae import LATENTE, VAEConv, error_reconstruccion, perdida_vae, preparar_imagen  # noqa: E402

SEED = 42
CLASES = ["mancha_gris", "roya_comun", "sana", "tizon_norteno"]
NOMBRES = {"mancha_gris": "mancha gris", "roya_comun": "roya común", "sana": "sana", "tizon_norteno": "tizón norteño"}
FIGURAS = ROOT / "experiments" / "figures"
GRIS, ACENTO = "#8c8c8c", "#1f5aa6"


def fijar_semilla(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cargar(split, clases):
    fotos, etiquetas = [], []
    for clase in clases:
        for ruta in sorted((ROOT / "data" / "vision" / split / clase).iterdir()):
            fotos.append((preparar_imagen(Image.open(ruta)) * 255).round().to(torch.uint8))
            etiquetas.append(clase)
    return torch.stack(fotos), etiquetas


def errores_por_lote(modelo, fotos, dispositivo, lote=128):
    errores, latentes = [], []
    for i in range(0, len(fotos), lote):
        x = fotos[i:i + lote].to(dispositivo).float() / 255.0
        error, _, mu = error_reconstruccion(modelo, x)
        errores.append(error.cpu())
        latentes.append(mu.cpu())
    return torch.cat(errores).numpy(), torch.cat(latentes).numpy()


def estilo():
    plt.rcParams.update({"font.family": ["Calibri", "DejaVu Sans"], "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRIS, "axes.titlelocation": "left", "axes.titlesize": 14})


def graficar_curva(historial, ruta):
    epocas = [h["epoca"] for h in historial]
    train = [h["perdida_train"] for h in historial]
    val = [h["perdida_val"] for h in historial]
    minimo = min(val)
    estable = next(e for e, v in zip(epocas, val) if v <= minimo * 1.05)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(epocas, train, color=GRIS, lw=2)
    ax.plot(epocas, val, color=ACENTO, lw=3)
    arriba_val = val[-1] >= train[-1]
    ax.text(epocas[-1] + 0.5, val[-1], f"Validación {val[-1]:.0f}", color=ACENTO, fontweight="bold",
            va="bottom" if arriba_val else "top")
    ax.text(epocas[-1] + 0.5, train[-1], f"Entrenamiento {train[-1]:.0f}", color=GRIS,
            va="top" if arriba_val else "bottom")
    ax.axvline(estable, color=GRIS, ls=":", lw=1.5)
    ax.set_title(f"La pérdida del VAE baja rápido y se estabiliza desde la época {estable}")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida por imagen (reconstrucción + KL)")
    ax.set_ylim(0, max(train[1:] + val) * 1.1)
    ax.set_xlim(1, epocas[-1])
    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return estable


def graficar_reconstrucciones(modelo, fotos, nombres, dispositivo, ruta, titulo):
    x = fotos.to(dispositivo).float() / 255.0
    error, reconstruccion, _ = error_reconstruccion(modelo, x)
    x, reconstruccion, error = x.cpu(), reconstruccion.cpu(), error.cpu()
    mapa = ((reconstruccion - x) ** 2).mean(dim=1)

    n = len(fotos)
    fig, ejes = plt.subplots(3, n, figsize=(1.8 * n, 6))
    for j in range(n):
        ejes[0, j].imshow(x[j].permute(1, 2, 0))
        ejes[1, j].imshow(reconstruccion[j].permute(1, 2, 0))
        ejes[2, j].imshow(mapa[j], cmap="gray_r", vmin=0, vmax=float(mapa.max()))
        color = ACENTO if "inédita" in nombres[j] else "black"
        ejes[0, j].set_title(nombres[j], fontsize=10, color=color, loc="center")
        ejes[2, j].set_xlabel(f"error {error[j]:.4f}", fontsize=10, color=color)
        for i in range(3):
            ejes[i, j].set_xticks([])
            ejes[i, j].set_yticks([])
            for borde in ejes[i, j].spines.values():
                borde.set_visible(False)
    for i, texto in enumerate(["Original", "Reconstrucción", "Dónde falla"]):
        ejes[i, 0].set_ylabel(texto, fontsize=11)
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=14)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)


def graficar_errores(err_conocidas, err_inedita, umbral, auroc, inedita, ruta):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bordes = np.linspace(0, np.percentile(np.concatenate([err_conocidas, err_inedita]), 99.5), 50)
    ax.hist(err_conocidas, bins=bordes, color=GRIS, alpha=0.8)
    ax.hist(err_inedita, bins=bordes, color=ACENTO, alpha=0.7)
    ax.axvline(umbral, color="black", ls="--", lw=1.2)
    ax.text(umbral, ax.get_ylim()[1] * 0.95, " umbral (percentil 95 de validación)", fontsize=10, va="top")
    alto = ax.get_ylim()[1]
    ax.text(np.percentile(err_conocidas, 10), alto * 0.75, "clases conocidas ", color=GRIS, ha="right",
            fontweight="bold")
    if np.median(err_inedita) > umbral:
        ax.text(umbral * 1.03, alto * 0.6, f"{NOMBRES[inedita]} (inédita)", color=ACENTO, ha="left", fontweight="bold")
    else:
        ax.text(np.percentile(err_inedita, 10), alto * 0.6, f"{NOMBRES[inedita]} (inédita) ", color=ACENTO, ha="right",
                fontweight="bold")
    if auroc >= 0.7:
        titulo = f"Las hojas inéditas se reconstruyen peor que las conocidas (AUROC {auroc:.2f})"
    elif auroc < 0.45:
        titulo = f"Las hojas inéditas se reconstruyen incluso mejor que las conocidas (AUROC {auroc:.2f})"
    else:
        titulo = f"El error de reconstrucción apenas separa la clase inédita (AUROC {auroc:.2f})"
    ax.set_title(titulo)
    ax.set_xlabel("Error de reconstrucción por imagen (MSE)")
    ax.set_ylabel("Número de fotos de prueba")
    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)


def entrenar(modelo, optimizador, programador, x_train, x_val, epocas, lote, beta, ruido, latente, checkpoint,
             dispositivo, verbose=True):
    generador = torch.Generator().manual_seed(SEED)
    historial, mejor, inicio = [], float("inf"), time.time()

    for epoca in range(1, epocas + 1):
        modelo.train()
        suma = suma_recon = suma_kl = 0.0
        orden = torch.randperm(len(x_train), generator=generador)
        for i in range(0, len(orden), lote):
            limpio = x_train[orden[i:i + lote]].to(dispositivo).float() / 255.0
            voltear = torch.rand(len(limpio), device=dispositivo) < 0.5
            limpio = torch.where(voltear[:, None, None, None], limpio.flip(3), limpio)
            # denoising: entra la hoja con ruido y se pide la hoja limpia
            ruidoso = (limpio + ruido * torch.randn_like(limpio)).clamp(0, 1) if ruido > 0 else limpio

            reconstruccion, mu, logvar = modelo(ruidoso)
            perdida, recon, kl = perdida_vae(reconstruccion, limpio, mu, logvar, beta)
            optimizador.zero_grad()
            perdida.backward()
            optimizador.step()
            suma += perdida.item() * len(limpio)
            suma_recon += recon.item() * len(limpio)
            suma_kl += kl.item() * len(limpio)
        programador.step()

        modelo.eval()
        with torch.no_grad():
            suma_val = 0.0
            for i in range(0, len(x_val), 128):
                x = x_val[i:i + 128].to(dispositivo).float() / 255.0
                reconstruccion, mu, logvar = modelo(x)
                suma_val += perdida_vae(reconstruccion, x, mu, logvar, beta)[0].item() * len(x)

        fila = {"epoca": epoca, "perdida_train": suma / len(x_train), "recon_train": suma_recon / len(x_train),
                "kl_train": suma_kl / len(x_train), "perdida_val": suma_val / len(x_val)}
        historial.append(fila)
        if fila["perdida_val"] < mejor:
            mejor = fila["perdida_val"]
            torch.save({"modelo": modelo.state_dict(), "latente": latente, "epoca": epoca}, checkpoint)
        if verbose:
            print(f"Epoch: {epoca:3d} | Loss: {fila['perdida_train']:.2f} | Recon: {fila['recon_train']:.2f} | "
                  f"KL: {fila['kl_train']:.2f} | Val: {fila['perdida_val']:.2f}")

    return historial, mejor, (time.time() - inicio) / 60


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inedita", default="roya_comun", choices=CLASES)
    parser.add_argument("--epocas", type=int, default=40)
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0, help="peso de la divergencia KL")
    parser.add_argument("--ruido", type=float, default=0.05, help="desviacion del ruido del denoising, 0 lo apaga")
    parser.add_argument("--latente", type=int, default=LATENTE)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "checkpoints" / "ud8_vae.pt")
    args = parser.parse_args()

    fijar_semilla(SEED)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    conocidas = [c for c in CLASES if c != args.inedita]
    print(f"Dispositivo: {dispositivo} | conocidas: {conocidas} | inedita: {args.inedita}")

    # la clase inedita no se usa ni para entrenar ni para el umbral
    x_train, _ = cargar("train", conocidas)
    x_val, _ = cargar("val", conocidas)
    x_test, y_test = cargar("test", conocidas)
    x_inedita, _ = cargar("test", [args.inedita])
    print(f"Fotos: train {len(x_train)} | val {len(x_val)} | test conocidas {len(x_test)} | test inedita {len(x_inedita)}")

    modelo = VAEConv(latente=args.latente).to(dispositivo)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=1e-4)
    programador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=args.epocas)
    print(f"Parametros: {sum(p.numel() for p in modelo.parameters()):,}")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    historial, mejor, minutos = entrenar(modelo, optimizador, programador, x_train, x_val, args.epocas, args.lote,
                                         args.beta, args.ruido, args.latente, args.checkpoint, dispositivo)

    guardado = torch.load(args.checkpoint, map_location=dispositivo, weights_only=True)
    modelo.load_state_dict(guardado["modelo"])
    err_val, _ = errores_por_lote(modelo, x_val, dispositivo)
    err_test, _ = errores_por_lote(modelo, x_test, dispositivo)
    err_inedita, _ = errores_por_lote(modelo, x_inedita, dispositivo)

    # umbral: el percentil 95 del error en validacion de las conocidas
    umbral = float(np.percentile(err_val, 95))
    etiquetas = np.r_[np.zeros(len(err_test)), np.ones(len(err_inedita))]
    auroc = float(roc_auc_score(etiquetas, np.r_[err_test, err_inedita]))
    deteccion = float((err_inedita > umbral).mean())
    falsas_alarmas = float((err_test > umbral).mean())

    guardado.update({"umbral": umbral, "clases_conocidas": conocidas, "clase_inedita": args.inedita})
    torch.save(guardado, args.checkpoint)

    metricas = {
        "modelo": "UD8 VAE convolucional con denoising", "seed": SEED, "clase_inedita": args.inedita,
        "clases_conocidas": conocidas, "epocas": args.epocas, "mejor_epoca": guardado["epoca"],
        "beta": args.beta, "ruido": args.ruido, "latente": args.latente, "lr": args.lr, "lote": args.lote,
        "tam_imagen": 128, "minutos_entrenamiento": round(minutos, 2), "perdida_val_min": round(mejor, 3),
        "mse_val_conocidas": round(float(err_val.mean()), 5), "mse_test_conocidas": round(float(err_test.mean()), 5),
        "mse_test_inedita": round(float(err_inedita.mean()), 5), "umbral_p95_val": round(umbral, 5),
        "auroc_ood_test": round(auroc, 4), "deteccion_inedita_en_umbral": round(deteccion, 4),
        "falsas_alarmas_conocidas_en_umbral": round(falsas_alarmas, 4),
        "mse_test_por_clase": {c: round(float(err_test[np.array(y_test) == c].mean()), 5) for c in conocidas},
    }

    salida = ROOT / "experiments"
    with open(salida / "ud8_historial.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(historial[0]))
        escritor.writeheader()
        escritor.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()} for h in historial)

    estilo()
    FIGURAS.mkdir(parents=True, exist_ok=True)
    metricas["epoca_estable"] = graficar_curva(historial, FIGURAS / "ud8_curva_perdida.png")
    rng = np.random.default_rng(SEED)
    indices = [int(i) for c in conocidas for i in rng.choice(np.flatnonzero(np.array(y_test) == c), 2, replace=False)]
    muestra = torch.cat([x_test[indices], x_inedita[rng.choice(len(x_inedita), 3, replace=False)]])
    nombres = [NOMBRES[y_test[i]] for i in indices] + [f"{NOMBRES[args.inedita]} (inédita)"] * 3
    veces = err_inedita.mean() / err_test.mean()
    if veces >= 1.2:
        titulo = f"Las hojas con {NOMBRES[args.inedita]}, que el VAE nunca vio, tienen {veces:.1f} veces más error"
    else:
        titulo = f"Las hojas con {NOMBRES[args.inedita]} se reconstruyen casi igual que las conocidas"
    graficar_reconstrucciones(modelo, muestra, nombres, dispositivo, FIGURAS / "ud8_reconstrucciones.png", titulo)
    graficar_errores(err_test, err_inedita, umbral, auroc, args.inedita, FIGURAS / "ud8_errores_ood.png")

    (salida / "ud8_metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metricas, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
