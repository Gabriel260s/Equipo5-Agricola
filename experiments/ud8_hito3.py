"""UD8, Hito 3: ablacion del VAE, prueba del fondo negro y mapa UMAP del espacio latente (SEED = 42)."""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ud8_entrenar_vae import (ACENTO, FIGURAS, GRIS, NOMBRES, ROOT, cargar, entrenar, errores_por_lote,  # noqa: E402
                              estilo, fijar_semilla)
from backend.models.vae import VAEConv, error_reconstruccion  # noqa: E402

INEDITA = "roya_comun"
CONOCIDAS = ["mancha_gris", "sana", "tizon_norteno"]
VARIANTES = [
    ("base", 1.0, 0.05, 128, False),
    ("beta 0.1", 0.1, 0.05, 128, False),
    ("beta 4", 4.0, 0.05, 128, False),
    ("sin ruido", 1.0, 0.0, 128, False),
    ("ruido 0.15", 1.0, 0.15, 128, False),
    ("latente 32", 1.0, 0.05, 32, False),
    ("latente 256", 1.0, 0.05, 256, False),
    ("solo el centro", 1.0, 0.05, 128, True),
]
OSCURO = 0.12


def recortar_centro(fotos):
    centro = fotos[:, :, 32:96, 32:96].float()
    return F.interpolate(centro, size=128, mode="bilinear", align_corners=False).round().clamp(0, 255).to(torch.uint8)


def fraccion_negra(fotos):
    return (fotos.float().mean(1) / 255.0 < OSCURO).float().mean((1, 2)).numpy()


@torch.no_grad()
def error_en_hoja(modelo, fotos, dispositivo, lote=128):
    errores = []
    for i in range(0, len(fotos), lote):
        x = fotos[i:i + lote].to(dispositivo).float() / 255.0
        _, reconstruccion, _ = error_reconstruccion(modelo, x)
        hoja = (x.mean(1) > OSCURO).float()
        # se aleja 3 pixeles de la orilla del fondo negro
        hoja = 1 - F.max_pool2d(1 - hoja[:, None], 7, 1, 3)[:, 0]
        error = ((reconstruccion - x) ** 2).mean(1)
        errores.append(((error * hoja).sum((1, 2)) / hoja.sum((1, 2)).clamp(min=1)).cpu())
    return torch.cat(errores).numpy()


def auroc(conocidas, inedita):
    return float(roc_auc_score(np.r_[np.zeros(len(conocidas)), np.ones(len(inedita))], np.r_[conocidas, inedita]))


def correr(nombre, beta, ruido, latente, recorte, datos, dispositivo, carpeta):
    x_train, x_val, x_test, x_inedita = (recortar_centro(x) if recorte else x for x in datos)
    fijar_semilla(42)
    modelo = VAEConv(latente=latente).to(dispositivo)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    programador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=40)
    checkpoint = carpeta / "vae.pt"
    _, _, minutos = entrenar(modelo, optimizador, programador, x_train, x_val, 40, 64, beta, ruido, latente,
                             checkpoint, dispositivo, verbose=False)
    guardado = torch.load(checkpoint, map_location=dispositivo, weights_only=True)
    modelo.load_state_dict(guardado["modelo"])
    modelo.eval()

    err_val, _ = errores_por_lote(modelo, x_val, dispositivo)
    err_test, _ = errores_por_lote(modelo, x_test, dispositivo)
    err_inedita, _ = errores_por_lote(modelo, x_inedita, dispositivo)
    umbral = np.percentile(err_val, 95)
    sin_negro = fraccion_negra(x_inedita) < 0.01
    fila = {
        "variante": nombre, "beta": beta, "ruido": ruido, "latente": latente, "recorte_centro": recorte,
        "parametros": sum(p.numel() for p in modelo.parameters()), "mejor_epoca": guardado["epoca"],
        "minutos": round(minutos, 2), "mse_test_conocidas": round(float(err_test.mean()), 5),
        "auroc_ood": round(auroc(err_test, err_inedita), 4),
        "auroc_solo_hoja": round(auroc(error_en_hoja(modelo, x_test, dispositivo),
                                       error_en_hoja(modelo, x_inedita, dispositivo)), 4),
        "roya_sin_negro": int(sin_negro.sum()),
        "auroc_roya_sin_negro": round(auroc(err_test, err_inedita[sin_negro]), 4) if sin_negro.sum() >= 20 else "",
        "deteccion_en_umbral": round(float((err_inedita > umbral).mean()), 4),
        "falsas_alarmas_en_umbral": round(float((err_test > umbral).mean()), 4),
    }
    print(" | ".join(f"{k}: {v}" for k, v in fila.items()))
    return fila


def graficar_ablacion(filas, ruta):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(filas))[::-1]
    for yi, f in zip(y, filas):
        ax.plot([f["auroc_solo_hoja"], f["auroc_ood"]], [yi, yi], color=GRIS, lw=1, alpha=0.6)
        ax.scatter(f["auroc_ood"], yi, color=GRIS, s=60, zorder=3)
        ax.scatter(f["auroc_solo_hoja"], yi, color=ACENTO, s=60, zorder=3)
    arriba = filas[0]
    izquierda, derecha = sorted([(arriba["auroc_solo_hoja"], "solo la hoja", ACENTO), (arriba["auroc_ood"], "foto completa", GRIS)])
    ax.text(izquierda[0] - 0.01, y[0] + 0.45, izquierda[1], color=izquierda[2], ha="right", fontweight="bold")
    ax.text(derecha[0] + 0.01, y[0] + 0.45, derecha[1], color=derecha[2], ha="left", fontweight="bold")
    ax.axvline(0.5, color=GRIS, ls=":", lw=1.2)
    ax.text(0.505, y[-1] - 0.45, "azar", color=GRIS, fontsize=10)
    ax.set_yticks(y, [f["variante"] for f in filas])
    ax.set_xlim(min(0.3, np.floor(min(f["auroc_solo_hoja"] for f in filas) * 20) / 20 - 0.05), 1.0)
    ax.set_ylim(y[-1] - 0.8, y[0] + 0.9)
    completas = [f for f in filas if not f["recorte_centro"]]
    centro = next(f for f in filas if f["recorte_centro"])
    if min(f["auroc_ood"] for f in completas) >= 0.7:
        ax.set_title(f"Con la foto completa todas pasan de {np.floor(min(f['auroc_ood'] for f in completas) * 100) / 100:.2f}, "
                     f"y solo con el centro de la hoja el AUROC cae a {centro['auroc_ood']:.2f}")
    else:
        ax.set_title(f"Sin el fondo negro ninguna variante pasa de {max(f['auroc_ood'] for f in filas):.2f}, "
                     "el VAE no distingue la roya de las hojas conocidas")
    ax.set_xlabel("AUROC de la roya común contra las clases conocidas, en prueba")
    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)


def graficar_umap(dispositivo, ruta):
    import umap

    guardado = torch.load(ROOT / "models" / "checkpoints" / "ud8_vae.pt", map_location=dispositivo, weights_only=True)
    modelo = VAEConv(latente=guardado["latente"]).to(dispositivo)
    modelo.load_state_dict(guardado["modelo"])
    modelo.eval()
    x_test, y_test = cargar("test", CONOCIDAS + [INEDITA])
    _, latentes = errores_por_lote(modelo, x_test, dispositivo)
    puntos = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(latentes)
    y_test = np.array(y_test)

    vecinos = np.argsort(((puntos[:, None] - puntos[None]) ** 2).sum(-1), axis=1)[:, 1:11]
    roya = y_test == INEDITA
    pureza = float((roya[vecinos[roya]]).mean())

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(*puntos[~roya].T, s=10, color="#c4c4c4")
    ax.scatter(*puntos[roya].T, s=12, color=ACENTO)
    alto = np.ptp(puntos[:, 1])
    usados = []
    for clase in CONOCIDAS + [INEDITA]:
        cx, cy = np.median(puntos[y_test == clase], axis=0)
        while any(abs(cx - ux) < alto * 0.2 and abs(cy - uy) < alto * 0.05 for ux, uy in usados):
            cy -= alto * 0.06
        usados.append((cx, cy))
        color = ACENTO if clase == INEDITA else "#555555"
        ax.text(cx, cy, NOMBRES[clase], color=color, fontweight="bold", ha="center",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))
    titulo = ("La roya común forma su propio grupo en el espacio latente" if pureza >= 0.8
              else "La roya común se mezcla con las clases conocidas en el espacio latente")
    ax.set_title(titulo)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return pureza


def leer_ablacion():
    with open(ROOT / "experiments" / "ud8_ablacion.csv", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    for f in filas:
        f["recorte_centro"] = f["recorte_centro"] == "True"
        f["auroc_ood"], f["auroc_solo_hoja"] = float(f["auroc_ood"]), float(f["auroc_solo_hoja"])
    return filas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solo-figuras", action="store_true", help="redibuja las figuras desde ud8_ablacion.csv")
    args = parser.parse_args()
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    if args.solo_figuras:
        estilo()
        graficar_ablacion(leer_ablacion(), FIGURAS / "ud8_ablacion.png")
        graficar_umap(dispositivo, FIGURAS / "ud8_umap.png")
        return
    datos = (cargar("train", CONOCIDAS)[0], cargar("val", CONOCIDAS)[0], cargar("test", CONOCIDAS)[0],
             cargar("test", [INEDITA])[0])
    print(f"Dispositivo: {dispositivo} | train {len(datos[0])} | val {len(datos[1])} | test {len(datos[2])} | "
          f"roya {len(datos[3])}")
    print(f"Fotos de prueba con mas de 1% de pixeles negros: conocidas {(fraccion_negra(datos[2]) > 0.01).sum()} "
          f"de {len(datos[2])} | roya {(fraccion_negra(datos[3]) > 0.01).sum()} de {len(datos[3])}")

    with tempfile.TemporaryDirectory() as carpeta:
        filas = [correr(*v, datos, dispositivo, Path(carpeta)) for v in VARIANTES]

    with open(ROOT / "experiments" / "ud8_ablacion.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    estilo()
    graficar_ablacion(filas, FIGURAS / "ud8_ablacion.png")
    pureza = graficar_umap(dispositivo, FIGURAS / "ud8_umap.png")
    print(f"UMAP: de los 10 vecinos de cada foto de roya, {pureza:.0%} tambien son roya")


if __name__ == "__main__":
    main()
