"""Cambia el fondo negro de las fotos de roya por fondos reales tomados de las otras clases (SEED = 42)."""
import argparse
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
NEGRO = 30  # un pixel con todos sus canales por debajo de esto cuenta como fondo negro


def franjas(datos):
    """Franjas limpias de fondo, sin hoja, en los bordes de las fotos de entrenamiento de las otras clases."""
    salida = []
    for clase in ("mancha_gris", "tizon_norteno"):
        for ruta in sorted((datos / "train" / clase).iterdir()):
            foto = np.asarray(Image.open(ruta).convert("RGB").resize((256, 256)))
            x = foto / 255
            sat = (x.max(2) - x.min(2)) / (x.max(2) + 1e-6)
            claro = x.max(2)
            limpia = (sat.mean(0) < 0.12) & (claro.mean(0) > 0.25) & (claro.mean(0) < 0.8) & (claro.std(0) < 0.07)
            for lado in (limpia, limpia[::-1]):
                n = 0
                while n < 256 and lado[n]:
                    n += 1
                if n >= 48:
                    salida.append(foto[:, :n] if lado is limpia else foto[:, 256 - n:])
    return salida


def fondo_negro(foto):
    """Mascara del fondo negro: solo los pixeles negros conectados con el borde de la foto."""
    negro = foto.max(2) < NEGRO
    zonas, _ = ndimage.label(negro)
    borde = np.unique(np.concatenate([zonas[0], zonas[-1], zonas[:, 0], zonas[:, -1]]))
    return np.isin(zonas, borde[borde > 0])


def con_fondo(foto, franja):
    ancho = foto.shape[1]
    fondo = np.concatenate([franja, franja[:, ::-1]] * (ancho // franja.shape[1] + 2), axis=1)[:, :ancho]
    mascara = Image.fromarray(fondo_negro(foto).astype("uint8") * 255).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1))
    m = np.asarray(mascara, dtype=float)[..., None] / 255
    return (foto * (1 - m) + fondo[:foto.shape[0]] * m).astype("uint8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datos", type=Path, default=ROOT / "data" / "vision")
    parser.add_argument("--salida", type=Path, default=ROOT / "data" / "vision_sin_fondo_negro")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bancos = franjas(args.datos)
    shutil.copytree(args.datos, args.salida)
    cambiadas = 0
    for ruta in sorted(args.salida.glob("*/roya_comun/*")):
        foto = np.asarray(Image.open(ruta).convert("RGB"))
        esquinas = np.concatenate([foto[:8, :8].ravel(), foto[:8, -8:].ravel(), foto[-8:, :8].ravel(), foto[-8:, -8:].ravel()])
        if (esquinas < 15).mean() > 0.5:  # esta foto tiene fondo negro
            franja = random.Random(f"{args.seed}{ruta.name}").choice(bancos)
            Image.fromarray(con_fondo(foto, franja)).save(ruta, quality=95)
            cambiadas += 1
    print(f"{len(bancos)} franjas de fondo, {cambiadas} fotos de roya cambiadas en {args.salida}")


if __name__ == "__main__":
    main()
