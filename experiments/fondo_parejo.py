"""Pega fondo con la forma del negro de la roya en todas las clases, para que el fondo pegado no delate a la roya (SEED = 42)."""
import argparse
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from fondo_negro import con_fondo, fondo_negro, franjas  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datos", type=Path, default=ROOT / "data" / "vision")
    parser.add_argument("--salida", type=Path, default=ROOT / "data" / "vision_fondo_parejo")
    args = parser.parse_args()

    bancos = franjas(args.datos)
    shutil.copytree(args.datos, args.salida)
    rng = random.Random(42)
    for split in ("train", "val", "test"):
        roya = sorted((args.salida / split / "roya_comun").iterdir())
        mascaras = []
        for ruta in roya:
            foto = np.asarray(Image.open(ruta).convert("RGB"))
            mascara = fondo_negro(foto)
            if mascara.mean() > 0.01:  # todo el negro pegado al borde, no solo el de las esquinas
                mascaras.append(mascara)
                Image.fromarray(con_fondo(foto, rng.choice(bancos))).save(ruta, quality=95)
        for clase in ("mancha_gris", "sana", "tizon_norteno"):
            for ruta in sorted((args.salida / split / clase).iterdir()):
                foto = np.asarray(Image.open(ruta).convert("RGB")).copy()
                foto[rng.choice(mascaras)] = 0
                Image.fromarray(con_fondo(foto, rng.choice(bancos))).save(ruta, quality=95)
        print(split, f"{len(mascaras)} de {len(roya)} royas cambiadas, mascaras pegadas tambien en las conocidas")


if __name__ == "__main__":
    main()
