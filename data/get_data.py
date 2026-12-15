"""Descarga y divide los datos del Equipo 5 sin fuga de informacion (SEED = 42)."""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import urllib.request
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

CLASES = {
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "mancha_gris",
    "Corn_(maize)___Common_rust_": "roya_comun",
    "Corn_(maize)___Northern_Leaf_Blight": "tizon_norteno",
    "Corn_(maize)___healthy": "sana",
}
FUENTE_FOTOS = "PlantVillage, Kaggle mohitsingh1804/plantvillage"
LICENCIA_FOTOS = "GPL-2.0"

VARIABLES = ["et0_fao_evapotranspiration", "shortwave_radiation_sum", "temperature_2m_mean",
             "temperature_2m_max", "temperature_2m_min", "rain_sum", "precipitation_hours",
             "relative_humidity_2m_mean", "wind_speed_10m_max", "vapour_pressure_deficit_max"]
URL_CLIMA = ("https://archive-api.open-meteo.com/v1/archive?latitude=14.4558&longitude=-87.6397"
             "&start_date=2020-01-01&end_date=2024-12-31&timezone=auto&format=csv&daily=" + ",".join(VARIABLES))
FUENTE_CLIMA = "Open-Meteo, Valle de Comayagua 2020-2024"
LICENCIA_CLIMA = "CC BY 4.0"


def fila(ruta, modalidad, split, fuente, licencia, objetivo):
    return {"ruta": ruta.relative_to(ROOT).as_posix(), "modalidad": modalidad, "split": split,
            "tamano_kb": round(ruta.stat().st_size / 1024, 1), "fuente_open_data": fuente,
            "licencia": licencia, "ground_truth": objetivo}


def hoja(p):  # nombre de la hoja sin el codigo inicial ni "copy"
    nombre = p.name.split("___")[-1]
    return re.sub(r"( copy( \d+)?)+(?=\.\w+$)", "", nombre, flags=re.I).lower()


def dividir_fotos(origen, manifest):
    rng = random.Random(SEED)
    vistas = set()
    for split in ("train", "val", "test"):
        shutil.rmtree(DATA / "vision" / split, ignore_errors=True)

    for carpeta, clase in CLASES.items():
        fotos = sorted((p for d in origen.rglob(carpeta) if d.is_dir() for p in d.iterdir()), key=lambda p: p.name)
        unicas = []
        for p in fotos:  # una foto repetida podria caer en train y en test
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h not in vistas:
                vistas.add(h)
                unicas.append(p)

        grupos = {}
        for p in unicas:
            grupos.setdefault(hoja(p), []).append(p)

        claves = sorted(grupos)
        rng.shuffle(claves)
        n_train, n_val = round(len(claves) * 0.70), round(len(claves) * 0.15)
        for i, k in enumerate(claves):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            for p in grupos[k]:  # todas las fotos de la misma hoja van al mismo grupo
                destino = DATA / "vision" / split / clase / p.name
                destino.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, destino)
                manifest.append(fila(destino, "imagen", split, FUENTE_FOTOS, LICENCIA_FOTOS, clase))


def dividir_clima(manifest):
    carpeta = DATA / "sequences"
    carpeta.mkdir(parents=True, exist_ok=True)
    lineas = urllib.request.urlopen(URL_CLIMA, timeout=60).read().decode("utf-8").splitlines()
    inicio = next(i for i, linea in enumerate(lineas) if linea.startswith("time,"))
    dias = [r for r in csv.reader(lineas[inicio + 1:]) if r]

    # por fechas y sin mezclar: train es el pasado y test el futuro
    n = len(dias)
    partes = {"train": dias[:int(n * 0.70)], "val": dias[int(n * 0.70):int(n * 0.85)], "test": dias[int(n * 0.85):]}
    for split, filas in partes.items():
        ruta = carpeta / f"{split}.csv"
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["fecha"] + VARIABLES] + filas)
        manifest.append(fila(ruta, "serie_temporal", split, FUENTE_CLIMA, LICENCIA_CLIMA, "ET0 de los proximos 7 dias"))

    # media y desviacion calculadas solo con train
    escala = {}
    for nombre, valores in zip(VARIABLES, list(zip(*partes["train"]))[1:]):
        v = [float(x) for x in valores]
        media = sum(v) / len(v)
        escala[nombre] = {"media": media, "desv": (sum((x - media) ** 2 for x in v) / len(v)) ** 0.5}
    (carpeta / "scaler_train.json").write_text(json.dumps(escala, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fotos", type=Path, help="carpeta local con las carpetas Corn_(maize)___*")
    args = parser.parse_args()
    if args.fotos:
        origen = args.fotos
    else:
        import kagglehub
        origen = Path(kagglehub.dataset_download("mohitsingh1804/plantvillage"))

    manifest = []
    dividir_fotos(origen, manifest)
    dividir_clima(manifest)
    with open(DATA / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)

    mb = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file()) / 2**20
    print(f"{len(manifest)} archivos en manifest.csv, /data ocupa {mb:.1f} MB")


if __name__ == "__main__":
    main()
