"""Junta los resultados de UD6 a UD9 y la fusión tardía en experiments/ablation_summary.csv."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.models.sequence import ENTRADA  # noqa: E402
from backend.models.ud6_resnet import UD6LightResNet  # noqa: E402
from backend.services.pipeline import ET0_ALTA  # noqa: E402
from backend.services.sequence_service import SequenceService  # noqa: E402

EXP = ROOT / "experiments"
COLUMNAS = ["unidad", "modelo", "entrenables", "pct_entrenable", "seg_por_epoca", "metrica", "val", "test"]


def f1_macro(matriz):
    m = np.array(matriz)
    precision, recall = np.diag(m) / m.sum(0), np.diag(m) / m.sum(1)
    return round(float(np.mean(2 * precision * recall / (precision + recall))), 4)


filas = []

ud6 = json.loads((EXP / "outputs_ud6" / "metrics_ud6.json").read_text(encoding="utf-8"))
params = sum(p.numel() for p in UD6LightResNet().parameters())
filas.append(["UD6", "CNN propia", params, 100.0, ud6.get("seg_por_epoca"), "F1 macro",
              ud6.get("val_f1_macro"), f1_macro(ud6["confusion_matrix"])])

nombres = {"cabeza": "ViT solo cabeza", "gradual": "ViT ajuste completo gradual", "lora": "ViT + LoRA"}
for r in pd.read_csv(EXP / "ud7_resultados.csv").itertuples():
    filas.append(["UD7", nombres[r.modo], r.entrenables, r.porcentaje_entrenable, r.seg_por_epoca,
                  "F1 macro", r.f1_val, r.f1_test])

m8 = json.loads((EXP / "ud8_metricas.json").read_text(encoding="utf-8"))
filas.append(["UD8", "VAE de pixeles", 5057347, 100.0, None, "AUROC roya inedita", None, m8["auroc_ood_test"]])
variantes = pd.read_csv(EXP / "ud8_ablacion.csv").set_index("variante")
for nombre, variante in (("VAE de pixeles con latente de 32", "latente 32"),
                         ("VAE de pixeles solo con el centro de la foto", "solo el centro")):
    v = variantes.loc[variante]
    filas.append(["UD8", nombre, v.parametros, 100.0, None, "AUROC roya inedita", None, v.auroc_ood])
for nombre, archivo in (("VAE sobre caracteristicas de la CNN propia", "ud8_vae_cnn_metricas.json"),
                        ("VAE sobre caracteristicas del ViT", "ud8_vae_vit_metricas.json")):
    m = json.loads((EXP / archivo).read_text(encoding="utf-8"))
    filas.append(["UD8", nombre, None, None, None, "AUROC roya inedita", None, round(m["auroc"][0], 4)])

for r in pd.read_csv(EXP / "ud9_comparacion.csv").itertuples():
    filas.append(["UD9", r.modelo, r.parametros, 100.0 if r.parametros else 0.0, r.s_por_epoca or None,
                  "RMSE ET0 mm/dia", r.RMSE_val, r.RMSE_test])

# Fusión tardía: semanas de prueba con ET0 promedio sobre el umbral que la regla marca como secas
clima = pd.read_csv(ROOT / "data" / "sequences" / "test.csv")
servicio = SequenceService(ROOT / "models" / "checkpoints", ROOT / "data" / "sequences" / "scaler_train.json")
et0 = clima["et0_fao_evapotranspiration"].to_numpy()
real, marcada = [], []
for i in range(ENTRADA, len(clima) - 6):
    pronostico = servicio.forecast(clima.iloc[i - ENTRADA:i], "gru").predictions
    real.append(et0[i:i + 7].mean() > ET0_ALTA)
    marcada.append(np.mean(pronostico) > ET0_ALTA)
real, marcada = np.array(real), np.array(marcada)
aciertos = int((real & marcada).sum())
print(f"Fusión: {aciertos} de {real.sum()} semanas secas, {(marcada & ~real).sum()} falsas alarmas en {len(real)} semanas")
filas.append(["UD10", "Fusion tardia con la GRU", None, None, None,
              f"Semanas secas detectadas ({aciertos} de {real.sum()})", None, round(aciertos / real.sum(), 4)])

tabla = pd.DataFrame(filas, columns=COLUMNAS)
tabla.to_csv(EXP / "ablation_summary.csv", index=False)
print(tabla.to_string(index=False))
