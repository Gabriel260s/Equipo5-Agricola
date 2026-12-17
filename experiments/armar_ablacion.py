"""Junta los resultados de UD6 a UD9 en experiments/ablation_summary.csv."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.models.ud6_resnet import UD6LightResNet  # noqa: E402

EXP = ROOT / "experiments"
COLUMNAS = ["unidad", "modelo", "entrenables", "pct_entrenable", "seg_por_epoca", "metrica", "val", "test"]


def f1_macro(matriz):
    m = np.array(matriz)
    precision, recall = np.diag(m) / m.sum(0), np.diag(m) / m.sum(1)
    return round(float(np.mean(2 * precision * recall / (precision + recall))), 4)


filas = []

ud6 = json.loads((EXP / "outputs_ud6" / "metrics_ud6.json").read_text(encoding="utf-8"))
params = sum(p.numel() for p in UD6LightResNet().parameters())
filas.append(["UD6", "CNN propia", params, 100.0, None, "F1 macro", None, f1_macro(ud6["confusion_matrix"])])

nombres = {"cabeza": "ViT solo cabeza", "gradual": "ViT ajuste completo gradual", "lora": "ViT + LoRA"}
for r in pd.read_csv(EXP / "ud7_resultados.csv").itertuples():
    filas.append(["UD7", nombres[r.modo], r.entrenables, r.porcentaje_entrenable, r.seg_por_epoca,
                  "F1 macro", r.f1_val, r.f1_test])

m8 = json.loads((EXP / "ud8_metricas.json").read_text(encoding="utf-8"))
filas.append(["UD8", "VAE de pixeles", 5057347, 100.0, None, "AUROC roya inedita", None, m8["auroc_ood_test"]])
for nombre, archivo in (("VAE sobre caracteristicas de la CNN propia", "ud8_vae_cnn_metricas.json"),
                        ("VAE sobre caracteristicas del ViT", "ud8_vae_vit_metricas.json")):
    m = json.loads((EXP / archivo).read_text(encoding="utf-8"))
    filas.append(["UD8", nombre, None, None, None, "AUROC roya inedita", None, round(m["auroc"][0], 4)])

for r in pd.read_csv(EXP / "ud9_comparacion.csv").itertuples():
    filas.append(["UD9", r.modelo, r.parametros, 100.0 if r.parametros else 0.0, r.s_por_epoca or None,
                  "RMSE ET0 mm/dia", r.RMSE_val, r.RMSE_test])

tabla = pd.DataFrame(filas, columns=COLUMNAS)
tabla.to_csv(EXP / "ablation_summary.csv", index=False)
print(tabla.to_string(index=False))
