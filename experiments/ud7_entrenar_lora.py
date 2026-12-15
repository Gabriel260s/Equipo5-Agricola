"""UD7: transfer learning con un ViT preentrenado, comparando tres formas de ajustarlo (SEED = 42).

  cabeza   backbone congelado, solo se entrena la capa de salida (punto de partida)
  gradual  se descongela el backbone por etapas, de los bloques de arriba hacia abajo
  lora     backbone congelado + adaptadores LoRA en la atencion (PEFT)

Por cada modo guarda tambien experiments/figures/ud7_gradcam_<modo>.png (Grad-CAM del ViT en prueba).

Uso:  python experiments/ud7_entrenar_lora.py
      python experiments/ud7_entrenar_lora.py --modos lora --rango 4
"""
import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import logging

import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.models.lora import (BACKBONE, CLASES, OBJETIVOS_LORA, TAM, ClasificadorHoja, aplicar_lora,  # noqa: E402
                                 contar_parametros, pesos_entrenables, preparar_imagen)
from backend.models.gradcam_vit import gradcam_vit, superponer  # noqa: E402

SEED = 42
MODOS = ["cabeza", "gradual", "lora"]
NOMBRES = {"mancha_gris": "mancha gris", "roya_comun": "roya común", "sana": "sana", "tizon_norteno": "tizón norteño"}
NOMBRES_MODO = {"cabeza": "Solo cabeza", "gradual": "Descongelación gradual", "lora": "LoRA"}
FIGURAS = ROOT / "experiments" / "figures"
GRIS, ACENTO, NARANJA = "#8c8c8c", "#1f5aa6", "#c26b2e"
COLORES = {"cabeza": GRIS, "gradual": NARANJA, "lora": ACENTO}


def fijar_semilla(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cargar(split, limite=None):
    fotos, etiquetas = [], []
    for indice, clase in enumerate(CLASES):
        rutas = sorted((ROOT / "data" / "vision" / split / clase).iterdir())[:limite]
        for ruta in rutas:
            fotos.append(preparar_imagen(Image.open(ruta)))
            etiquetas.append(indice)
    return torch.stack(fotos), torch.tensor(etiquetas)


# ---------------------------------------------------------------- preparar cada modo

def grupos_descongelables(red):
    """Grupos del backbone de arriba (cerca de la salida) hacia abajo (cerca de la entrada)."""
    bloques = list(red.blocks)
    resto = [m for n, m in red.named_children() if n not in ("blocks", "head", "norm", "fc_norm", "head_drop")]
    sueltos = [p for n, p in red.named_parameters(recurse=False)]  # cls_token y pos_embed
    return bloques, resto, sueltos


def etapa_de(epoca, epocas, etapas):
    return min((epoca - 1) * etapas // epocas, etapas - 1)


def descongelar(red, etapa, etapas):
    """Etapa 0: solo cabeza. Cada etapa suelta mas bloques; la ultima suelta todo."""
    bloques, resto, sueltos = grupos_descongelables(red)
    n = round(len(bloques) * etapa / (etapas - 1)) if etapas > 1 else len(bloques)
    for i, bloque in enumerate(bloques):
        for p in bloque.parameters():
            p.requires_grad = i >= len(bloques) - n
    ultima = etapa == etapas - 1
    for modulo in resto:
        for p in modulo.parameters():
            p.requires_grad = ultima
    for p in sueltos:
        p.requires_grad = ultima
    return n


def preparar_modo(modo, args):
    modelo = ClasificadorHoja(args.backbone, len(CLASES), preentrenado=not args.sin_preentrenar)
    red = modelo.red
    cabeza = list(red.get_classifier().parameters()) + [p for n, p in red.named_parameters()
                                                       if n.startswith(("norm.", "fc_norm."))]
    ids_cabeza = {id(p) for p in cabeza}
    for p in modelo.parameters():
        p.requires_grad = False
    for p in cabeza:
        p.requires_grad = True

    extra = {}
    if modo == "lora":
        extra["capas_lora"] = aplicar_lora(red, args.rango, args.alpha, args.dropout_lora, OBJETIVOS_LORA)
        grupos = [{"params": [p for p in modelo.parameters() if p.requires_grad], "lr": args.lr}]
    elif modo == "gradual":
        # la cabeza aprende rapido; el backbone, ya preentrenado, con una tasa 10 veces menor
        resto = [p for p in modelo.parameters() if id(p) not in ids_cabeza]
        grupos = [{"params": cabeza, "lr": args.lr}, {"params": resto, "lr": args.lr_backbone}]
    else:
        grupos = [{"params": cabeza, "lr": args.lr}]
    optimizador = torch.optim.AdamW(grupos, weight_decay=0.05)
    return modelo, optimizador, extra


# ---------------------------------------------------------------- entrenar y evaluar

@torch.no_grad()
def predecir(modelo, x, dispositivo, lote=128):
    modelo.eval()
    logits = []
    for i in range(0, len(x), lote):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dispositivo == "cuda"):
            logits.append(modelo(x[i:i + lote].to(dispositivo)).float().cpu())
    return torch.cat(logits)


def metricas(logits, y):
    pred = logits.argmax(1).numpy()
    return {"perdida": float(nn.functional.cross_entropy(logits, y)),
            "acc": float(accuracy_score(y, pred)), "f1": float(f1_score(y, pred, average="macro"))}


def entrenar_modo(modo, datos, args, dispositivo):
    fijar_semilla(SEED)
    modelo, optimizador, extra = preparar_modo(modo, args)
    modelo.to(dispositivo)
    programador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=args.epocas)
    escalador = torch.amp.GradScaler("cuda", enabled=dispositivo == "cuda")
    criterio = nn.CrossEntropyLoss(label_smoothing=0.1)
    x_train, y_train = datos["train"]
    x_val, y_val = datos["val"]
    _, total = contar_parametros(modelo)

    generador = torch.Generator().manual_seed(SEED)
    historial, mejor, mejor_estado, etapa_actual = [], None, None, -1
    print(f"\n=== {NOMBRES_MODO[modo]} ({modo}) ===")

    for epoca in range(1, args.epocas + 1):
        if modo == "gradual":
            etapa = etapa_de(epoca, args.epocas, args.etapas)
            if etapa != etapa_actual:
                n = descongelar(modelo.red, etapa, args.etapas)
                etapa_actual = etapa
                print(f"  etapa {etapa}: cabeza + {n} bloques de arriba descongelados"
                      + (" + parches y posiciones" if etapa == args.etapas - 1 else ""))
        entrenables, _ = contar_parametros(modelo)

        modelo.train()
        inicio, suma, aciertos = time.time(), 0.0, 0
        orden = torch.randperm(len(x_train), generator=generador)
        for i in range(0, len(orden), args.lote):
            idx = orden[i:i + args.lote]
            x, y = x_train[idx].to(dispositivo), y_train[idx].to(dispositivo)
            # aumentacion: las hojas se pueden voltear sin cambiar la enfermedad
            h = torch.rand(len(x), device=dispositivo) < 0.5
            v = torch.rand(len(x), device=dispositivo) < 0.5
            x = torch.where(h[:, None, None, None], x.flip(3), x)
            x = torch.where(v[:, None, None, None], x.flip(2), x)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dispositivo == "cuda"):
                salida = modelo(x)
                perdida = criterio(salida, y)
            optimizador.zero_grad(set_to_none=True)
            escalador.scale(perdida).backward()
            escalador.step(optimizador)
            escalador.update()
            suma += perdida.item() * len(y)
            aciertos += (salida.argmax(1) == y).sum().item()
        programador.step()
        segundos = time.time() - inicio

        val = metricas(predecir(modelo, x_val, dispositivo), y_val)
        fila = {"modo": modo, "epoca": epoca, "perdida_train": suma / len(y_train), "acc_train": aciertos / len(y_train),
                "perdida_val": val["perdida"], "acc_val": val["acc"], "f1_val": val["f1"],
                "entrenables": entrenables, "segundos": segundos}
        if modo == "gradual":
            fila["etapa"] = etapa_actual
        historial.append(fila)
        if mejor is None or (val["f1"], -val["perdida"]) > (mejor["f1_val"], -mejor["perdida_val"]):
            mejor = fila
            mejor_estado = copy.deepcopy({k: v.cpu() for k, v in modelo.state_dict().items()})
        print(f"Epoch: {epoca:3d} | Loss: {fila['perdida_train']:.4f} | Val loss: {val['perdida']:.4f} | "
              f"Val acc: {val['acc']:.4f} | Val F1: {val['f1']:.4f} | entrenables: {entrenables:,} | {segundos:.1f} s")

    modelo.load_state_dict(mejor_estado)
    entrenables_final = max(h["entrenables"] for h in historial)
    resultado = {"modelo": modelo, "historial": historial, "mejor_epoca": mejor["epoca"], "total": total,
                 "entrenables": entrenables_final, **extra}
    return resultado


def guardar_modelo(modo, resultado, args):
    base = {"backbone": args.backbone, "clases": CLASES, "tam_imagen": TAM, "seed": SEED,
            "epoca": resultado["mejor_epoca"]}
    if modo == "lora":
        ruta = ROOT / "models" / "lora_adapters" / "ud7_lora.pt"
        base.update({"rango": args.rango, "alpha": args.alpha, "objetivos": list(OBJETIVOS_LORA),
                     "pesos": pesos_entrenables(resultado["modelo"])})
    elif modo == "cabeza":
        ruta = ROOT / "models" / "checkpoints" / "ud7_cabeza.pt"
        base["pesos"] = pesos_entrenables(resultado["modelo"])  # solo la cabeza; el backbone es el de timm
    else:
        ruta = ROOT / "models" / "checkpoints" / "ud7_gradual.pt"
        base["modelo"] = {k: v.cpu() for k, v in resultado["modelo"].state_dict().items()}
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save(base, ruta)
    return ruta


# ---------------------------------------------------------------- figuras

def estilo():
    plt.rcParams.update({"font.family": ["Calibri", "DejaVu Sans"], "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRIS, "axes.titlelocation": "left", "axes.titlesize": 13})


def graficar_curvas(historiales, args, ruta):
    fig, (izq, der) = plt.subplots(1, 2, figsize=(12, 4.5))
    for modo, historial in historiales.items():
        e = [h["epoca"] for h in historial]
        izq.plot(e, [h["perdida_train"] for h in historial], color=COLORES[modo], lw=1.5, ls="--", alpha=0.7)
        izq.plot(e, [h["perdida_val"] for h in historial], color=COLORES[modo], lw=2.5, label=NOMBRES_MODO[modo])
        der.plot(e, [h["f1_val"] for h in historial], color=COLORES[modo], lw=2.5, label=NOMBRES_MODO[modo])
    if "gradual" in historiales:
        cambios = [h["epoca"] for a, h in zip(historiales["gradual"], historiales["gradual"][1:]) if h["etapa"] != a["etapa"]]
        for c in cambios:
            der.axvline(c - 0.5, color=NARANJA, ls=":", lw=1)
        if cambios:
            der.text(cambios[0] - 0.4, der.get_ylim()[1], " se descongelan\n más bloques", color=NARANJA, fontsize=9,
                     va="top")
    izq.set_title("Pérdida (continua: validación, punteada: entrenamiento)")
    izq.set_xlabel("Época")
    izq.set_ylabel("Entropía cruzada")
    der.set_title("Macro-F1 en validación")
    der.set_xlabel("Época")
    der.set_ylabel("Macro-F1")
    der.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)


def graficar_parametros(filas, ruta):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for f in filas:
        ax.scatter(f["porcentaje_entrenable"], f["f1_test"], s=120, color=COLORES[f["modo"]], zorder=3)
        ax.annotate(f"{NOMBRES_MODO[f['modo']]}\n{f['entrenables']:,} parámetros", (f["porcentaje_entrenable"], f["f1_test"]),
                    xytext=(8, -4), textcoords="offset points", fontsize=10, color=COLORES[f["modo"]], va="top")
    ax.set_xscale("log")
    ax.set_xlabel("Parámetros entrenables (% del modelo, escala logarítmica)")
    ax.set_ylabel("Macro-F1 en prueba")
    lora = next((f for f in filas if f["modo"] == "lora"), None)
    otro = max((f for f in filas if f["modo"] != "lora"), key=lambda f: f["f1_test"], default=None)
    if lora and otro and lora["f1_test"] >= otro["f1_test"] - 0.02:
        ax.set_title(f"LoRA entrena el {lora['porcentaje_entrenable']:.2f} % de los parámetros "
                     f"y llega a F1 {lora['f1_test']:.3f} (vs. {otro['f1_test']:.3f})")
    else:
        ax.set_title("Parámetros entrenables contra Macro-F1 en prueba")
    ax.set_xlim(min(f["porcentaje_entrenable"] for f in filas) / 2, 300)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)


def graficar_confusion(matriz, modo, ruta):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matriz, cmap="Blues")
    etiquetas = [NOMBRES[c] for c in CLASES]
    ax.set_xticks(range(len(CLASES)), etiquetas, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASES)), etiquetas)
    for i in range(len(CLASES)):
        for j in range(len(CLASES)):
            ax.text(j, i, matriz[i, j], ha="center", va="center",
                    color="white" if matriz[i, j] > matriz.max() / 2 else "black")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión en prueba ({NOMBRES_MODO[modo]})")
    for borde in ax.spines.values():
        borde.set_visible(False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)


def graficar_gradcam(modelo, x_test, y_test, modo, ruta, por_clase=2):
    """Por cada clase, las primeras fotos de prueba: original y Grad-CAM de la clase predicha."""
    indices = [i for c in range(len(CLASES)) for i in (y_test == c).nonzero().flatten()[:por_clase].tolist()]
    fig, ejes = plt.subplots(len(indices), 2, figsize=(7, 3.2 * len(indices)))
    ejes = np.atleast_2d(ejes)
    for fila, i in enumerate(indices):
        cam, pred, prob = gradcam_vit(modelo, x_test[i])
        real = NOMBRES[CLASES[int(y_test[i])]]
        ejes[fila, 0].imshow(x_test[i].permute(1, 2, 0).numpy())
        ejes[fila, 0].set_title(f"Real: {real}", fontsize=10)
        ejes[fila, 1].imshow(superponer(x_test[i], cam))
        color = ACENTO if pred == int(y_test[i]) else "#b3261e"
        ejes[fila, 1].set_title(f"Grad-CAM, pred: {NOMBRES[CLASES[pred]]} ({prob[pred]:.2f})", fontsize=10, color=color)
        for eje in ejes[fila]:
            eje.axis("off")
    alto = fig.get_figheight()
    fig.suptitle(f"Grad-CAM en prueba ({NOMBRES_MODO[modo]})", x=0.02, y=1 - 0.15 / alto, ha="left", va="top",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / alto))  # deja sitio al titulo general
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- principal

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modos", nargs="+", default=MODOS, choices=MODOS)
    parser.add_argument("--backbone", default=BACKBONE)
    parser.add_argument("--epocas", type=int, default=12)
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="tasa de la cabeza y de LoRA")
    parser.add_argument("--lr-backbone", type=float, default=1e-4, help="tasa del backbone en la descongelacion gradual")
    parser.add_argument("--etapas", type=int, default=4, help="etapas de la descongelacion gradual")
    parser.add_argument("--rango", type=int, default=8, help="rango r de los adaptadores LoRA")
    parser.add_argument("--alpha", type=float, default=16)
    parser.add_argument("--dropout-lora", type=float, default=0.1)
    parser.add_argument("--limite", type=int, help="fotos por clase y split, solo para probar rapido")
    parser.add_argument("--sin-gradcam", action="store_true", help="no generar las figuras de Grad-CAM")
    parser.add_argument("--sin-preentrenar", action="store_true", help="solo para probar el codigo sin internet")
    args = parser.parse_args()

    fijar_semilla(SEED)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dispositivo} | backbone: {args.backbone} | modos: {args.modos}")
    datos = {s: cargar(s, args.limite) for s in ("train", "val", "test")}
    print("Fotos: " + " | ".join(f"{s} {len(y)}" for s, (_, y) in datos.items()))

    historiales, filas, metricas_json = {}, [], {"modelo": "UD7 transfer learning + LoRA", "seed": SEED,
                                                 "backbone": args.backbone, "tam_imagen": TAM, "clases": CLASES,
                                                 "epocas": args.epocas, "lote": args.lote, "lr": args.lr,
                                                 "lr_backbone": args.lr_backbone, "etapas_gradual": args.etapas,
                                                 "lora": {"rango": args.rango, "alpha": args.alpha,
                                                          "dropout": args.dropout_lora, "objetivos": list(OBJETIVOS_LORA)},
                                                 "dispositivo": dispositivo, "modos": {}}
    x_test, y_test = datos["test"]
    estilo()
    FIGURAS.mkdir(parents=True, exist_ok=True)

    for modo in args.modos:
        r = entrenar_modo(modo, datos, args, dispositivo)
        logits_test = predecir(r["modelo"], x_test, dispositivo)
        test = metricas(logits_test, y_test)
        pred = logits_test.argmax(1).numpy()
        mejor = r["historial"][r["mejor_epoca"] - 1]
        ruta = guardar_modelo(modo, r, args)
        historiales[modo] = r["historial"]
        fila = {"modo": modo, "entrenables": r["entrenables"], "total": r["total"],
                "porcentaje_entrenable": round(100 * r["entrenables"] / r["total"], 3),
                "mejor_epoca": r["mejor_epoca"], "f1_val": round(mejor["f1_val"], 4), "acc_val": round(mejor["acc_val"], 4),
                "f1_test": round(test["f1"], 4), "acc_test": round(test["acc"], 4),
                "seg_por_epoca": round(float(np.mean([h["segundos"] for h in r["historial"]])), 2)}
        filas.append(fila)
        matriz = confusion_matrix(y_test, pred, labels=range(len(CLASES)))
        metricas_json["modos"][modo] = {**fila, "checkpoint": ruta.relative_to(ROOT).as_posix(),
                                        "f1_test_por_clase": {c: round(float(f), 4) for c, f in
                                                              zip(CLASES, f1_score(y_test, pred, average=None,
                                                                                   labels=range(len(CLASES))))},
                                        "matriz_confusion_test": matriz.tolist(),
                                        **({"capas_con_lora": len(r["capas_lora"])} if "capas_lora" in r else {})}
        graficar_confusion(matriz, modo, FIGURAS / f"ud7_matriz_confusion_{modo}.png")
        if not args.sin_gradcam:
            graficar_gradcam(r["modelo"], x_test, y_test, modo, FIGURAS / f"ud7_gradcam_{modo}.png")
        print(f"-> {modo}: F1 val {fila['f1_val']} | F1 test {fila['f1_test']} | "
              f"{fila['entrenables']:,} de {fila['total']:,} parametros ({fila['porcentaje_entrenable']} %) | {ruta}")
        del r
        if dispositivo == "cuda":
            torch.cuda.empty_cache()

    salida = ROOT / "experiments"
    columnas = ["modo", "epoca", "etapa", "perdida_train", "acc_train", "perdida_val", "acc_val", "f1_val",
                "entrenables", "segundos"]
    with open(salida / "ud7_historial.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        for historial in historiales.values():
            escritor.writerows({k: round(h[k], 4) if isinstance(h.get(k), float) else h.get(k, "") for k in columnas}
                               for h in historial)
    with open(salida / "ud7_resultados.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    graficar_curvas(historiales, args, FIGURAS / "ud7_curvas.png")
    graficar_parametros(filas, FIGURAS / "ud7_parametros_vs_f1.png")
    (salida / "ud7_metricas.json").write_text(json.dumps(metricas_json, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nTabla UD7 (mejor epoca segun F1 de validacion):")
    print(f"{'modo':<9}{'entrenables':>14}{'%':>9}{'F1 val':>9}{'F1 test':>9}{'Acc test':>10}{'s/epoca':>9}")
    for f in filas:
        print(f"{f['modo']:<9}{f['entrenables']:>14,}{f['porcentaje_entrenable']:>9}{f['f1_val']:>9}"
              f"{f['f1_test']:>9}{f['acc_test']:>10}{f['seg_por_epoca']:>9}")


if __name__ == "__main__":
    main()
