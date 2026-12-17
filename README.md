# AgroVision — Vigilancia Agrícola de Cultivos y Pronóstico de Estrés Hídrico (Equipo 5)

Aplicación desarrollada para la asignatura **1905 Sistemas Inteligentes** (UNITEC). Integra modelos de visión por computadora y series temporales en una arquitectura de tres capas para apoyar el monitoreo de cultivos de maíz y el pronóstico de evapotranspiración de referencia (**ET0**).

---

## 1. Arquitectura general

El sistema está organizado en tres capas desacopladas:

1. **Capa 1 — Datos (`data/`):**
   - Imágenes de hojas de maíz (PlantVillage: `mancha_gris`, `roya_comun`, `tizon_norteno`, `sana`) particionadas en `train`, `val` y `test` sin fuga de datos entre particiones.
   - Series meteorológicas diarias (Open-Meteo, Valle de Comayagua 2020–2024, 10 variables) en `data/sequences/` con escalador `scaler_train.json` y trazabilidad en `manifest.csv`.
   - Clima reciente real (nov–dic 2026) en `data/sequences/clima_2026.csv` para pronosticar sobre datos actuales.
2. **Capa 2 — Lógica DL y Orquestación (`backend/`):**
   - `RNAPBackendService` (`backend/services/pipeline.py`) centraliza la carga única de checkpoints, validación de entradas, inferencia, fusión tardía y manejo de errores, exponiendo respuestas estructuradas (`backend/schemas/responses.py`).
   - El frontend **no** carga checkpoints ni ejecuta inferencia directamente; consume únicamente `RNAPBackendService`.
3. **Capa 3 — Presentación (`frontend/`):**
   - Aplicación web interactiva en **Streamlit** (**AgroVision**) con 5 secciones: Inicio, Diagnóstico foliar, Detección de anomalías (OOD), Pronóstico hídrico (7 días, con fusión tardía) y Resultados y evaluación.

---

## 2. Estructura del proyecto

```text
Equipo5-Agricola/
├── backend/
│   ├── models/
│   │   ├── ud6_resnet.py        # UD6LightResNet: CNN residual ligera propia (UD6)
│   │   ├── lora.py              # ClasificadorHoja (ViT timm) + adaptadores LoRA (UD7)
│   │   ├── gradcam_vit.py       # Grad-CAM para el ViT (UD7)
│   │   ├── vae.py               # VAEConv y funciones de reconstrucción (UD8)
│   │   └── sequence.py          # ModeloET0 (RNN / LSTM / GRU, UD9)
│   ├── schemas/
│   │   └── responses.py         # Dataclasses de entrada/salida del backend
│   └── services/
│       ├── cnn_service.py       # CNN propia + Grad-CAM (UD6)
│       ├── diagnostico_lora.py  # ClasificadorLoRA: carga ud7_lora.pt e infiere con Grad-CAM (UD7)
│       ├── transfer_service.py  # Transfer Learning / LoRA (UD7): LoRA > gradual > cabeza
│       ├── ood.py               # DetectorOOD (UD8)
│       ├── vae_service.py       # Envoltorio validado de DetectorOOD (UD8)
│       ├── sequence_service.py  # Pronóstico ET0 a 7 días con RNN, LSTM o GRU (UD9)
│       └── pipeline.py          # Orquestador central RNAPBackendService + fusión tardía
├── data/
│   ├── get_data.py              # Descarga y partición reproducible (SEED=42)
│   ├── manifest.csv
│   ├── sequences/               # train.csv, val.csv, test.csv, clima_2026.csv, scaler_train.json
│   └── vision/                  # train/, val/, test/
├── docs/
│   └── Arquitectura_3capas_Equipo5.png
├── experiments/
│   ├── figures/                 # Gráficas de UD7, UD8 y UD9
│   ├── outputs_ud6/             # Métricas, historial, curvas, matriz de confusión y Grad-CAM de UD6
│   ├── train_ud6.py             # Entrenamiento UD6
│   ├── ud7_entrenar_lora.py     # Entrenamiento UD7: cabeza, gradual y LoRA
│   ├── ud7_resultados.csv, ud7_metricas.json, ud7_historial.csv
│   ├── ud8_entrenar_vae.py      # Entrenamiento y evaluación UD8
│   ├── ud8_hito3.py             # Ablación de beta, ruido y latente, prueba del fondo negro y UMAP (UD8)
│   ├── ud8_metricas.json, ud8_historial.csv, ud8_clase_inedita.csv, ud8_ablacion.csv
│   ├── ud9_pronostico_et0.ipynb # Entrenamiento y comparación RNN / LSTM / GRU (UD9)
│   ├── ud9_resultados.csv, ud9_comparacion.csv
│   ├── armar_ablacion.py        # Junta los resultados de UD6 a UD9
│   └── ablation_summary.csv     # Tabla de ablación general
├── frontend/
│   ├── app.py                   # Punto de entrada Streamlit (AgroVision)
│   ├── components/
│   │   └── ui_helpers.py        # Validación de imágenes, estilos y helpers
│   └── views/
│       ├── home.py              # Dashboard principal
│       ├── leaf_diagnosis.py    # Diagnóstico foliar (UD6 / UD7)
│       ├── anomaly_detection.py # Detección OOD (UD8)
│       ├── water_forecast.py    # Pronóstico ET0 a 7 días con Plotly (UD9) + fusión tardía
│       └── evaluation.py        # Resultados experimentales reales
├── models/
│   ├── checkpoints/             # ud6_cnn.pt, ud7_cabeza.pt, ud7_gradual.pt, ud8_vae.pt, rnn_ud9.pt, lstm_ud9.pt, gru_ud9.pt
│   └── lora_adapters/           # ud7_lora.pt (solo pesos LoRA + cabeza)
├── requirements.txt
└── README.md
```

---

## 3. Estado actual de las funcionalidades

Todos los módulos están **funcionales** y se reentrenaron con la partición corregida (sin fuga de datos).

| Módulo                         | Unidad      | Checkpoint                         | Resultado en test                                         |
| :----------------------------- | :---------- | :--------------------------------- | :-------------------------------------------------------- |
| Clasificación CNN + Grad-CAM   | UD6         | `ud6_cnn.pt`                       | Macro-F1 0.981, exactitud 98.6 %                          |
| Transfer Learning + LoRA       | UD7         | `lora_adapters/ud7_lora.pt`        | Macro-F1 0.981 entrenando el 2 % de los parámetros        |
| Detección de anomalías (OOD)   | UD8         | `ud8_vae.pt`                       | AUROC 0.953 con `roya_comun` como clase inédita           |
| Pronóstico hídrico ET0         | UD9         | `rnn_ud9.pt`, `lstm_ud9.pt`, `gru_ud9.pt` | RMSE GRU 0.817 mm/día (LSTM 0.840, RNN 0.858)      |
| Fusión tardía (Visión + Clima) | Integración | —                                  | Regla de riesgo bajo / medio / alto (ver sección 6)       |

---

## 4. Requisitos e instalación

- Python 3.10 o superior (probado en Python 3.13 y 3.14).
- Instalar dependencias:

```bash
pip install -r requirements.txt
```

---

## 5. Ejecución de la aplicación

Desde la raíz del repositorio (`Equipo5-Agricola`):

```bash
python -m streamlit run frontend/app.py
```

La aplicación inicia en `http://localhost:8501`. Si falta algún checkpoint, el módulo correspondiente se muestra como pendiente y el resto sigue funcionando.

Para regenerar la tabla de ablación general:

```bash
python experiments/armar_ablacion.py
```

---

## 6. Detalle por unidad

Todos los modelos se conectan a través de `backend/services/` y devuelven los esquemas de `backend/schemas/responses.py`. Los clasificadores (UD6 y UD7) devuelven `ClassificationResponse` con `predicted_class`, `confidence`, `probabilities` y `gradcam` (imagen RGB `(H, W, 3)`).

### UD6 — CNN propia y Grad-CAM

- **Modelo:** `UD6LightResNet` (`backend/models/ud6_resnet.py`), CNN residual ligera de 2.76 M parámetros.
- **Entrenamiento:** `python experiments/train_ud6.py`; resultados en `experiments/outputs_ud6/`.
- **Servicio:** `CNNService` carga `models/checkpoints/ud6_cnn.pt` y genera el Grad-CAM.
- **Resultado:** exactitud en test 98.6 % (mejor época 21, exactitud en validación 98.9 %).

### UD7 — Transfer Learning y PEFT/LoRA

- **Modelo:** `backend/models/lora.py` (ViT de timm + LoRA en la atención) y `backend/models/gradcam_vit.py`.
- **Entrenamiento:** `python experiments/ud7_entrenar_lora.py` compara tres modos (solo cabeza, descongelación gradual y LoRA) y guarda `ud7_resultados.csv`, `ud7_metricas.json`, `ud7_historial.csv` y las figuras `experiments/figures/ud7_*.png`.
- **Servicio:** `TransferService` usa `models/lora_adapters/ud7_lora.pt` y, como respaldo, `ud7_gradual.pt` o `ud7_cabeza.pt`.

| Modo    | Parámetros entrenables | Macro-F1 val | Macro-F1 test | Acc test |
| :------ | ---------------------: | -----------: | ------------: | -------: |
| Cabeza  |         1,156 (0.02 %) |        0.954 |         0.934 |    0.952 |
| Gradual |      5,525,188 (100 %) |        0.987 |         0.984 |    0.988 |
| LoRA    |       111,748 (1.98 %) |        0.979 |         0.981 |    0.986 |

### UD8 — Detección de anomalías OOD

- **Modelo:** VAE convolucional con denoising (`backend/models/vae.py`), entrenado solo con `mancha_gris`, `sana` y `tizon_norteno`; `roya_comun` se reserva como clase inédita.
- **Servicio:** `VAEService` envuelve `DetectorOOD` (`backend/services/ood.py`) y devuelve `AnomalyResponse`. Una hoja es anómala si su error de reconstrucción supera el percentil 95 de validación.
- **Resultado:** AUROC 0.953; con el umbral detecta el 64.8 % de las hojas inéditas con 4.3 % de falsas alarmas.
- **Ablación (`ud8_hito3.py`, `ud8_ablacion.csv`):** variantes de beta (0.1 y 4), ruido (0 y 0.15) y latente (32 y 256). La mejor es latente 32 (AUROC 0.968). Recortar solo el centro de la hoja baja el AUROC a 0.521, lo que muestra que el modelo depende del fondo negro de las fotos. Incluye mapa UMAP del espacio latente (`figures/ud8_umap.png`).

### UD9 — Series temporales ET0

- **Modelo:** `ModeloET0` (`backend/models/sequence.py`) con RNN, LSTM o GRU; ventana de 30 días y pronóstico a 7 días.
- **Servicio:** `SequenceService` carga los tres checkpoints; en la app se elige el modelo y la partición, incluido el clima real de nov–dic 2026.
- **Comparación (`ud9_comparacion.csv`):**

| Modelo                         | Parámetros | RMSE val | RMSE test | MAE test |
| :----------------------------- | ---------: | -------: | --------: | -------: |
| RNN                            |     13,639 |    0.874 |     0.858 |    0.658 |
| LSTM                           |     53,191 |    0.863 |     0.840 |    0.629 |
| GRU                            |     40,007 |    0.852 |     0.817 |    0.629 |
| Ingenuo (repite el último día) |          0 |    1.000 |     1.024 |    0.785 |

### Fusión tardía (Visión + Series temporales)

`RNAPBackendService.fuse_results(classification, anomaly, forecast)` combina el diagnóstico de la hoja con el pronóstico de ET0:

- La hoja cuenta como **enferma** si el clasificador predice una enfermedad o si el VAE la marca como anómala.
- El clima cuenta como **seco** si la ET0 promedio de los 7 días supera 5.1 mm/día (percentil 75 de la ET0 diaria en train).
- **Riesgo alto:** enferma y seco. **Medio:** solo una de las dos. **Bajo:** ninguna.
- La recomendación sugiere tratar la enfermedad, revisar con un agrónomo si la hoja es desconocida y reforzar el riego si el clima es seco. Se muestra en la sección de Pronóstico hídrico después de analizar una hoja en Diagnóstico foliar.
