# AgroVision — Vigilancia Agrícola de Cultivos y Pronóstico de Estrés Hídrico (Equipo 5)

Aplicación desarrollada para la asignatura **1905 Sistemas Inteligentes** (UNITEC). Integra modelos de visión por computadora y series temporales en una arquitectura de tres capas para apoyar el monitoreo de cultivos de maíz y el pronóstico de evapotranspiración de referencia (**ET0**).

---

## 1. Arquitectura general

El sistema está organizado en tres capas desacopladas:

1. **Capa 1 — Datos (`data/`):**
   - Imágenes de hojas de maíz (PlantVillage: `mancha_gris`, `roya_comun`, `tizon_norteno`, `sana`) particionadas en `train`, `val` y `test`.
   - Series meteorológicas diarias (Open-Meteo, Valle de Comayagua 2020–2024, 10 variables) en `data/sequences/` con escalador `scaler_train.json` y trazabilidad en `manifest.csv`.
2. **Capa 2 — Lógica DL y Orquestación (`backend/`):**
   - `RNAPBackendService` (`backend/services/pipeline.py`) centraliza la carga única de checkpoints, validación de entradas, inferencia y manejo de errores, exponiendo respuestas estructuradas (`backend/schemas/responses.py`).
   - El frontend **no** carga checkpoints ni ejecuta inferencia directamente; consume únicamente `RNAPBackendService`.
3. **Capa 3 — Presentación (`frontend/`):**
   - Aplicación web interactiva en **Streamlit** (**AgroVision**) con 5 secciones: Inicio, Diagnóstico foliar, Detección de anomalías (OOD), Pronóstico hídrico (7 días) y Resultados y evaluación.

---

## 2. Estructura del proyecto

```text
Equipo5-Agricola/
├── backend/
│   ├── models/
│   │   ├── sequence.py          # ModeloET0 (RNN / LSTM / GRU, UD9)
│   │   └── vae.py               # VAEConv y funciones de reconstrucción (UD8)
│   ├── schemas/
│   │   └── responses.py         # Dataclasses de entrada/salida del backend
│   └── services/
│       ├── cnn_service.py       # Adaptador pendiente para CNN propia + Grad-CAM (UD6)
│       ├── ood.py               # DetectorOOD original (UD8)
│       ├── pipeline.py          # Orquestador central RNAPBackendService
│       ├── sequence_service.py  # Carga y pronóstico ET0 a 7 días (UD9)
│       ├── transfer_service.py  # Adaptador pendiente para Transfer Learning / LoRA (UD7)
│       └── vae_service.py       # Envoltorio validado de DetectorOOD (UD8)
├── data/
│   ├── get_data.py              # Descarga y partición reproducible (SEED=42)
│   ├── manifest.csv
│   ├── sequences/               # train.csv, val.csv, test.csv, scaler_train.json
│   └── vision/                  # train/, val/, test/
├── docs/
│   └── Arquitectura_3capas_Equipo5.png
├── experiments/
│   ├── figures/                 # Gráficas generadas por los experimentos
│   ├── ud8_entrenar_vae.py      # Entrenamiento y evaluación UD8
│   ├── ud8_metricas.json
│   ├── ud8_historial.csv
│   ├── ud8_clase_inedita.csv
│   ├── ud9_pronostico_et0.ipynb # Entrenamiento GRU UD9
│   └── ud9_resultados.csv
├── frontend/
│   ├── app.py                   # Punto de entrada Streamlit (AgroVision)
│   ├── components/
│   │   └── ui_helpers.py        # Validación de imágenes, estilos y helpers
│   └── views/
│       ├── anomaly_detection.py # Detección OOD (UD8)
│       ├── evaluation.py        # Resultados experimentales reales
│       ├── home.py              # Dashboard principal
│       ├── leaf_diagnosis.py    # Diagnóstico foliar (UD6 / UD7)
│       └── water_forecast.py    # Pronóstico ET0 a 7 días con Plotly (UD9)
├── models/
│   ├── checkpoints/             # ud8_vae.pt, gru_ud9.pt
│   └── lora_adapters/           # Pendiente (UD7)
├── requirements.txt
└── README.md
```

---

## 3. Estado actual de las funcionalidades

| Módulo                          | Unidad      | Estado        | Detalle                                                                                         |
| :------------------------------ | :---------- | :------------ | :---------------------------------------------------------------------------------------------- |
| Detección de anomalías (OOD)    | UD8         | **Funcional** | `VAEConv` cargado desde `models/checkpoints/ud8_vae.pt` (AUROC test: 0.9626).                   |
| Pronóstico hídrico ET0 (GRU)    | UD9         | **Funcional** | `ModeloET0("gru")` cargado desde `models/checkpoints/gru_ud9.pt` (RMSE test: 0.817 mm/día).     |
| Pronóstico hídrico (RNN / LSTM) | UD9         | **Pendiente** | Arquitectura soportada en `ModeloET0`; faltan checkpoints `rnn_ud9.pt` y `lstm_ud9.pt`.         |
| Clasificación CNN + Grad-CAM    | UD6         | **Pendiente** | Interfaz preparada en `CNNService`; falta arquitectura, checkpoint y Grad-CAM.                  |
| Transfer Learning + LoRA        | UD7         | **Pendiente** | Interfaz preparada en `TransferService`; faltan adaptadores en `models/lora_adapters/`.         |
| Fusión tardía (Visión + Clima)  | Integración | **Pendiente** | Interfaz `RNAPBackendService.fuse_results` lista para conectar criterio agronómico documentado. |

---

## 4. Requisitos e instalación

- Python 3.10 o superior (probado en Python 3.13).
- Instalar dependencias:

```bash
pip install -r requirements.txt
```

---

## 5. Ejecución de la aplicación

Desde la raíz del repositorio (`Equipo5-Agricola`):

```bash
streamlit run frontend/app.py
```

La aplicación iniciará en `http://localhost:8501` incluso si los modelos pendientes (UD6, UD7, RNN/LSTM) aún no están presentes.

---

## 6. Contratos de integración para los integrantes del equipo

Todos los modelos deben conectarse a través de `backend/services/` devolviendo los esquemas definidos en `backend/schemas/responses.py`.

### Integrante UD6 — CNN propia y Grad-CAM (`backend/services/cnn_service.py`)

- **Ubicación del modelo:** `backend/models/cnn.py` y checkpoint en `models/checkpoints/cnn_ud6.pt`.
- **Entrada de `CNNService.predict(image)`:** `PIL.Image.Image` en RGB.
- **Salida esperada (`ClassificationResponse`):**
  - `available=True`, `model_used="CNN Propia (UD6)"`
  - `predicted_class: str` (ej. `"mancha_gris"`, `"roya_comun"`, `"tizon_norteno"`, `"sana"`)
  - `confidence: float` en `[0.0, 1.0]`
  - `probabilities: dict[str, float]` con la probabilidad por clase
  - `gradcam: np.ndarray | None` (imagen RGB `(H, W, 3)` en `[0, 1]` o `uint8`)
- **Métricas:** guardar resultados en `experiments/` (por ejemplo `ablation_summary.csv` o JSON/CSV de Macro-F1).

### Integrante UD7 — Transfer Learning y PEFT/LoRA (`backend/services/transfer_service.py`)

- **Ubicación del modelo:** `backend/models/transfer.py` y adaptadores en `models/lora_adapters/`.
- **Entrada de `TransferService.predict(image)`:** `PIL.Image.Image` en RGB.
- **Salida esperada (`ClassificationResponse`):** mismo contrato que UD6 (`predicted_class`, `confidence`, `probabilities`, `gradcam` opcional).

### Integrante UD8 — Detección de anomalías OOD (Ya integrado)

- `VAEService` envuelve `DetectorOOD` (`backend/services/ood.py`) y devuelve `AnomalyResponse`.

### Integrante UD9 — Series temporales ET0 (GRU integrado; RNN/LSTM opcionales)

- **Ubicación de checkpoints adicionales:** `models/checkpoints/rnn_ud9.pt` y `models/checkpoints/lstm_ud9.pt` usando `ModeloET0` (`backend/models/sequence.py`).
- **Métricas comparativas:** agregar filas de `RNN` y `LSTM` a `experiments/ud9_resultados.csv` con las columnas `modelo,split,RMSE_mm_dia,MAE_mm_dia,parametros,s_por_epoca`.

### Fusión tardía (Visión + Series temporales)

- Implementar `RNAPBackendService.fuse_results(classification, anomaly, forecast)` devolviendo `FusionResponse` una vez documentada la regla o modelo de combinación agronómica.
