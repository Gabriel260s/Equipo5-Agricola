"""Orquestador central del backend (Capa 2): RNAPBackendService."""
import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from PIL import Image

from backend.schemas.responses import (
    AnomalyResponse,
    ClassificationResponse,
    CompleteAnalysisResponse,
    ForecastResponse,
    FusionResponse,
    ModelStatus,
)
from backend.services.cnn_service import CNNService
from backend.services.sequence_service import SequenceService
from backend.services.transfer_service import TransferService
from backend.services.vae_service import VAEService

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
ET0_ALTA = 5.1  # percentil 75 de la ET0 diaria en train, en mm/día


class RNAPBackendService:
    """Coordina los servicios de visión, anomalías OOD y series temporales."""

    def __init__(self, root_dir: Optional[Path] = None):
        self.root_dir = Path(root_dir) if root_dir else DEFAULT_ROOT
        self.checkpoints_dir = self.root_dir / "models" / "checkpoints"
        self.lora_dir = self.root_dir / "models" / "lora_adapters"
        self.sequences_dir = self.root_dir / "data" / "sequences"
        self.experiments_dir = self.root_dir / "experiments"

        self.cnn_service = CNNService(self.checkpoints_dir / "ud6_cnn.pt")
        self.transfer_service = TransferService(
            adapters_dir=self.lora_dir,
            checkpoints_dir=self.checkpoints_dir,
        )
        self.vae_service = VAEService(self.checkpoints_dir / "ud8_vae.pt", self.checkpoints_dir / "ud8_vae_cnn.pt")
        self.sequence_service = SequenceService(
            checkpoints_dir=self.checkpoints_dir,
            scaler_path=self.sequences_dir / "scaler_train.json",
        )

    def get_system_status(self) -> dict[str, ModelStatus]:
        """Devuelve el estado actual de todos los modelos del proyecto."""
        statuses: dict[str, ModelStatus] = {
            "cnn_ud6": self.cnn_service.get_status(),
            "transfer_ud7": self.transfer_service.get_status(),
            "vae_ud8": self.vae_service.get_status(),
        }
        statuses.update(self.sequence_service.get_statuses())
        statuses["fusion"] = ModelStatus(
            name="Fusión Tardía (Visión + Clima)",
            unit="Integración",
            available=True,
            status="ready",
            detail=f"Regla: hoja enferma y ET0 promedio mayor que {ET0_ALTA} mm/día.",
        )
        return statuses

    def analyze_leaf(self, image: Image.Image, model_name: str = "auto") -> ClassificationResponse:
        """Clasifica una hoja de cultivo usando UD6 (CNN) o UD7 (Transfer/LoRA)."""
        choice = model_name.lower().strip()
        if choice in ("cnn", "ud6", "cnn_ud6"):
            return self.cnn_service.predict(image)
        if choice in ("transfer", "lora", "ud7", "transfer_ud7"):
            return self.transfer_service.predict(image)

        # Modo automático: prioriza el primer clasificador disponible
        if self.transfer_service.is_available():
            return self.transfer_service.predict(image)
        if self.cnn_service.is_available():
            return self.cnn_service.predict(image)

        return ClassificationResponse(
            available=False,
            model_used="Ninguno disponible (UD6 / UD7 pendientes)",
            message=(
                "Los modelos de clasificación foliar (UD6 CNN propia y UD7 Transfer Learning/LoRA) "
                "aún no están integrados en el repositorio."
            ),
            error="No hay clasificadores visuales cargados.",
        )

    def compare_classifiers(self, image: Image.Image) -> dict[str, ClassificationResponse]:
        """Ejecuta ambos clasificadores (UD6 y UD7) para comparar resultados."""
        return {
            "cnn_ud6": self.cnn_service.predict(image),
            "transfer_ud7": self.transfer_service.predict(image),
        }

    def detect_anomaly(self, image: Image.Image) -> AnomalyResponse:
        """Evalúa si la imagen es anómala o fuera de distribución (UD8)."""
        return self.vae_service.detect(image)

    def forecast_water_stress(
        self, weather_data: Any, model_name: str = "gru"
    ) -> ForecastResponse:
        """Genera el pronóstico de ET0 a 7 días usando el modelo secuencial indicado (UD9)."""
        return self.sequence_service.forecast(weather_data, model_name=model_name)

    def fuse_results(
        self,
        classification: Optional[ClassificationResponse],
        anomaly: Optional[AnomalyResponse],
        forecast: Optional[ForecastResponse],
    ) -> FusionResponse:
        """Fusión tardía: combina el diagnóstico de la hoja con el pronóstico de ET0."""
        rara = bool(anomaly and anomaly.available and anomaly.is_anomaly)  # el VAE no la reconoce
        hay_hoja = bool(classification and classification.available)
        hay_clima = bool(forecast and forecast.available and forecast.predictions)
        if not (rara or hay_hoja or hay_clima):
            return FusionResponse(message="Faltan el diagnóstico de la hoja y el pronóstico del clima.")
        enferma = rara or (hay_hoja and classification.predicted_class != "sana")
        et0 = sum(forecast.predictions) / len(forecast.predictions) if hay_clima else None
        seca = et0 is not None and et0 > ET0_ALTA
        nivel = "alto" if enferma and seca else "medio" if enferma or seca else "bajo"
        acciones = []
        if rara:
            acciones.append("revisar la hoja con un agrónomo porque no se parece a las conocidas")
        elif enferma:
            acciones.append("tratar la " + classification.predicted_class.replace("_", " "))
        if seca:
            acciones.append("reforzar el riego")
        texto = " y ".join(acciones) if acciones else "seguir vigilando el cultivo"
        if hay_clima:  # 1 mm de ET0 son 1 litro de agua por metro cuadrado
            agua = (f" Agua: la ET0 promedio de la semana es {et0:.1f} mm/día, unos {sum(forecast.predictions):.0f} litros "
                    f"por metro cuadrado en total, " + ("semana seca." if seca else "semana normal, se mantiene el riego habitual."))
        else:
            agua = " Agua: genera el pronóstico para ver cuánta agua necesitará el cultivo."
        return FusionResponse(available=True, status="ready", risk_level=nivel, message=f"Riesgo {nivel}: {texto}.{agua}",
                              details={"enferma": enferma, "et0_promedio": et0, "umbral_et0": ET0_ALTA})

    def analyze_complete(
        self,
        image: Optional[Image.Image] = None,
        weather_data: Optional[Any] = None,
        classifier_model: str = "auto",
        sequence_model: str = "gru",
    ) -> CompleteAnalysisResponse:
        """Orquesta el análisis completo (OOD, clasificación, pronóstico y fusión tardía)."""
        anomaly_res = self.detect_anomaly(image) if image is not None else None
        classification_res = (
            self.analyze_leaf(image, model_name=classifier_model) if image is not None else None
        )
        forecast_res = (
            self.forecast_water_stress(weather_data, model_name=sequence_model)
            if weather_data is not None
            else None
        )
        fusion_res = self.fuse_results(classification_res, anomaly_res, forecast_res)

        return CompleteAnalysisResponse(
            classification=classification_res,
            anomaly=anomaly_res,
            forecast=forecast_res,
            fusion=fusion_res,
        )

    def get_available_sequence_models(self) -> list[str]:
        return self.sequence_service.available_models()

    def get_weather_columns(self) -> list[str]:
        return self.sequence_service.required_columns()

    def get_weather_dataset(self, split: str = "test") -> pd.DataFrame:
        """Carga uno de los splits reales de series meteorológicas (train, val, test)."""
        allowed = {"train", "val", "test", "clima_2026"}
        if split not in allowed:
            raise ValueError(f"Split inválido '{split}'. Use uno de: {sorted(allowed)}")
        csv_path = self.sequences_dir / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"No se encontró el archivo {csv_path}")
        return pd.read_csv(csv_path)

    def get_experimental_results(self) -> dict[str, Any]:
        """Lee los archivos reales de resultados y figuras en `experiments/`."""
        results: dict[str, Any] = {
            "ud6_metrics": None,
            "ud6_history": None,
            "ud7_metrics": None,
            "ud7_results": None,
            "ud7_history": None,
            "ud8_metrics": None,
            "ud8_history": None,
            "ud8_unseen_classes": None,
            "ud9_results": None,
            "ablation_summary": None,
            "figures": {},
        }

        ud6_json = self.experiments_dir / "outputs_ud6" / "metrics_ud6.json"
        if ud6_json.exists():
            results["ud6_metrics"] = json.loads(ud6_json.read_text(encoding="utf-8"))

        ud6_hist = self.experiments_dir / "outputs_ud6" / "history_ud6.csv"
        if ud6_hist.exists():
            results["ud6_history"] = pd.read_csv(ud6_hist)

        ud7_json = self.experiments_dir / "ud7_metricas.json"
        if ud7_json.exists():
            results["ud7_metrics"] = json.loads(ud7_json.read_text(encoding="utf-8"))

        ud7_csv = self.experiments_dir / "ud7_resultados.csv"
        if ud7_csv.exists():
            results["ud7_results"] = pd.read_csv(ud7_csv)

        ud7_hist = self.experiments_dir / "ud7_historial.csv"
        if ud7_hist.exists():
            results["ud7_history"] = pd.read_csv(ud7_hist)

        ud8_json = self.experiments_dir / "ud8_metricas.json"
        if ud8_json.exists():
            results["ud8_metrics"] = json.loads(ud8_json.read_text(encoding="utf-8"))

        ud8_hist = self.experiments_dir / "ud8_historial.csv"
        if ud8_hist.exists():
            results["ud8_history"] = pd.read_csv(ud8_hist)

        ud8_unseen = self.experiments_dir / "ud8_clase_inedita.csv"
        if ud8_unseen.exists():
            results["ud8_unseen_classes"] = pd.read_csv(ud8_unseen)

        ud9_csv = self.experiments_dir / "ud9_resultados.csv"
        if ud9_csv.exists():
            results["ud9_results"] = pd.read_csv(ud9_csv)

        ablation_csv = self.experiments_dir / "ablation_summary.csv"
        if ablation_csv.exists():
            results["ablation_summary"] = pd.read_csv(ablation_csv)

        for fig_dir in (self.experiments_dir / "figures", self.experiments_dir / "outputs_ud6"):
            if fig_dir.exists():
                for fig_path in sorted(fig_dir.glob("*.png")):
                    results["figures"][fig_path.stem] = fig_path

        return results
