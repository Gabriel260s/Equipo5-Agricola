"""Servicio de pronóstico de evapotranspiración (ET0) a 7 días basado en la UD9."""
import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

from backend.models.sequence import ENTRADA, ModeloET0
from backend.schemas.responses import ForecastResponse, ModelStatus

SUPPORTED_SEQUENCE_MODELS = {
    "gru": "gru_ud9.pt",
    "lstm": "lstm_ud9.pt",
    "rnn": "rnn_ud9.pt",
}


class SequenceService:
    """Gestiona la carga de modelos secuenciales (GRU/LSTM/RNN) y el pronóstico de ET0."""

    def __init__(self, checkpoints_dir: Path, scaler_path: Path):
        self.checkpoints_dir = Path(checkpoints_dir)
        self.scaler_path = Path(scaler_path)
        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

        self.scaler: Optional[dict[str, dict[str, float]]] = None
        self.columns: list[str] = []
        self.media: Optional[np.ndarray] = None
        self.desv: Optional[np.ndarray] = None
        self.scaler_error: Optional[str] = None

        self.models: dict[str, ModeloET0] = {}
        self.model_errors: dict[str, str] = {}

        self._load_scaler()
        self._load_models()

    def _load_scaler(self) -> None:
        if not self.scaler_path.exists():
            self.scaler_error = f"Scaler no encontrado en {self.scaler_path}"
            return
        try:
            self.scaler = json.loads(self.scaler_path.read_text(encoding="utf-8"))
            self.columns = list(self.scaler.keys())
            self.media = np.array([self.scaler[c]["media"] for c in self.columns], dtype=np.float32)
            self.desv = np.array([self.scaler[c]["desv"] for c in self.columns], dtype=np.float32)
            self.scaler_error = None
        except Exception as exc:
            self.scaler = None
            self.scaler_error = f"Error al leer scaler_train.json: {exc}"

    def _load_models(self) -> None:
        if self.scaler is None:
            return
        for model_key, filename in SUPPORTED_SEQUENCE_MODELS.items():
            ckpt_path = self.checkpoints_dir / filename
            if not ckpt_path.exists():
                self.model_errors[model_key] = f"Checkpoint pendiente ({filename})"
                continue
            try:
                modelo = ModeloET0(tipo=model_key, variables=len(self.columns), ocultas=64)
                state = torch.load(ckpt_path, map_location=self.dispositivo, weights_only=True)
                if isinstance(state, dict) and "modelo" in state:
                    state = state["modelo"]
                modelo.load_state_dict(state)
                modelo.to(self.dispositivo)
                modelo.eval()
                self.models[model_key] = modelo
            except Exception as exc:
                self.model_errors[model_key] = f"Error al cargar {filename}: {exc}"

    def available_models(self) -> list[str]:
        return list(self.models.keys())

    def get_statuses(self) -> dict[str, ModelStatus]:
        statuses: dict[str, ModelStatus] = {}
        for model_key, filename in SUPPORTED_SEQUENCE_MODELS.items():
            ckpt_path = self.checkpoints_dir / filename
            if model_key in self.models:
                statuses[f"sequence_{model_key}"] = ModelStatus(
                    name=f"Pronóstico ET0 ({model_key.upper()})",
                    unit="UD9",
                    available=True,
                    status="ready",
                    detail=f"Listo. Ventana de entrada: {ENTRADA} días, horizonte: 7 días.",
                    checkpoint_path=str(ckpt_path),
                )
            else:
                statuses[f"sequence_{model_key}"] = ModelStatus(
                    name=f"Pronóstico ET0 ({model_key.upper()})",
                    unit="UD9",
                    available=False,
                    status="error" if ckpt_path.exists() else "pending",
                    detail=self.scaler_error or self.model_errors.get(model_key, "Pendiente."),
                    checkpoint_path=str(ckpt_path),
                )
        return statuses

    def required_columns(self) -> list[str]:
        return list(self.columns)

    def _coerce_dataframe(self, weather_data: Any) -> pd.DataFrame:
        if isinstance(weather_data, pd.DataFrame):
            return weather_data.copy()
        if isinstance(weather_data, (str, Path)):
            return pd.read_csv(weather_data)
        if isinstance(weather_data, list):
            return pd.DataFrame(weather_data)
        raise ValueError("Formato de datos meteorológicos no soportado. Use DataFrame, CSV o lista.")

    def _build_forecast_dates(self, df: pd.DataFrame, horizon: int = 7) -> tuple[list[str], list[str]]:
        if "fecha" in df.columns:
            parsed = pd.to_datetime(df["fecha"], errors="coerce")
            if parsed.notna().all():
                history_dates = [d.strftime("%Y-%m-%d") for d in parsed.iloc[-ENTRADA:]]
                last_date = parsed.iloc[-1]
                forecast_dates = [
                    (last_date + timedelta(days=i)).strftime("%Y-%m-%d")
                    for i in range(1, horizon + 1)
                ]
                return history_dates, forecast_dates

        history_dates = [f"Día -{ENTRADA - i}" for i in range(ENTRADA)]
        forecast_dates = [f"Día +{i}" for i in range(1, horizon + 1)]
        return history_dates, forecast_dates

    def forecast(self, weather_data: Any, model_name: str = "gru") -> ForecastResponse:
        model_key = model_name.lower().strip()
        if self.scaler is None or self.media is None or self.desv is None:
            return ForecastResponse(
                available=False,
                model_used=model_key.upper(),
                message="No se encontró el escalador de entrenamiento (scaler_train.json).",
                error=self.scaler_error,
            )

        if model_key not in self.models:
            return ForecastResponse(
                available=False,
                model_used=model_key.upper(),
                message=f"El modelo secuencial {model_key.upper()} no está disponible.",
                error=self.model_errors.get(model_key, "Checkpoint no encontrado."),
            )

        try:
            df = self._coerce_dataframe(weather_data)
        except Exception as exc:
            return ForecastResponse(
                available=True,
                model_used=model_key.upper(),
                message="No se pudieron leer los datos meteorológicos.",
                error=str(exc),
            )

        missing_cols = [c for c in self.columns if c not in df.columns]
        if missing_cols:
            return ForecastResponse(
                available=True,
                model_used=model_key.upper(),
                message=f"Faltan columnas requeridas: {', '.join(missing_cols)}.",
                error="Esquema de variables meteorológicas incompleto.",
            )

        if len(df) < ENTRADA:
            return ForecastResponse(
                available=True,
                model_used=model_key.upper(),
                message=f"Se requieren al menos {ENTRADA} días consecutivos; se recibieron {len(df)}.",
                error="Ventana temporal insuficiente.",
            )

        window_df = df.iloc[-ENTRADA:].copy()
        numeric_df = window_df[self.columns].apply(pd.to_numeric, errors="coerce")
        if numeric_df.isna().any().any():
            bad_cols = numeric_df.columns[numeric_df.isna().any()].tolist()
            return ForecastResponse(
                available=True,
                model_used=model_key.upper(),
                message=f"Hay valores faltantes o no numéricos en: {', '.join(bad_cols)}.",
                error="Datos meteorológicos inválidos en la ventana de 30 días.",
            )

        try:
            values = numeric_df.to_numpy(dtype=np.float32)
            norm_values = (values - self.media) / self.desv
            x_tensor = torch.tensor(norm_values, dtype=torch.float32).unsqueeze(0).to(self.dispositivo)

            modelo = self.models[model_key]
            with torch.no_grad():
                pred_norm = modelo(x_tensor).squeeze(0).cpu().numpy()

            i_et0 = self.columns.index("et0_fao_evapotranspiration")
            pred_et0 = pred_norm * self.desv[i_et0] + self.media[i_et0]
            pred_et0 = np.clip(pred_et0, 0.0, None)

            history_dates, forecast_dates = self._build_forecast_dates(window_df, horizon=len(pred_et0))
            history_et0 = [round(float(v), 3) for v in values[:, i_et0]]
            predictions = [round(float(v), 3) for v in pred_et0]

            return ForecastResponse(
                available=True,
                model_used=model_key.upper(),
                forecast_dates=forecast_dates,
                predictions=predictions,
                history_dates=history_dates,
                history_et0=history_et0,
                unit="mm/día",
                message=(
                    f"Pronóstico generado con {model_key.upper()} usando los últimos {ENTRADA} días "
                    f"de las 10 variables meteorológicas."
                ),
            )
        except Exception as exc:
            return ForecastResponse(
                available=True,
                model_used=model_key.upper(),
                message="Error durante la inferencia del modelo secuencial.",
                error=str(exc),
            )
