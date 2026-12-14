"""Contratos de entrada y salida para la Capa 2 (RNAPBackendService)."""
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class ModelStatus:
    """Estado de disponibilidad de un modelo o módulo del backend."""

    name: str
    unit: str
    available: bool
    status: str  # "ready", "pending", "error"
    detail: str
    checkpoint_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClassificationResponse:
    """Respuesta unificada para diagnóstico foliar (UD6 / UD7)."""

    available: bool
    model_used: str
    predicted_class: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: dict[str, float] = field(default_factory=dict)
    gradcam: Optional[Any] = None  # np.ndarray (H, W, 3) o None
    message: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnomalyResponse:
    """Respuesta unificada para detección de anomalías OOD (UD8)."""

    available: bool
    is_anomaly: Optional[bool] = None
    anomaly_score: Optional[float] = None
    threshold: Optional[float] = None
    known_classes: list[str] = field(default_factory=list)
    reconstruction: Optional[Any] = None  # np.ndarray (H, W, 3) en [0, 1]
    error_map: Optional[Any] = None  # np.ndarray (H, W)
    original_resized: Optional[Any] = None  # np.ndarray (H, W, 3) en [0, 1]
    message: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ForecastResponse:
    """Respuesta unificada para pronóstico de ET0 a 7 días (UD9)."""

    available: bool
    model_used: str
    forecast_dates: list[str] = field(default_factory=list)
    predictions: list[float] = field(default_factory=list)
    history_dates: list[str] = field(default_factory=list)
    history_et0: list[float] = field(default_factory=list)
    unit: str = "mm/día"
    message: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FusionResponse:
    """Respuesta de fusión tardía (rama visual + rama secuencial)."""

    available: bool = False
    status: str = "pending"
    risk_level: Optional[str] = None
    message: str = (
        "Fusión tardía pendiente de implementación: requiere integración de los "
        "clasificadores visuales (UD6/UD7) y una lógica agronómica documentada."
    )
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompleteAnalysisResponse:
    """Respuesta integral que coordina todas las ramas disponibles."""

    classification: Optional[ClassificationResponse] = None
    anomaly: Optional[AnomalyResponse] = None
    forecast: Optional[ForecastResponse] = None
    fusion: Optional[FusionResponse] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "classification": self.classification.to_dict() if self.classification else None,
            "anomaly": self.anomaly.to_dict() if self.anomaly else None,
            "forecast": self.forecast.to_dict() if self.forecast else None,
            "fusion": self.fusion.to_dict() if self.fusion else None,
        }
