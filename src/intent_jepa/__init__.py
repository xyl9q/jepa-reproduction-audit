"""Independent intent-conditioned JEPA research implementation."""

from .losses import DemandSupplyLoss, sigreg_proxy
from .model import IntentJEPA, ModelConfig

__all__ = ["DemandSupplyLoss", "IntentJEPA", "ModelConfig", "sigreg_proxy"]
