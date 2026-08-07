from .rcd import RCD
from .registry import get_distiller, _distiller_dict

__all__ = ["RCD", "get_distiller"]

assert "rcd" in _distiller_dict, "RCD was not registered"
