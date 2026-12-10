"""Find and load a domain pack by name, e.g. load("telecom")."""
import importlib
import pkgutil

from ..config import settings
from .base import DomainPack


def available() -> list[str]:
    """Every sub-folder of domains/ is a pack."""
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if m.ispkg)


def load(name: str | None = None) -> DomainPack:
    name = name or settings.domain
    if name not in available():
        raise ValueError(f"Unknown domain {name!r}. Available: {', '.join(available())}")
    return importlib.import_module(f"{__name__}.{name}").PACK
