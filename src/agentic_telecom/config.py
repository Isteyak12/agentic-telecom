"""All settings in one place, read from environment variables (or a .env file).

Everything else in the project imports `settings` from here instead of reading
os.environ directly, so there is exactly one place to look when something is misconfigured.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the project folder


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader: KEY=value lines, '#' comments. Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # repr=False: the key never appears when settings are printed (error messages, test failures, logs)
    cohere_api_key: str | None = field(default=os.getenv("COHERE_API_KEY") or None, repr=False)
    # optional: incident memory (memory.py). Without it everything else works the same
    backboard_api_key: str | None = field(default=os.getenv("BACKBOARD_API_KEY") or None, repr=False)
    domain: str = os.getenv("AGENTIC_TELECOM_DOMAIN", "telecom")     # which domain pack to load
    data_dir: Path = Path(os.getenv("AGENTIC_TELECOM_DATA_DIR", ROOT / "data"))

    # Cohere models. Change them in .env, not in code. Chat uses Command A Plus: in the first live
    # runs command-a-03-2025 (v1's model) failed the Quebec case 4 times; Plus solved it and the real
    # Verizon case. The eval step compares both on every scenario.
    chat_model: str = os.getenv("AGENTIC_TELECOM_CHAT_MODEL", "command-a-plus-05-2026")
    embed_model: str = os.getenv("AGENTIC_TELECOM_EMBED_MODEL", "embed-v5.0-fast")
    rerank_model: str = os.getenv("AGENTIC_TELECOM_RERANK_MODEL", "rerank-v5.0-fast")

    @property
    def live(self) -> bool:
        """True when we can call Cohere; otherwise the app falls back to recorded runs."""
        return self.cohere_api_key is not None


settings = Settings()
