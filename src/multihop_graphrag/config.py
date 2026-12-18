import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "multihoprag"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "docs" / "figures"

CORPUS_FILE = DATA_DIR / "corpus.json"
QUERIES_FILE = DATA_DIR / "MultiHopRAG.json"

DATASET_URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main"

SPLIT_SEED = 13
DEV_FRACTION = 0.3

TOKENIZER = "cl100k_base"
SPACY_MODEL = "en_core_web_sm"
DENSE_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
DEFAULT_LLM_MODEL = "bonsai2-27b"


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str
    model: str
    timeout: float = 120.0
    workers: int = 4

    @classmethod
    def from_env(cls) -> "LLMSettings":
        load_dotenv(ROOT_DIR / ".env")

        return cls(
            base_url=os.environ.get("LLM_BASE_URL", ""),
            api_key=os.environ.get("LLM_API_KEY", "not-set"),
            model=os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL),
            timeout=float(os.environ.get("LLM_TIMEOUT", 120)),
            workers=int(os.environ.get("LLM_WORKERS", 4)),
        )


def ensure_dirs() -> None:
    for path in (ARTIFACTS_DIR, RESULTS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
