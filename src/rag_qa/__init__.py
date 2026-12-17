"""RAG question answering over school study materials (NCERT Class 8 and 11)."""
from rag_qa.config import DATASET, Config, DocMeta, config_from_env
from rag_qa.pipeline import OUT_OF_SCOPE_MESSAGE, OutOfScopeError, RAGPipeline

__all__ = ["DATASET", "Config", "DocMeta", "OUT_OF_SCOPE_MESSAGE", "OutOfScopeError",
           "RAGPipeline", "config_from_env"]
__version__ = "1.2.1"
