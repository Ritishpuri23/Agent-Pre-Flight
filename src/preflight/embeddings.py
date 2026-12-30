"""Local embeddings via fastembed (Appendix A3)."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings


class FastEmbedEmbeddings(Embeddings):
    """Local, free embeddings (downloads a ~70 MB model once)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        """Load the fastembed model from the local cache; download only on first use."""
        from fastembed import TextEmbedding

        self.model_name = model_name
        try:
            # Skips the Hugging Face round-trip (~15 s) once the model is cached.
            self._model = TextEmbedding(model_name, local_files_only=True)
        except Exception:
            self._model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents with the passage prefix."""
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query with the query prefix."""
        return next(iter(self._model.query_embed(text))).tolist()
