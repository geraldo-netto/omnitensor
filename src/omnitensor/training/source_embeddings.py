"""Source and exported ONNX adapters for the bundled sentence encoders."""

from pathlib import Path

from ..document_model_runners import BgeTokenizer
from ..document_model_types import QUERY_PREFIX
from .document_model_cpu_reference import PortableBgeRunner
from .embedding_production import (
    EmbeddingHoldout,
    pool_sentence_embedding,
    produce_sentence_embedding,
)


def _tokenizer(source):
    entry = next(item for item in source.recipe.sources if item.role == "tokenizer")
    return BgeTokenizer(source.root / entry.filename)


class SourceSentenceRunner(PortableBgeRunner):
    """Apply the recipe's independent reference pooling to original hidden states."""

    def __init__(self, source):
        super().__init__(source.root / source.recipe.model_source.filename, _tokenizer(source))
        self._pooling = source.recipe.producer["postprocessing"]

    def embed(self, text: str):
        tokens = self._tokenizer.encode(text)
        hidden = self._infer(tokens)
        return pool_sentence_embedding(hidden[0], tokens.attention_mask, self._pooling)


def _portable_runner(path, source):
    return PortableBgeRunner(path, _tokenizer(source))


def produce_embeddings(recipe: Path, source_root: Path, output: Path, request):
    data = request.document["holdout"]
    prefix = QUERY_PREFIX if request.document["recipeId"] == "bge-small-en-v1-5" else ""
    holdout = EmbeddingHoldout(
        tuple(prefix + text for text in data["queries"]),
        tuple(data["documents"]),
        request.document["licenseId"],
        request.sha256,
    )
    return produce_sentence_embedding(
        recipe, source_root, output, holdout, SourceSentenceRunner, _portable_runner
    )
