"""Phase 1: problem text -> ExtractedProblem.

Entry points:
  Extractor              - the interface the pipeline depends on
  DSPyPhysicsExtractor   - the real implementation (LLM call)
  ExtractionNormalizer   - the deterministic JSON -> ExtractedProblem step
"""

from typing import Protocol

from calcmate.errors import ExtractionError
from calcmate.extraction.llm_extractor import DSPyPhysicsExtractor
from calcmate.extraction.normalizer import ExtractionNormalizer
from calcmate.models import ExtractedProblem


class Extractor(Protocol):
    """Anything that turns problem text into an ExtractedProblem.

    Tests pass a fixture object with this one method instead of the LLM.
    """

    def extract(self, text: str) -> ExtractedProblem:
        ...


__all__ = ["DSPyPhysicsExtractor", "ExtractionError", "ExtractionNormalizer", "Extractor"]
