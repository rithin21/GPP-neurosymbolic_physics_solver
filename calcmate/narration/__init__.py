"""Phase 8: explanations for the student (and phase 5d's "why not")."""

from calcmate.narration.llm_narrator import LLMNarration, is_faithful
from calcmate.narration.narrator import NarrationStrategy, Narrator
from calcmate.narration.template_narrator import TemplateNarration
from calcmate.narration.unresolved import explain_unresolved

__all__ = ["LLMNarration", "NarrationStrategy", "Narrator", "TemplateNarration", "explain_unresolved", "is_faithful"]
