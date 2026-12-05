"""One class per pipeline stage. Each exposes ``run(ctx)``."""

from calcmate.pipeline.stages.case_fallback_stage import CaseFallbackStage
from calcmate.pipeline.stages.extraction_stage import ExtractionStage
from calcmate.pipeline.stages.graph_solving_stage import GraphSolvingStage
from calcmate.pipeline.stages.logging_stage import LoggingStage
from calcmate.pipeline.stages.narration_stage import NarrationStage
from calcmate.pipeline.stages.output_unit_stage import OutputUnitStage
from calcmate.pipeline.stages.result_stage import ResultStage

__all__ = [
    "CaseFallbackStage",
    "ExtractionStage",
    "GraphSolvingStage",
    "LoggingStage",
    "NarrationStage",
    "OutputUnitStage",
    "ResultStage",
]
