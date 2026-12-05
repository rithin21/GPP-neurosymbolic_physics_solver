"""Layer 2: deterministic reasoning over the knowledge graph (phases 3-7).

Start reading at reasoning/reasoner.py - PhysicsReasoner.solve lists every
phase and which module handles it.
"""

from calcmate.errors import ContradictionError, ReasoningError, UnderConstrainedError
from calcmate.models import ReasoningResult
from calcmate.reasoning.equation_rules import EquationGate, RequiresConstraintRule
from calcmate.reasoning.equation_solver import SympyEquationSolver, choose_physical_root
from calcmate.reasoning.reasoner import PhysicsReasoner

__all__ = [
    "ContradictionError",
    "EquationGate",
    "PhysicsReasoner",
    "ReasoningError",
    "ReasoningResult",
    "RequiresConstraintRule",
    "SympyEquationSolver",
    "UnderConstrainedError",
    "choose_physical_root",
]
