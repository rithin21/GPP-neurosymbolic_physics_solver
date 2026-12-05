"""Names of every phase that can appear in ``Solution.phase_trace``.

Listed in the order a solve runs through them, so this file doubles as the
table of contents for the pipeline. The string values are part of the API
(the frontend and tests read them) and must not change.

Happy path:    1 -> 1b -> 3 -> 4a..4d -> 5 -> 6 -> 7 -> 7b -> 8 -> 9
Graph failed:  1 -> 1b -> (3..7 partial) -> 5a -> 2 -> 5b [-> 5c] -> 7b/5d -> 8 -> 9
"""


class Phase:
    # pipeline/stages/extraction_stage.py
    EXTRACTION = "1_extraction"
    SI_NORMALIZATION = "1b_si_input_normalization"

    # reasoning/  (run by pipeline/stages/graph_solving_stage.py)
    DOMAIN_RESOLUTION = "3_domain_resolution"
    TRIGGER_CONSTRAINTS = "4a_trigger_constraints"
    CASE_CONSTRAINTS = "4b_cbr_constraint_suggestion"
    META_RULES = "4c_meta_rule_fallback"
    COMPLETENESS_CHECK = "4d_completeness_check"
    SYMPY_SOLVING = "5_sympy_solving"
    PATH_RECONSTRUCTION = "6_solution_path_reconstruction"
    UNIT_VALIDATION = "7_unit_validation"

    # pipeline/stages/case_fallback_stage.py (only after the graph fails)
    GRAPH_SOLVER_FAILED = "5a_graph_solver_failed"
    RETRIEVAL = "2_hybrid_retrieval"
    CASE_FALLBACK = "5b_case_fallback_solving"
    CASE_FALLBACK_REJECTED = "5c_case_fallback_rejected"

    # pipeline/stages/result_stage.py
    UNRESOLVED = "5d_unresolved"

    # pipeline/stages/output_unit_stage.py
    OUTPUT_UNIT_CONVERSION = "7b_output_unit_conversion"

    # pipeline/stages/narration_stage.py
    NARRATION = "8_narration"

    # pipeline/stages/logging_stage.py
    OUTPUT_AND_LOGGING = "9_output_and_logging"
