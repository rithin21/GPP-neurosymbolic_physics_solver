"""NOT wired into the live pipeline. Kept for the planned LLM-reasoning work.

  planning.py       - LLM planner that reorders graph equations (advisory only)
  llm_fallback.py   - LLM proposes which graph constraints apply when stuck
  graph_context.py  - projects the graph into prompt text for those two
  rag.py            - formats retrieved cases as few-shot examples

Nothing under calcmate/ outside this folder imports these modules. To wire
one in, add a stage in calcmate/pipeline/stages/ and build it in
calcmate/pipeline/factory.py.
"""
