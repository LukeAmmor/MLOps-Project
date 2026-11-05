"""Agents: the Ollama client (llm.py); the step agents of the pipeline (recommend.py: one
recommender with step-specific prompt files in prompts/, recommend only, validated, with a
fail-safe), and the number check on their text (numbers.py). The LangGraph tool loop with its
fail-closed guards (loop.py) is kept but unused by the step agents (one call each). The Phase 4
agents (v1) are kept at tag agents-frozen-v1."""
