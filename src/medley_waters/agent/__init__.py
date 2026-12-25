"""An agent for tables (SPEC AG): a language model proposes, plain code decides.

    from medley_waters import agent

    report = agent.run(df, "defaulted", goal="decide on the day they apply",
                       llm="ollama:qwen3.5:4b")        # or "anthropic", "openai:MODEL", "hf:MODEL", "none"
    report["verdict"]                                  # did the ideas beat plain mw train?

    study = agent.Study(df, agent.StudySettings(target="defaulted"), "my-study")   # bring your own ideas
    study.try_batch([{"do": "add_column", "name": "burden", "formula": "loan / income"}])
    study.finish()
"""
from __future__ import annotations

from .ideas import run
from .models import choose_llm, is_online
from .study import OpenQuestions, Study, StudyError, StudySettings
from .talk import Conversation

__all__ = ["Conversation", "OpenQuestions", "Study", "StudyError", "StudySettings", "choose_llm", "is_online", "run"]
