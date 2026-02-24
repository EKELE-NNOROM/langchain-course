"""
strategies.py

Purpose
-------
Implements the Strategy pattern for "how we query the model" - Prompt Behavior Layer.

Why Strategy matters here
-------------------------
We want to separate:
1) Model selection / instantiation (Factory responsibility)
from
2) How we format input and parse output (Strategy responsibility)

This is valuable because:
- Different prompt styles might be needed (system prompt injection, JSON output, etc.)
- Different models might prefer different formats
- You can A/B test prompting behavior without changing your client logic

What a Strategy controls
------------------------
- build_messages(prompt): converts a user prompt into the list passed to model.invoke()
- parse_response(response): converts the model output object into a final string
"""

from abc import ABC, abstractmethod
from typing import Any, List
from exceptions import InvalidPromptError


class QueryStrategy(ABC):
    """Interface / contract for all strategies."""
    
    @abstractmethod
    def build_messages(self, prompt: str) -> List[Any]:
        """Convert prompt into messages expected by model.invoke()."""
        raise NotImplementedError
    
    @abstractmethod
    def parse_response(self, response: Any) -> str:
        """Extract final text from model output."""
        raise NotImplementedError


class SimplePromptStrategy(QueryStrategy):
    """
    The simplest possible Strategy.

    - build_messages returns [prompt]
    - parse_response reads response.content
    """
    
    def build_messages(self, prompt: str) -> List[Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise InvalidPromptError("Prompt must be a non-empty string")
        return [prompt.strip()]
    
    def parse_response(self, response: Any) -> str:
        return getattr(response, "content", str(response))


class SystemPromptStrategy(QueryStrategy):
    """
    Strategy that injects a system instruction.

    In real LangChain you'd use SystemMessage + HumanMessage objects.
    Here we keep it string-based so it remains compatible with the mock.
    """
    
    def __init__(self, system_instruction: str):
        self.system_instruction = (system_instruction or "").strip()

    def build_messages(self, prompt: str) -> List[Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise InvalidPromptError("Prompt must be a non-empty string")
        if not self.system_instruction:
            raise InvalidPromptError("system_instruction must be non-empty")
        
        return [
            f"[SYSTEM] {self.system_instruction}",
            f"[USER] {prompt.strip()}",
        ]
    
    def parse_response(self, response: Any) -> str:
        return getattr(response, "content", str(response))