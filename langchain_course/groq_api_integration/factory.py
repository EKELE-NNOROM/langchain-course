"""
factory.py

Purpose
-------
Implements the Factory pattern for creating model instances.

Why we need a factory
---------------------
We want ONE place where:
- model keys map to exact Groq model names
- default temperature / retry settings are controlled
- validation happens consistently

This avoids copy/paste duplication of:
    ChatGroq(model=..., temperature=..., max_retries=...)

It also makes future changes easy:
- adding a new model becomes adding a new config entry
"""

import os
from dataclasses import dataclass

from exceptions import MissingAPIKeyError, InvalidModelError
from models import ChatGroq


@dataclass(frozen=True)
class GroqModelConfig:
    """Simple config object for model creation."""
    model: str
    temperature: float = 0.0
    max_retries: int = 2


class GroqModelFactory:
    """
    Factory for creating ChatGroq models.

    Using model keys (like "llama4") lets the rest of your code avoid
    hardcoding full model names everywhere.
    """

    CONFIGS = {
        "llama4": GroqModelConfig(model="llama-4-8b-instant", temperature=0.0),
        "llama33": GroqModelConfig(model="llama-3.3-70b-versatile", temperature=0.3),
    }

    @staticmethod
    def create(model_key: str) -> ChatGroq:
        # Credential check (in real life, required before network calls)
        if "GROQ_API_KEY" not in os.environ:
            raise MissingAPIKeyError("GROQ_API_KEY environment variable is required")
        
        cfg = GroqModelFactory.CONFIGS.get(model_key)
        if not cfg:
            raise InvalidModelError(f"Unknown model key: {model_key}")

        # Convert underlying ValueError into our domain-specific exception
        try:
            return ChatGroq(
                model=cfg.model,
                temperature=cfg.temperature,
                max_retries=cfg.max_retries
            )
        except ValueError as e:
            raise InvalidModelError(str(e)) from e