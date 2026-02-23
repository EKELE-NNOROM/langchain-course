"""
exceptions.py

Purpose
-------
Defines a small hierarchy of custom exceptions for this codebase.

Why this file exists
--------------------
- It prevents us from throwing generic Exception/ValueError everywhere.
- It makes error handling "typed" (callers can catch specific issues).
- It creates a stable "contract" for what can go wrong in this integration.

How it is used
--------------
- factory.py raises MissingAPIKeyError / InvalidModelError for creation/config errors
- strategies.py raises InvalidPromptError for bad prompts
- client.py raises ModelInvocationError for runtime invocation issues
- service.py can catch and re-raise or just let these errors bubble up
"""

class GroqIntegrationError(Exception):
    """Base exception for all Groq integration related problems."""
    pass


class MissingAPIKeyError(GroqIntegrationError):
    """Raised when GROQ_API_KEY isn't set in the environment."""
    pass


class InvalidModelError(GroqIntegrationError):
    """Raised when a model key or model name is invalid/unrecognized."""
    pass


class InvalidPromptError(GroqIntegrationError):
    """Raised when prompt input is empty or malformed."""
    pass


class ModelInvocationError(GroqIntegrationError):
    """
    Raised when the model.invoke(...) call fails.
    In a real system this might include timeouts, rate limits, etc.
    """
    pass