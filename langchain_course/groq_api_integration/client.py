"""
client.py

Purpose
-------
Wraps the model and applies a Strategy to perform a query - Model Execution Layer.

Responsibility
--------------
- It does NOT decide which model to use (Factory does that)
- It does NOT decide how to format messages (Strategy does that)
- It only coordinates:
    prompt -> strategy.build_messages -> model.invoke -> strategy.parse_response

Why this exists
---------------
This isolates the "runtime invocation" logic into one place, so:
- callers don't need to know the details of invoke/messages/response parsing
- errors can be normalized and handled consistently
"""

from exceptions import ModelInvocationError
from strategies import QueryStrategy


class GroqClient:
    def __init__(self, model, strategy: QueryStrategy):
        self.model = model
        self.strategy = strategy

    def query(self, prompt: str) -> str:
        # Build messages in the format expected by the underlying model
        messages = self.strategy.build_messages(prompt)

        # Call the model
        try:
            response = self.model.invoke(messages)
        except Exception as e:
            # Normalize any underlying errors
            raise ModelInvocationError(f"Model invocation failed: {e}") from e

        # Parse response into a final string
        return self.strategy.parse_response(response)