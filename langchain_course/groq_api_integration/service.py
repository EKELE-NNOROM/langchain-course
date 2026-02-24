"""
service.py

Purpose
-------
Provides a higher-level API for the application to use.

Why this is called a "convenience layer" or "orchestration layer"
----------------------------------------
It reduces repetitive wiring/configuration in your app code.

Instead of doing this everywhere:
    set API key
    create model via factory
    create client with strategy
    query/compare

You call the service methods:
    svc.set_api_key(...)
    svc.client("llama4").query(...)
    svc.compare(prompt)

What it contains
----------------
- env setup (set_api_key)
- creation helpers (client)
- orchestration methods (compare)
"""

import os
from exceptions import GroqIntegrationError
from factory import GroqModelFactory
from client import GroqClient
from strategies import QueryStrategy, SimplePromptStrategy


class GroqService:
    def __init__(self, strategy: QueryStrategy | None = None):
        # Strategy is injected once and reused for all queries
        self.strategy = strategy or SimplePromptStrategy()

    def set_api_key(self, api_key: str) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise GroqIntegrationError("API key must be a non-empty string")
        os.environ["GROQ_API_KEY"] = api_key

    def client(self, model_key: str) -> GroqClient:
        model = GroqModelFactory.create(model_key)
        return GroqClient(model=model, strategy=self.strategy)

    def compare(self, prompt: str) -> dict:
        # Orchestration: query two models in one call
        llama4 = self.client("llama4").query(prompt)
        llama33 = self.client("llama33").query(prompt)
        return {"llama4": llama4, "llama33": llama33}