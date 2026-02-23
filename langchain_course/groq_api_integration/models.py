"""
models.py

Purpose
-------
Holds the "lowest-level" model objects.

In real life
------------
This is where you'd import the real Groq / LangChain client:
    from langchain_groq import ChatGroq

In this exercise
----------------
We keep a Mock ChatGroq class to simulate behavior without external dependencies.
This lets you practice architecture patterns (Factory, Strategy, etc.)
without needing a working API integration.

Key concept
-----------
Everything else in the codebase should treat this as "infrastructure":
- It is a dependency we wrap.
- We avoid spreading ChatGroq usage directly across many files.
"""

import os

class ChatGroq:
    """Mock ChatGroq class for educational purposes."""
    
    def __init__(self, model, temperature=0, max_retries=2):
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.valid_models = [
            "llama-4-8b-instant", 
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant"
        ]
        
        # Model name validation simulates "model not supported" errors.
        if model not in self.valid_models:
            raise ValueError(f"Invalid model: {model}")
    
    def invoke(self, messages):
        """
        Simulated invoke method.

        In real LangChain:
        - messages would be a list of HumanMessage/SystemMessage objects
        - invoke would call a remote API and return an AIMessage
        """
        if not isinstance(messages, list) or len(messages) == 0:
            raise ValueError("Messages must be a non-empty list")
        
        # Simulate responses depending on model and temperature
        if self.model == "llama-4-8b-instant":
            content = (
                "[Llama 4 Response] Machine learning is a subset of AI that enables "
                "computers to learn patterns from data without explicit programming."
            )
        elif self.model == "llama-3.3-70b-versatile":
            if self.temperature > 0.2:
                content = (
                    "[Llama 3.3 Creative Response] Machine learning is like teaching a computer "
                    "to recognize patterns in data, much like how humans learn from experience!"
                )
            else:
                content = (
                    "[Llama 3.3 Response] Machine learning allows computers to learn and improve "
                    "from data without being explicitly programmed."
                )
        else:
            content = f"[Mock Response] This is a simulated response from {self.model}"
        
        return MockAIMessage(content)


class MockAIMessage:
    """Mock AI message response (mimics LangChain AIMessage.content)."""
    def __init__(self, content):
        self.content = content


def check_api_key():
    """
    Minimal API key check.

    In a real integration:
    - this ensures credentials exist before making network calls.
    - the SDK might also validate the key by performing a test request.
    """
    if "GROQ_API_KEY" not in os.environ:
        raise Exception("GROQ_API_KEY environment variable is required")