"""
main.py

Purpose
-------
Entry point that demonstrates how to use the Service + Strategy design.

Key lesson
----------
Because Strategy is injected, you can change prompting behavior without
changing any other code:
    GroqService(strategy=SystemPromptStrategy("..."))

This file should contain almost no logic:
- It should just call into the service layer.
"""

from service import GroqService
from strategies import SystemPromptStrategy


def main():
    svc = GroqService(strategy=SystemPromptStrategy("Answer in one concise sentence."))
    svc.set_api_key("mock_api_key_for_testing")

    prompt = "Explain the concept of machine learning."
    results = svc.compare(prompt)

    for model_key, answer in results.items():
        print(f"{model_key}: {answer}")


if __name__ == "__main__":
    main()