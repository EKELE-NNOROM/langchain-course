"""
STATEFUL TOOL-CONTROLLED AGENT (Scalable Guarded ReAct Loop)

Overview
--------
This module implements a controlled, state-aware LangChain agent that
uses tool calling in an iterative ReAct-style loop. The agent answers
shopping-related questions by calling structured tools such as:

    - get_product_price
    - apply_discount

The design enforces strict sequencing rules and prevents degenerate
tool loops (e.g., repeatedly calling the same tool without progress).

Why This Exists
---------------
Naive tool-calling agents often suffer from:

1. Repeated tool execution (e.g., calling get_product_price multiple times)
2. Invalid tool ordering (e.g., applying discount before fetching price)
3. Hallucinated intermediate values
4. Infinite or non-progressing reasoning loops
5. Poor scalability when more tools are added

This implementation solves those issues by introducing:

    1) Explicit Agent State
    2) A Finite State Machine (FSM) for valid tool transitions
    3) Deterministic validation of tool arguments
    4) Loop detection using state-action fingerprints
    5) One-tool-per-iteration execution for clean reasoning steps

Architecture
------------
The agent loop follows a structured pattern:

    Iteration:
        LLM → Select tool
        Validate tool against state machine
        Execute tool
        Update state
        Detect loop conditions
        Repeat

Key Design Decisions
--------------------

1. One Tool Per Iteration
   Even if the LLM proposes multiple tool calls, only the first is executed.
   This enforces atomic reasoning steps and prevents the model from
   hallucinating intermediate results before observing real tool outputs.

2. Explicit AgentState
   The AgentState object tracks:
       - Current product
       - Retrieved price
       - Discount tier
       - Final price
       - Previously seen state-action fingerprints

   This makes reasoning deterministic and debuggable.

3. State Machine Enforcement
   Valid tool transitions are defined in STATE_TRANSITIONS.
   For example:
       NEED_PRICE → get_product_price
       HAVE_PRICE → apply_discount
       DONE → no tools allowed

   This prevents invalid sequences like applying a discount before a price exists.

4. Loop Detection
   A fingerprint composed of:
       (current_state, selected_tool, tool_args)
   is tracked across iterations. If the same fingerprint appears more than once,
   the agent is considered stuck and execution is stopped safely.

Why This Scales
---------------
When adding new tools (e.g., tax calculation, shipping, coupons, inventory),
you only need to:

    - Extend AgentState
    - Add new state classifications
    - Define allowed transitions
    - Add validation logic per tool

You do NOT need to add ad-hoc "if tool_name == X" guards scattered
throughout the loop.

This makes the system:

    ✔ Deterministic
    ✔ Safer
    ✔ Easier to debug
    ✔ Production-friendly
    ✔ Extensible

This pattern resembles a controlled planner-executor architecture
and is significantly more robust than naive tool-calling loops.
"""


from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


# --- Tools ---


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0.0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# --- Scalable agent state + transition rules ---


@dataclass
class AgentState:
    """Minimal state needed to enforce valid tool sequencing and detect no-progress loops."""
    # For this toy domain, we assume one "active" product at a time.
    product: Optional[str] = None
    price: Optional[float] = None
    discount_tier: Optional[str] = None
    final_price: Optional[float] = None

    # Loop detection
    seen_fingerprints: Dict[Tuple[Any, ...], int] = field(default_factory=dict)

    def fingerprint(self, next_tool_name: str, next_tool_args: Dict[str, Any]) -> Tuple[Any, ...]:
        """A compact 'situation signature' to detect repeating cycles."""
        return (
            # state
            self.product,
            self.price,
            self.discount_tier,
            self.final_price,
            # action
            next_tool_name,
            tuple(sorted(next_tool_args.items())),
        )


# Define valid tool order as a state machine.
# You can scale this by adding more tools/states without adding ad-hoc if-statements everywhere.
STATE_TRANSITIONS = {
    # If we don't have a price yet, only price lookup is allowed.
    "NEED_PRICE": {"get_product_price"},
    # Once we have a price, discount can be applied (or you can add more tools here).
    "HAVE_PRICE": {"apply_discount"},
    # Once we have a final price, no more tools are needed.
    "DONE": set(),
}


def classify_state(s: AgentState) -> str:
    if s.final_price is not None:
        return "DONE"
    if s.price is None:
        return "NEED_PRICE"
    return "HAVE_PRICE"


def validate_tool_call(s: AgentState, tool_name: str, tool_args: Dict[str, Any]) -> None:
    state_name = classify_state(s)
    allowed = STATE_TRANSITIONS[state_name]

    if tool_name not in allowed:
        raise RuntimeError(
            f"Invalid tool call '{tool_name}' in state '{state_name}'. "
            f"Allowed: {sorted(allowed)}. State={s}"
        )

    # Domain-specific invariants (these scale as “validators” per tool)
    if tool_name == "get_product_price":
        product = tool_args.get("product")
        if not product or not isinstance(product, str):
            raise RuntimeError("get_product_price requires a non-empty 'product' string.")
        # Optional: block re-fetching same product once price is known
        if s.price is not None and s.product == product:
            raise RuntimeError(f"Price for '{product}' already known; refusing redundant lookup.")

    if tool_name == "apply_discount":
        if s.price is None:
            raise RuntimeError("apply_discount called before price is known.")
        tier = tool_args.get("discount_tier")
        if not tier or not isinstance(tier, str):
            raise RuntimeError("apply_discount requires 'discount_tier' string.")
        # Enforce “exact price” (no hallucinated price value)
        if tool_args.get("price") != s.price:
            raise RuntimeError(
                f"apply_discount must use the exact price from get_product_price. "
                f"Expected price={s.price}, got price={tool_args.get('price')}"
            )
        # Optional: prevent applying discount twice
        if s.final_price is not None:
            raise RuntimeError("Discount already applied; refusing repeat apply_discount.")


def apply_state_update(s: AgentState, tool_name: str, tool_args: Dict[str, Any], observation: Any) -> None:
    """Update state from tool outputs."""
    if tool_name == "get_product_price":
        s.product = tool_args["product"]
        s.price = float(observation)
        # discount tier stays whatever user asked for (if any)
    elif tool_name == "apply_discount":
        s.discount_tier = tool_args["discount_tier"]
        s.final_price = float(observation)


# --- Agent Loop ---


@traceable(name="LangChain Agent Loop (Scalable State Machine Guard)")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant.\n"
                "STRICT RULES:\n"
                "1) MUST call get_product_price before apply_discount.\n"
                "2) MUST pass the exact returned price into apply_discount.\n"
                "3) If discount tier is missing, ask for it.\n"
                "Return a final natural language answer when done."
            )
        ),
        HumanMessage(content=question),
    ]

    state = AgentState()

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # If no tool calls, this is the final answer
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        # One tool per iteration (keeps reasoning/acting clean)
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {}) or {}
        tool_call_id = tool_call.get("id")

        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")

        # Tool existence
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        # Validate against state machine + invariants
        validate_tool_call(state, tool_name, tool_args)

        # Loop detection based on (state, action)
        fp = state.fingerprint(tool_name, tool_args)
        state.seen_fingerprints[fp] = state.seen_fingerprints.get(fp, 0) + 1
        if state.seen_fingerprints[fp] > 1:
            raise RuntimeError(
                "Agent appears stuck repeating the same state/action.\n"
                f"Fingerprint: {fp}\n"
                f"State: {state}"
            )

        # Execute tool
        observation = tool_to_use.invoke(tool_args)
        print(f"  [Tool Result] {observation}")

        # Update state from observation (progress)
        apply_state_update(state, tool_name, tool_args, observation)

        # Append messages so the model can continue
        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

        # If state is DONE, we can optionally force the model to answer next turn.
        if classify_state(state) == "DONE":
            messages.append(
                SystemMessage(
                    content="You have all needed information. Respond with the final answer now; do not call tools."
                )
            )

    raise RuntimeError("Max iterations reached without a final answer")


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools) with scalable state machine guard!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")
    print("\nReturned:", result)