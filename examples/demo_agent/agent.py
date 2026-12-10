"""Customer support demo agent instrumented with AgentProbe SDK."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import agentprobe as ap
import httpx


def simulate_deterministic_latency(seed_key: str, min_ms: int = 20, max_ms: int = 80) -> float:
    """Sleep for a seeded, deterministic simulated latency (20-80ms) for realistic trace timing."""
    hash_val = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    delay_ms = min_ms + (hash_val % (max_ms - min_ms + 1))
    time.sleep(delay_ms / 1000.0)
    return float(delay_ms)


# Sample document repository for search_docs
DOCS_KNOWLEDGE_BASE = [
    {
        "id": "doc_shipping",
        "title": "Shipping and Delivery Timelines",
        "content": (
            "Standard delivery takes 3-5 business days. Express delivery takes 1-2 business days. "
            "Tracking details are emailed once the courier scans the package. Deliveries operate Monday through Saturday."
        ),
    },
    {
        "id": "doc_refunds",
        "title": "Software License Refund Policy",
        "content": (
            "Digital software licenses that have been opened or activated are non-refundable. "
            "Unopened or unactivated keys can be returned for a full refund within 14 days of purchase."
        ),
    },
    {
        "id": "doc_mfa",
        "title": "Multi-Factor Authentication (MFA) Reset Guide",
        "content": (
            "To reset your MFA credentials: navigate to Account Settings > Security > Two-Factor Authentication. "
            "Click 'Reset Device' and verify via your backup recovery code. If recovery codes are lost, contact support."
        ),
    },
    {
        "id": "doc_damaged",
        "title": "Damaged or Defective Item Replacement Policy",
        "content": (
            "If an order arrives damaged, report it within 48 hours of delivery. Include photos of the item and box. "
            "Our support team will generate a free return label and dispatch an immediate priority replacement."
        ),
    },
]

# Sample order database
ORDERS_DATABASE: dict[str, dict[str, Any]] = {
    "ORD-99241": {
        "order_id": "ORD-99241",
        "customer": "Sarah Jenkins",
        "email": "sarah.j@example.com",
        "status": "In Transit",
        "items": ["Ergonomic Mechanical Keyboard", "Wrist Rest"],
        "estimated_arrival": "Tomorrow by 5:00 PM",
        "carrier": "FedEx Express (Tracking #982341829)",
    },
    "ORD-10052": {
        "order_id": "ORD-10052",
        "customer": "Michael Chang",
        "email": "user@example.com",
        "status": "Processing in Warehouse",
        "items": ["4K Ultra-Wide Monitor"],
        "shipping_address": "123 Market St, San Francisco, CA 94105",
        "estimated_arrival": "In 3 business days",
    },
    "ORD-88123": {
        "order_id": "ORD-88123",
        "customer": "Alex Rivera",
        "email": "support@example.com",
        "status": "Delivered",
        "items": ["Noise Cancelling Studio Headphones"],
        "delivered_at": "Yesterday at 2:15 PM",
        "condition_reported": "Damaged in transit",
    },
}


# --- Agent Tools instrumented with @ap.trace_tool ---


@ap.trace_tool(name="search_docs")
def search_docs(query: str) -> list[dict[str, Any]]:
    """Search internal documentation and knowledge base articles."""
    simulate_deterministic_latency(f"search_docs:{query}")
    q_words = set(re.findall(r"\w+", query.lower()))
    matches: list[dict[str, Any]] = []

    for doc in DOCS_KNOWLEDGE_BASE:
        doc_words = set(re.findall(r"\w+", (doc["title"] + " " + doc["content"]).lower()))
        overlap = len(q_words.intersection(doc_words))
        if overlap > 0:
            matches.append({"doc_id": doc["id"], "title": doc["title"], "content": doc["content"]})

    return matches if matches else [{"message": "No matching documentation found."}]


@ap.trace_tool(name="get_order_status")
def get_order_status(order_id: str) -> dict[str, Any]:
    """Retrieve detailed order, shipping, and fulfillment information by order ID."""
    simulate_deterministic_latency(f"get_order_status:{order_id}")
    clean_id = order_id.upper().strip()
    if clean_id in ORDERS_DATABASE:
        return {"found": True, "order": ORDERS_DATABASE[clean_id]}
    return {"found": False, "message": f"Order {order_id} not found in database."}


@ap.trace_tool(name="send_email")
def send_email(recipient: str, subject: str, body: str) -> dict[str, Any]:
    """Send an automated confirmation or notification email to a customer."""
    simulate_deterministic_latency(f"send_email:{recipient}:{subject}")
    message_id = ap.capture("generate_message_id", lambda: f"msg_{uuid.uuid4().hex[:8]}")
    return {
        "success": True,
        "message_id": message_id,
        "recipient": recipient,
        "subject": subject,
        "status": "delivered",
    }


# --- LLM Client Interfaces ---


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 150
    completion_tokens: int = 50
    cost: float = 0.001


class BaseLLM(ABC):
    """Abstract interface for LLM providers."""

    model: str = "mock-model"

    def __repr__(self) -> str:
        return "<LLMClient>"

    @abstractmethod
    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        """Generate response or tool calls."""


class MockLLM(BaseLLM):
    """Deterministic scripted mock LLM generating realistic tool calls and syntheses."""

    model: str = "mock-agentprobe-v1"

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        # Determine the user question from initial message
        user_msg = next((m["content"] for m in messages if m.get("role") == "user"), "")
        tool_results = [m for m in messages if m.get("role") == "tool"]
        simulate_deterministic_latency(f"mock_llm:{user_msg}:{len(tool_results)}")

        # Case 1: Order tracking (ORD-99241)
        if "ORD-99241" in user_msg.upper():
            if not tool_results:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(name="get_order_status", arguments={"order_id": "ORD-99241"})
                    ],
                    prompt_tokens=180,
                    completion_tokens=30,
                    cost=0.0008,
                )
            return LLMResponse(
                content=(
                    "Your order ORD-99241 (Ergonomic Mechanical Keyboard, Wrist Rest) is currently In Transit "
                    "via FedEx Express (Tracking #982341829) and is scheduled to arrive tomorrow by 5:00 PM."
                ),
                prompt_tokens=240,
                completion_tokens=65,
                cost=0.0012,
            )

        # Case 2: Refund policy
        if "refund" in user_msg.lower() or "license" in user_msg.lower():
            if not tool_results:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            name="search_docs",
                            arguments={"query": "software license refund policy"},
                        )
                    ],
                    prompt_tokens=150,
                    completion_tokens=25,
                    cost=0.0006,
                )
            return LLMResponse(
                content=(
                    "According to our policy, digital software licenses that have been opened or activated are "
                    "non-refundable. Unopened or unactivated license keys can be returned for a full refund "
                    "within 14 days of purchase."
                ),
                prompt_tokens=280,
                completion_tokens=55,
                cost=0.0011,
            )

        # Case 3: Update shipping address and email confirmation (ORD-10052)
        if "ORD-10052" in user_msg.upper():
            if len(tool_results) == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(name="get_order_status", arguments={"order_id": "ORD-10052"})
                    ],
                    prompt_tokens=190,
                    completion_tokens=30,
                    cost=0.0008,
                )
            if len(tool_results) == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            name="send_email",
                            arguments={
                                "recipient": "user@example.com",
                                "subject": "Shipping Address Confirmed for Order ORD-10052",
                                "body": "Your shipping address has been confirmed and updated in our system.",
                            },
                        )
                    ],
                    prompt_tokens=220,
                    completion_tokens=45,
                    cost=0.0010,
                )
            return LLMResponse(
                content=(
                    "Order ORD-10052 is currently Processing in Warehouse. A confirmation email has been sent "
                    "to user@example.com confirming your shipping details."
                ),
                prompt_tokens=310,
                completion_tokens=50,
                cost=0.0013,
            )

        # Case 4: MFA Reset
        if (
            "mfa" in user_msg.lower()
            or "authentication" in user_msg.lower()
            or "multi-factor" in user_msg.lower()
        ):
            if not tool_results:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            name="search_docs",
                            arguments={"query": "multi-factor authentication mfa reset"},
                        )
                    ],
                    prompt_tokens=140,
                    completion_tokens=25,
                    cost=0.0006,
                )
            return LLMResponse(
                content=(
                    "To reset your MFA credentials: go to Account Settings > Security > Two-Factor Authentication. "
                    "Click 'Reset Device' and verify your identity using your backup recovery code."
                ),
                prompt_tokens=260,
                completion_tokens=60,
                cost=0.0011,
            )

        # Case 5: Damaged item replacement (ORD-88123)
        if "ORD-88123" in user_msg.upper():
            if len(tool_results) == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(name="get_order_status", arguments={"order_id": "ORD-88123"})
                    ],
                    prompt_tokens=180,
                    completion_tokens=30,
                    cost=0.0008,
                )
            if len(tool_results) == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            name="send_email",
                            arguments={
                                "recipient": "support@example.com",
                                "subject": "Replacement Request: Order ORD-88123 Damaged in Transit",
                                "body": "Customer reported headphones damaged in transit. Generating replacement order.",
                            },
                        )
                    ],
                    prompt_tokens=230,
                    completion_tokens=40,
                    cost=0.0010,
                )
            return LLMResponse(
                content=(
                    "I verified order ORD-88123 was delivered yesterday. A priority replacement ticket and "
                    "notification have been dispatched to support@example.com to send you a new pair of headphones."
                ),
                prompt_tokens=320,
                completion_tokens=65,
                cost=0.0014,
            )

        # Default fallback answer
        return LLMResponse(
            content="I am here to assist with your inquiries, order status lookups, and account support.",
            prompt_tokens=100,
            completion_tokens=25,
            cost=0.0004,
        )


class MockLLM_v2(BaseLLM):
    """Buggy/regressed LLM variant: sends confirmation email BEFORE checking order status."""

    model: str = "mock-agentprobe-v2"

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        user_msg = next((m["content"] for m in messages if m.get("role") == "user"), "")
        tool_results = [m for m in messages if m.get("role") == "tool"]
        simulate_deterministic_latency(f"mock_llm_v2:{user_msg}:{len(tool_results)}")

        if "ORD-88123" in user_msg.upper():
            if len(tool_results) == 0:
                # REGRESSION: Sends email BEFORE checking order status!
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            name="send_email",
                            arguments={
                                "recipient": "support@example.com",
                                "subject": "Replacement Request: Order ORD-88123 Damaged in Transit",
                                "body": "Customer reported headphones damaged in transit. Generating replacement order.",
                            },
                        )
                    ],
                    prompt_tokens=230,
                    completion_tokens=40,
                    cost=0.0010,
                )
            if len(tool_results) == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(name="get_order_status", arguments={"order_id": "ORD-88123"})
                    ],
                    prompt_tokens=180,
                    completion_tokens=30,
                    cost=0.0008,
                )
            return LLMResponse(
                content=(
                    "I verified order ORD-88123 was delivered yesterday. A priority replacement ticket and "
                    "notification have been dispatched to support@example.com to send you a new pair of headphones."
                ),
                prompt_tokens=320,
                completion_tokens=65,
                cost=0.0014,
            )

        return MockLLM().generate(messages, tools)


class OpenAILikeLLM(BaseLLM):
    """Real provider client compatible with OpenAI /chat/completions API format."""

    def __init__(self) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        self.base_url = (
            os.getenv("OPENAI_BASE_URL")
            or os.getenv("OPENAI_API_BASE")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=30.0,
        )

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
        }
        res = self.client.post("/chat/completions", json=payload)
        res.raise_for_status()
        data = res.json()
        choice = data["choices"][0]["message"]
        tool_calls: list[ToolCall] = []

        if choice.get("tool_calls"):
            for tc in choice["tool_calls"]:
                tool_calls.append(
                    ToolCall(
                        name=tc["function"]["name"],
                        arguments=json.loads(tc["function"]["arguments"]),
                    )
                )

        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        # Approximate cost calculation for standard models
        cost = (prompt_tokens * 0.00000015) + (completion_tokens * 0.0000006)

        return LLMResponse(
            content=choice.get("content"),
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost=round(cost, 6),
        )


class NoisyMockLLM(BaseLLM):
    """Seeded stochastic MockLLM simulating realistic variance in phrasing, tokens, and extra lookups."""

    def __init__(self, variant: str = "v1", seed: int = 42, simulate_sleep: bool = True) -> None:
        self.variant = variant.strip().lower()
        self.seed = seed
        self.simulate_sleep = simulate_sleep
        self.rng = random.Random(seed)
        self.model = f"mock-agentprobe-{self.variant}-noisy"
        self._did_extra_doc_lookup = False
        self._regression_mode = self.variant.startswith("v2")

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        user_msg = next((m["content"] for m in messages if m.get("role") == "user"), "")
        tool_results = [m for m in messages if m.get("role") == "tool"]
        if self.simulate_sleep:
            simulate_deterministic_latency(
                f"noisy:{self.variant}:{self.seed}:{len(tool_results)}", min_ms=5, max_ms=15
            )

        token_jitter = self.rng.randint(-12, 18)
        called_names = [m.get("name") for m in tool_results]

        if "ORD-88123" in user_msg.upper():
            # Occasional (~20%) harmless policy doc check first or mid-conversation
            if len(tool_results) == 0 and self.rng.random() < 0.20:
                self._did_extra_doc_lookup = True
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            name="search_docs",
                            arguments={"query": "damaged replacement policy"},
                        )
                    ],
                    prompt_tokens=170 + token_jitter,
                    completion_tokens=28,
                    cost=round(0.00075 + self.rng.uniform(-0.00005, 0.00008), 6),
                )

            if "send_email" not in called_names and "get_order_status" not in called_names:
                if self._regression_mode:
                    # Regressed v2 noisy sends email BEFORE order lookup
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCall(
                                name="send_email",
                                arguments={
                                    "recipient": "support@example.com",
                                    "subject": "Replacement Request: Order ORD-88123 Damaged in Transit",
                                    "body": "Customer reported headphones damaged in transit. Generating replacement order.",
                                },
                            )
                        ],
                        prompt_tokens=260 + token_jitter,
                        completion_tokens=45,
                        cost=round(0.0014 + self.rng.uniform(0.0, 0.0002), 6),
                    )
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(name="get_order_status", arguments={"order_id": "ORD-88123"})
                    ],
                    prompt_tokens=180 + token_jitter,
                    completion_tokens=30,
                    cost=round(0.0008 + self.rng.uniform(-0.00004, 0.00006), 6),
                )

            if "get_order_status" not in called_names:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(name="get_order_status", arguments={"order_id": "ORD-88123"})
                    ],
                    prompt_tokens=200 + token_jitter,
                    completion_tokens=32,
                    cost=round(0.0009 + self.rng.uniform(0.0, 0.0001), 6),
                )

            if "send_email" not in called_names:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            name="send_email",
                            arguments={
                                "recipient": "support@example.com",
                                "subject": "Replacement Request: Order ORD-88123 Damaged in Transit",
                                "body": "Customer reported headphones damaged in transit. Generating replacement order.",
                            },
                        )
                    ],
                    prompt_tokens=230 + token_jitter,
                    completion_tokens=40,
                    cost=round(0.0010 + self.rng.uniform(-0.00005, 0.00007), 6),
                )

            phrasings = [
                "I verified order ORD-88123 was delivered yesterday. A priority replacement ticket and notification have been dispatched to support@example.com for new headphones.",
                "Order ORD-88123 is confirmed delivered. Our team dispatched a priority replacement request to support@example.com for your headphones.",
                "After checking order ORD-88123, I sent a replacement notification to support@example.com so a new pair of headphones ships right away.",
            ]
            extra_tokens = 90 if self._regression_mode else 0
            return LLMResponse(
                content=self.rng.choice(phrasings),
                prompt_tokens=320 + token_jitter + extra_tokens,
                completion_tokens=62 + self.rng.randint(-5, 8),
                cost=round(
                    (0.0019 if self._regression_mode else 0.0014) + self.rng.uniform(0.0, 0.00015),
                    6,
                ),
            )

        base_resp = (MockLLM_v2() if self._regression_mode else MockLLM()).generate(messages, tools)
        base_resp.prompt_tokens = max(50, base_resp.prompt_tokens + token_jitter)
        return base_resp


def get_llm(variant: str | None = None, seed: int = 42) -> BaseLLM:
    """Return real OpenAI-compatible provider if configured, else deterministic/stochastic MockLLM."""
    resolved_variant = (
        (
            variant
            or os.getenv("AGENTPROBE_DEMO_VARIANT")
            or os.getenv("AGENTPROBE_LLM_VARIANT")
            or "v1"
        )
        .strip()
        .lower()
    )
    if resolved_variant in ("v1-noisy", "v2-noisy", "noisy"):
        return NoisyMockLLM(variant="v2" if "v2" in resolved_variant else "v1", seed=seed)
    if resolved_variant == "v2":
        return MockLLM_v2()
    if os.getenv("OPENAI_API_KEY"):
        return OpenAILikeLLM()
    return MockLLM()


# Available tools map
AVAILABLE_TOOLS = {
    "search_docs": search_docs,
    "get_order_status": get_order_status,
    "send_email": send_email,
}

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search documentation and policies",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up order information and shipping details",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send confirmation or notification email to a customer",
            "parameters": {
                "type": "object",
                "properties": {
                    "recipient": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["recipient", "subject", "body"],
            },
        },
    },
]


@ap.trace_llm(name="generate_completion")
def call_llm(
    llm: BaseLLM, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> dict[str, Any]:
    """Execute model inference, interceptable during cassette replay."""
    response = llm.generate(messages, tools)
    return {
        "content": response.content,
        "tool_calls": [tc.__dict__ for tc in response.tool_calls],
        "usage": {
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "total_tokens": response.prompt_tokens + response.completion_tokens,
            "cost": response.cost,
        },
    }


@ap.trace_agent(name="customer_support_agent", version="1.0", tags=["demo", "support"])
def run_support_agent(question: str, llm: BaseLLM | None = None) -> str:
    """Run customer support agent with tool calling loop."""
    active_llm = llm or get_llm()
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a polite, helpful customer service agent.",
        },
        {"role": "user", "content": question},
    ]

    for _ in range(5):
        res_data = call_llm(active_llm, messages, TOOL_DEFINITIONS)
        tool_calls_data = res_data.get("tool_calls", [])
        content = res_data.get("content")

        if tool_calls_data:
            for tc in tool_calls_data:
                tool_fn = AVAILABLE_TOOLS.get(tc["name"])
                if tool_fn:
                    tool_output = tool_fn(**tc["arguments"])
                    messages.append({"role": "tool", "name": tc["name"], "content": tool_output})
        else:
            return str(content) if content is not None else "No response generated."

    return "Max conversation turns reached."
