"""
Unified LLM Provider Interface.

Supports OpenRouter, Anthropic, and OpenAI with a common interface.
Includes cost tracking, retry logic, and structured output support.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, List, Dict, Any, Optional, Union
import os
import json
import time
from functools import lru_cache

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from loguru import logger
from pydantic import BaseModel


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class Message:
    """Chat message."""
    role: str  # system, user, assistant
    content: str


@dataclass
class CompletionResponse:
    """Standardized completion response."""
    content: str
    usage: Dict[str, int]  # prompt_tokens, completion_tokens, total_tokens
    model: str
    cost_usd: float
    provider: str
    latency_ms: float


@dataclass
class EmbeddingResponse:
    """Standardized embedding response."""
    embedding: List[float]
    usage: Dict[str, int]
    model: str
    cost_usd: float
    provider: str


# =============================================================================
# Cost Tracking
# =============================================================================

# Approximate pricing per 1M tokens (input, output) in USD
MODEL_PRICING = {
    # OpenRouter models
    "openrouter/claude-3.5-sonnet": (3.00, 15.00),
    "openrouter/claude-3.5-haiku": (0.80, 4.00),
    "openrouter/gpt-4o": (5.00, 15.00),
    "openrouter/gpt-4o-mini": (0.15, 0.60),
    "openrouter/deepseek-coder": (0.14, 0.28),
    "openrouter/codellama-70b-instruct": (0.59, 0.79),
    "openrouter/llama-3.1-70b-instruct": (0.59, 0.79),
    # Anthropic direct
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    # OpenAI direct
    "gpt-4o-2024-08-06": (5.00, 15.00),
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
    # Nvidia direct (Nemotron, etc.)
    "nvidia/nemotron-3-ultra": (0.00, 0.00),  # Free tier during preview
    "nvidia/nemotron-4-340b": (0.00, 0.00),
    "nvidia/llama-3.1-nemotron-70b": (0.00, 0.00),
    # Embeddings
    "text-embedding-3-small": (0.02, 0.02),
    "text-embedding-3-large": (0.13, 0.13),
    "openrouter/text-embedding-3-small": (0.02, 0.02),
}


class CostTracker:
    """Tracks token usage and costs across providers."""
    
    def __init__(self, daily_limit: float = 10.0, monthly_limit: float = 100.0):
        self.daily_limit = daily_limit
        self.monthly_limit = monthly_limit
        self._daily_cost = 0.0
        self._monthly_cost = 0.0
        self._daily_reset = time.time() + 86400
        self._monthly_reset = time.time() + 2592000
        self._history: List[Dict] = []
    
    def record(self, model: str, usage: Dict[str, int], provider: str) -> float:
        """Record usage and return cost."""
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        
        pricing = MODEL_PRICING.get(model, (0.0, 0.0))
        input_cost = (input_tokens / 1_000_000) * pricing[0]
        output_cost = (output_tokens / 1_000_000) * pricing[1]
        total_cost = input_cost + output_cost
        
        self._daily_cost += total_cost
        self._monthly_cost += total_cost
        
        record = {
            "timestamp": time.time(),
            "model": model,
            "provider": provider,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": total_cost,
        }
        self._history.append(record)
        
        logger.info(f"Cost: ${total_cost:.6f} | Daily: ${self._daily_cost:.4f}/${self.daily_limit} | Monthly: ${self._monthly_cost:.4f}/${self.monthly_limit}")
        
        return total_cost
    
    def check_limits(self) -> tuple[bool, str]:
        """Check if limits exceeded. Returns (ok, message)."""
        if self._daily_cost >= self.daily_limit:
            return False, f"Daily cost limit exceeded: ${self._daily_cost:.2f}/${self.daily_limit}"
        if self._monthly_cost >= self.monthly_limit:
            return False, f"Monthly cost limit exceeded: ${self._monthly_cost:.2f}/${self.monthly_limit}"
        return True, "OK"
    
    def get_summary(self) -> Dict:
        """Get cost summary."""
        return {
            "daily_cost": self._daily_cost,
            "daily_limit": self.daily_limit,
            "monthly_cost": self._monthly_cost,
            "monthly_limit": self.monthly_limit,
            "total_requests": len(self._history),
        }


# Global cost tracker instance
_cost_tracker: Optional[CostTracker] = None


def get_cost_tracker() -> CostTracker:
    """Get or create global cost tracker."""
    global _cost_tracker
    if _cost_tracker is None:
        daily = float(os.getenv("MAX_DAILY_COST_USD", "10.0"))
        monthly = float(os.getenv("MAX_MONTHLY_COST_USD", "100.0"))
        _cost_tracker = CostTracker(daily, monthly)
    return _cost_tracker


# =============================================================================
# Base Provider
# =============================================================================

class Provider(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(self, api_key: str = None, **kwargs):
        self.api_key = api_key
        self.name = self.__class__.__name__.replace("Provider", "").lower()
    
    @abstractmethod
    def complete(self, messages: List[Message], model: str, **kwargs) -> CompletionResponse:
        """Generate a completion."""
        pass
    
    @abstractmethod
    def stream(self, messages: List[Message], model: str, **kwargs) -> Iterator[str]:
        """Stream a completion."""
        pass
    
    @abstractmethod
    def embed(self, text: str, model: str) -> EmbeddingResponse:
        """Generate embeddings."""
        pass
    
    def _check_cost_limits(self) -> None:
        """Check cost limits before making request."""
        tracker = get_cost_tracker()
        ok, msg = tracker.check_limits()
        if not ok:
            raise RuntimeError(f"Cost limit exceeded: {msg}")
    
    def _record_usage(self, model: str, usage: Dict[str, int]) -> float:
        """Record usage and return cost."""
        tracker = get_cost_tracker()
        return tracker.record(model, usage, self.name)


# =============================================================================
# OpenRouter Provider
# =============================================================================

class OpenRouterProvider(Provider):
    """OpenRouter API - access to 100+ models via single endpoint."""
    
    def __init__(self, api_key: str = None, base_url: str = "https://openrouter.ai/api/v1"):
        super().__init__(api_key)
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.base_url = base_url
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "HTTP-Referer": "https://github.com/point-break",
                "X-Title": "Project HASHBREAK",
            },
            timeout=120.0,
        )
    
    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.HTTPStatusError)),
    )
    def complete(self, messages: List[Message], model: str, **kwargs) -> CompletionResponse:
        self._check_cost_limits()
        
        start = time.time()
        
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 4096),
            "response_format": kwargs.get("response_format"),
        }
        
        # Remove None values
        payload = {k: v for k, v in payload.items() if v is not None}
        
        response = self.client.post("/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        
        latency = (time.time() - start) * 1000
        
        content = data["choices"][0]["message"]["content"]
        usage = data["usage"]
        
        cost = self._record_usage(model, usage)
        
        return CompletionResponse(
            content=content,
            usage=usage,
            model=model,
            cost_usd=cost,
            provider=self.name,
            latency_ms=latency,
        )
    
    def stream(self, messages: List[Message], model: str, **kwargs) -> Iterator[str]:
        self._check_cost_limits()
        
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 4096),
            "stream": True,
        }
        
        with self.client.stream("POST", "/chat/completions", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        delta = data["choices"][0]["delta"]
                        if "content" in delta:
                            yield delta["content"]
                    except json.JSONDecodeError:
                        continue
    
    def embed(self, text: str, model: str = "text-embedding-3-small") -> EmbeddingResponse:
        self._check_cost_limits()
        
        start = time.time()
        
        response = self.client.post(
            "/embeddings",
            json={"model": model, "input": text}
        )
        response.raise_for_status()
        data = response.json()
        
        latency = (time.time() - start) * 1000
        embedding = data["data"][0]["embedding"]
        usage = data["usage"]
        
        cost = self._record_usage(model, usage)
        
        return EmbeddingResponse(
            embedding=embedding,
            usage=usage,
            model=model,
            cost_usd=cost,
            provider=self.name,
        )


# =============================================================================
# Anthropic Provider
# =============================================================================

class AnthropicProvider(Provider):
    """Direct Anthropic API."""
    
    def __init__(self, api_key: str = None, base_url: str = "https://api.anthropic.com"):
        super().__init__(api_key)
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.base_url = base_url
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            timeout=120.0,
        )
    
    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.HTTPStatusError)),
    )
    def complete(self, messages: List[Message], model: str, **kwargs) -> CompletionResponse:
        self._check_cost_limits()
        
        start = time.time()
        
        # Separate system message
        system_msg = None
        chat_messages = []
        for m in messages:
            if m.role == "system":
                system_msg = m.content
            else:
                chat_messages.append({"role": m.role, "content": m.content})
        
        payload = {
            "model": model,
            "messages": chat_messages,
            "max_tokens": kwargs.get("max_tokens", 4096),
            "temperature": kwargs.get("temperature", 0.7),
        }
        if system_msg:
            payload["system"] = system_msg
        
        response = self.client.post("/v1/messages", json=payload)
        response.raise_for_status()
        data = response.json()
        
        latency = (time.time() - start) * 1000
        
        content = data["content"][0]["text"]
        usage = {
            "prompt_tokens": data["usage"]["input_tokens"],
            "completion_tokens": data["usage"]["output_tokens"],
            "total_tokens": data["usage"]["input_tokens"] + data["usage"]["output_tokens"],
        }
        
        cost = self._record_usage(model, usage)
        
        return CompletionResponse(
            content=content,
            usage=usage,
            model=model,
            cost_usd=cost,
            provider=self.name,
            latency_ms=latency,
        )
    
    def stream(self, messages: List[Message], model: str, **kwargs) -> Iterator[str]:
        self._check_cost_limits()
        
        system_msg = None
        chat_messages = []
        for m in messages:
            if m.role == "system":
                system_msg = m.content
            else:
                chat_messages.append({"role": m.role, "content": m.content})
        
        payload = {
            "model": model,
            "messages": chat_messages,
            "max_tokens": kwargs.get("max_tokens", 4096),
            "temperature": kwargs.get("temperature", 0.7),
            "stream": True,
        }
        if system_msg:
            payload["system"] = system_msg
        
        with self.client.stream("POST", "/v1/messages", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        if data["type"] == "content_block_delta":
                            yield data["delta"]["text"]
                    except json.JSONDecodeError:
                        continue
    
    def embed(self, text: str, model: str = "text-embedding-3-small") -> EmbeddingResponse:
        # Anthropic doesn't have embeddings API yet - fallback to OpenRouter
        raise NotImplementedError("Anthropic doesn't provide embeddings. Use OpenRouter or OpenAI.")


# =============================================================================
# Nvidia Provider
# =============================================================================

class NvidiaProvider(Provider):
    """Direct Nvidia API (Nemotron models) - OpenAI-compatible endpoint."""
    
    def __init__(self, api_key: str = None, base_url: str = "https://integrate.api.nvidia.com/v1"):
        super().__init__(api_key)
        self.api_key = api_key or os.getenv("NVIDIA_API_KEY")
        self.base_url = base_url
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
            },
            timeout=120.0,
        )
    
    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.HTTPStatusError)),
    )
    def complete(self, messages: List[Message], model: str, **kwargs) -> CompletionResponse:
        self._check_cost_limits()
        
        start = time.time()
        
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 4096),
            "response_format": kwargs.get("response_format"),
        }
        payload = {k: v for k, v in payload.items() if v is not None}
        
        response = self.client.post("/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        
        latency = (time.time() - start) * 1000
        
        content = data["choices"][0]["message"]["content"]
        usage = data["usage"]
        
        cost = self._record_usage(model, usage)
        
        return CompletionResponse(
            content=content,
            usage=usage,
            model=model,
            cost_usd=cost,
            provider=self.name,
            latency_ms=latency,
        )
    
    def stream(self, messages: List[Message], model: str, **kwargs) -> Iterator[str]:
        self._check_cost_limits()
        
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 4096),
            "stream": True,
        }
        
        with self.client.stream("POST", "/chat/completions", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        delta = data["choices"][0]["delta"]
                        if "content" in delta:
                            yield delta["content"]
                    except json.JSONDecodeError:
                        continue
    
    def embed(self, text: str, model: str = "text-embedding-3-small") -> EmbeddingResponse:
        # Nvidia doesn't provide embeddings directly via this endpoint
        raise NotImplementedError("Nvidia doesn't provide embeddings via this endpoint. Use OpenRouter or OpenAI.")


# =============================================================================
# OpenAI Provider
# =============================================================================

class OpenAIProvider(Provider):
    """Direct OpenAI API."""
    
    def __init__(self, api_key: str = None, base_url: str = "https://api.openai.com/v1"):
        super().__init__(api_key)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
            },
            timeout=120.0,
        )
    
    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.HTTPStatusError)),
    )
    def complete(self, messages: List[Message], model: str, **kwargs) -> CompletionResponse:
        self._check_cost_limits()
        
        start = time.time()
        
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 4096),
            "response_format": kwargs.get("response_format"),
        }
        payload = {k: v for k, v in payload.items() if v is not None}
        
        response = self.client.post("/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        
        latency = (time.time() - start) * 1000
        
        content = data["choices"][0]["message"]["content"]
        usage = data["usage"]
        
        cost = self._record_usage(model, usage)
        
        return CompletionResponse(
            content=content,
            usage=usage,
            model=model,
            cost_usd=cost,
            provider=self.name,
            latency_ms=latency,
        )
    
    def stream(self, messages: List[Message], model: str, **kwargs) -> Iterator[str]:
        self._check_cost_limits()
        
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 4096),
            "stream": True,
        }
        
        with self.client.stream("POST", "/chat/completions", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        delta = data["choices"][0]["delta"]
                        if "content" in delta:
                            yield delta["content"]
                    except json.JSONDecodeError:
                        continue
    
    def embed(self, text: str, model: str = "text-embedding-3-small") -> EmbeddingResponse:
        self._check_cost_limits()
        
        start = time.time()
        
        response = self.client.post(
            "/embeddings",
            json={"model": model, "input": text}
        )
        response.raise_for_status()
        data = response.json()
        
        latency = (time.time() - start) * 1000
        embedding = data["data"][0]["embedding"]
        usage = data["usage"]
        
        cost = self._record_usage(model, usage)
        
        return EmbeddingResponse(
            embedding=embedding,
            usage=usage,
            model=model,
            cost_usd=cost,
            provider=self.name,
        )


# =============================================================================
# Provider Factory
# =============================================================================

_PROVIDER_CACHE: Dict[str, Provider] = {}


def get_provider(name: str = "openrouter") -> Provider:
    """Get or create provider instance."""
    name = name.lower()
    
    if name in _PROVIDER_CACHE:
        return _PROVIDER_CACHE[name]
    
    providers = {
        "openrouter": OpenRouterProvider,
        "anthropic": AnthropicProvider,
        "openai": OpenAIProvider,
        "nvidia": NvidiaProvider,
    }
    
    if name not in providers:
        raise ValueError(f"Unknown provider: {name}. Choose from: {list(providers.keys())}")
    
    provider = providers[name]()
    _PROVIDER_CACHE[name] = provider
    return provider


def list_models(provider: str = "openrouter") -> List[str]:
    """List available models for a provider (OpenRouter only for now)."""
    if provider != "openrouter":
        return []
    
    p = get_provider("openrouter")
    response = p.client.get("/models")
    response.raise_for_status()
    data = response.json()
    return [m["id"] for m in data["data"]]


# =============================================================================
# High-Level Helpers
# =============================================================================

def complete(
    prompt: str,
    system: str = None,
    model: str = "openrouter/claude-3.5-sonnet",
    provider: str = "openrouter",
    **kwargs
) -> CompletionResponse:
    """Simple completion helper."""
    messages = []
    if system:
        messages.append(Message(role="system", content=system))
    messages.append(Message(role="user", content=prompt))
    
    p = get_provider(provider)
    return p.complete(messages, model, **kwargs)


def complete_structured(
    prompt: str,
    response_model: type[BaseModel],
    system: str = None,
    model: str = "openrouter/gpt-4o-mini",
    provider: str = "openrouter",
    **kwargs
) -> BaseModel:
    """Completion with structured output (Pydantic model)."""
    import json
    
    schema = response_model.model_json_schema()
    
    sys_prompt = f"""You are a helpful assistant that outputs valid JSON matching the given schema.

Schema:
{json.dumps(schema, indent=2)}

Output ONLY the JSON object, no markdown, no explanation."""
    
    if system:
        sys_prompt = f"{system}\n\n{sys_prompt}"
    
    response = complete(prompt, system=sys_prompt, model=model, provider=provider, 
                       response_format={"type": "json_object"}, **kwargs)
    
    try:
        data = json.loads(response.content)
        return response_model(**data)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON: {e}")
        logger.error(f"Raw response: {response.content}")
        raise


def embed(
    text: str,
    model: str = "text-embedding-3-small",
    provider: str = "openrouter"
) -> List[float]:
    """Simple embedding helper."""
    p = get_provider(provider)
    return p.embed(text, model).embedding


# =============================================================================
# Cost Summary
# =============================================================================

def get_cost_summary() -> Dict:
    """Get global cost summary."""
    return get_cost_tracker().get_summary()