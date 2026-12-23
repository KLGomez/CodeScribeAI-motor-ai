"""Consumo aislado por petición, compartido por las ramas paralelas de LangGraph."""
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel


class ModelCall(BaseModel):
    model: str
    inputTokens: int | None = None
    outputTokens: int | None = None
    totalTokens: int | None = None
    completed: bool = False


@dataclass
class Usage:
    calls: list[ModelCall] = field(default_factory=list)
    commit: str | None = None


current_usage: ContextVar[Usage | None] = ContextVar("current_usage", default=None)


async def invoke_measured(chain: Any, inputs: Any, model: Any) -> Any:
    usage = current_usage.get()
    if usage is None:
        return await chain.ainvoke(inputs)
    call = ModelCall(model=str(getattr(model, "model", None) or type(model).__name__))
    usage.calls.append(call)
    result = await chain.ainvoke(inputs)
    call.completed = True
    raw = result.get("raw") if isinstance(result, dict) else result
    metadata = getattr(raw, "usage_metadata", None) or {}
    call.inputTokens = metadata.get("input_tokens")
    call.outputTokens = metadata.get("output_tokens")
    call.totalTokens = metadata.get("total_tokens")
    if call.totalTokens is None and call.inputTokens is not None and call.outputTokens is not None:
        call.totalTokens = call.inputTokens + call.outputTokens
    return result
