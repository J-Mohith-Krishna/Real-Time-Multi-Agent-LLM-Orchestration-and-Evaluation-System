import json
import math
from typing import Any

from pydantic import BaseModel

from app.schemas.budget import TokenEstimate


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_object_tokens(value: Any) -> TokenEstimate:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    serialized = json.dumps(value, default=str, separators=(",", ":"))
    total = estimate_text_tokens(serialized)
    return TokenEstimate(text_tokens=0, structured_tokens=total, total_tokens=total)


def estimate_mixed_tokens(text_values: list[str], structured_value: Any) -> TokenEstimate:
    text_tokens = sum(estimate_text_tokens(value) for value in text_values)
    structured_tokens = estimate_object_tokens(structured_value).structured_tokens
    return TokenEstimate(
        text_tokens=text_tokens,
        structured_tokens=structured_tokens,
        total_tokens=text_tokens + structured_tokens,
    )

