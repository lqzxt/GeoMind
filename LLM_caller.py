from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Any, Dict, Tuple

import requests


DEFAULT_REWARD_MODEL_URL = (
    "http://trained-scorer-llm.local/v1/chat/completions"
)
DEFAULT_REWARD_MODEL_NAME = "trained-reward-scorer"
RUBRIC_KEYS = ("accuracy", "completeness", "clarity", "depth_info")


def get_reward_response(
    prompt: str,
    max_retries: int = 3,
    timeout: Tuple[float, float] = (10.0, 120.0),
) -> str:
    url = os.getenv("REWARD_MODEL_URL", DEFAULT_REWARD_MODEL_URL)
    model = os.getenv("REWARD_MODEL_NAME", DEFAULT_REWARD_MODEL_NAME)
    return _chat_response(prompt, url, model, max_retries, timeout)


def get_inference_response(prompt: str) -> str:
    url = os.getenv("INFERENCE_MODEL_URL", "http://localhost:8000/v1/chat/completions")
    model = os.getenv("INFERENCE_MODEL_NAME", "Qwen3-4B")
    return _chat_response(prompt, url, model, 3, (10.0, 120.0))


def _chat_response(
    prompt: str, url: str, model: str, max_retries: int, timeout: Tuple[float, float]
) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
    }
    headers = {"Content-Type": "application/json"}
    last_error: Exception | None = None

    for attempt in range(max(1, max_retries)):
        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(str(item) for item in content)
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Model returned an empty response")
            return content
        except (
            requests.RequestException,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
        ) as exc:
            last_error = exc
            if attempt + 1 < max(1, max_retries):
                time.sleep(attempt + 1)

    raise RuntimeError(
        f"Model request failed after {max(1, max_retries)} attempts"
    ) from last_error


def parse_reward_json(response: str) -> Dict[str, float]:
    data = _extract_json_object(response)
    scores: Dict[str, float] = {}
    for key in RUBRIC_KEYS:
        if key in data:
            scores[key] = _normalize_score(data[key], key)

    if "overall_score" in data:
        scores["overall_score"] = _normalize_score(
            data["overall_score"], "overall_score"
        )
    elif len(scores) == len(RUBRIC_KEYS):
        scores["overall_score"] = sum(scores.values()) / len(RUBRIC_KEYS)
    else:
        raise ValueError(
            "Reward JSON must contain overall_score or all rubric scores"
        )
    return scores


def _normalize_score(value: Any, key: str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Reward score {key} must be numeric") from exc
    if not math.isfinite(score):
        raise ValueError(f"Reward score {key} must be finite")
    return max(0.0, min(1.0, score))


def _extract_json_object(response: str) -> Dict[str, Any]:
    if not isinstance(response, str) or not response.strip():
        raise ValueError("Reward response is empty")
    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        response,
        re.DOTALL | re.IGNORECASE,
    )
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(response.strip())
    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            value, _ = decoder.raw_decode(candidate)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
        for index, character in enumerate(candidate):
            if character != "{":
                continue
            try:
                value, _ = decoder.raw_decode(candidate[index:])
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                continue
    raise ValueError("Reward response does not contain a JSON object")


__all__ = ["get_inference_response", "get_reward_response", "parse_reward_json"]
