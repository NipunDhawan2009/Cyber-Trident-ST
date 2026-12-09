"""
Hack Club AI API Client (OpenAI-compatible proxy).
Credentials are read exclusively from Hugging Face Spaces Secrets.
"""

import json
import logging
import re
from typing import Any, Dict, List

import requests

from config import (
    HACKCLUB_AI_BASE_URL,
    HACKCLUB_AI_DEFAULT_MODEL,
    get_hf_space_secret,
    is_hf_spaces,
)

logger = logging.getLogger(__name__)


def _strip_json_fences(text: str) -> str:
    """Remove optional markdown code fences around a JSON payload."""
    cleaned = text.strip()
    match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", cleaned, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return cleaned


def _extract_http_error_detail(resp: requests.Response) -> str:
    """Safely extract status code and error message without exposing credentials."""
    try:
        data = resp.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return f"HTTP {resp.status_code}: {err['message']}"
        if isinstance(err, str):
            return f"HTTP {resp.status_code}: {err}"
        if data.get("message"):
            return f"HTTP {resp.status_code}: {data['message']}"
    except Exception:
        pass
    body = (resp.text or "").strip().replace("\n", " ")[:200]
    return f"HTTP {resp.status_code}" + (f": {body}" if body else "")


def _clean_secret(val: str) -> str:
    return val.strip().strip('"').strip("'")


def get_hackclub_status() -> Dict[str, Any]:
    """Return non-sensitive status of Hack Club AI availability."""
    in_spaces = is_hf_spaces()
    has_key = bool(_clean_secret(get_hf_space_secret("HACKCLUB_AI_API_KEY")))
    return {
        "in_hf_spaces": in_spaces,
        "configured": in_spaces and has_key,
    }


def _strip_images_from_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fallback helper that extracts text parts from multimodal messages for text-only models."""
    converted = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            text_parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            converted.append({**msg, "content": "\n".join(p for p in text_parts if p)})
        else:
            converted.append(msg)
    return converted


def call_hackclub_chat(
    messages: List[Dict[str, Any]],
    temperature: float = 0.1,
    timeout: int = 60,
) -> Dict[str, Any]:
    """
    Send a chat completion request to Hack Club AI API and parse structured JSON.
    Uses HACKCLUB_AI_API_KEY exclusively from Hugging Face Spaces Secrets.
    """
    if not is_hf_spaces():
        return {
            "error": (
                "Hack Club AI API secret (HACKCLUB_AI_API_KEY) is only available "
                "when running inside Hugging Face Spaces."
            )
        }

    api_key = _clean_secret(get_hf_space_secret("HACKCLUB_AI_API_KEY"))
    if not api_key:
        return {
            "error": (
                "HACKCLUB_AI_API_KEY is not configured. Add it under "
                "Hugging Face Spaces Settings -> Secrets."
            )
        }

    model = (
        _clean_secret(get_hf_space_secret("HACKCLUB_AI_MODEL", HACKCLUB_AI_DEFAULT_MODEL))
        or HACKCLUB_AI_DEFAULT_MODEL
    )
    endpoint = f"{HACKCLUB_AI_BASE_URL.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }

    try:
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)

        # Retry without response_format if upstream rejects it (400/422)
        if resp.status_code in (400, 422):
            payload.pop("response_format", None)
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)

        # If multimodal image content is rejected by a text-only model, retry with OCR text only
        if resp.status_code in (400, 422) and any(isinstance(m.get("content"), list) for m in messages):
            payload["messages"] = _strip_images_from_messages(messages)
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)

        if not resp.ok:
            detail = _extract_http_error_detail(resp)
            logger.error("Hack Club AI API error (%s)", detail)
            return {"error": f"Hack Club AI API request failed ({detail})"}

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return {"error": "Hack Club AI API returned an empty response."}

        raw_text = (choices[0].get("message", {}).get("content") or "").strip()
        try:
            parsed = json.loads(_strip_json_fences(raw_text))
            if isinstance(parsed, dict):
                parsed["raw_response"] = raw_text
                return parsed
        except json.JSONDecodeError:
            pass

        return {
            "threat_detected": False,
            "threat_types": ["Unknown (JSON Parsing Failed)"],
            "analysis": "The AI backend did not return valid JSON.",
            "recommended_action": "Please manually review the raw output below.",
            "raw_response": raw_text,
        }
    except requests.RequestException as e:
        logger.error("Hack Club AI API request failed: %s", type(e).__name__)
        return {"error": f"Hack Club AI API request failed: {type(e).__name__}"}
    except Exception as e:
        logger.error("Unexpected Hack Club AI API error: %s", type(e).__name__)
        return {"error": f"Hack Club AI API error: {str(e)}"}
