"""Parser for Grok CLI JSON output."""

from __future__ import annotations

import json
from typing import Any

from .base import BaseParser, ParsedCLIResponse, ParserError


class GrokJSONParser(BaseParser):
    """Parse stdout produced by `grok --output-format json`."""

    name = "grok_json"

    def parse(self, stdout: str, stderr: str) -> ParsedCLIResponse:
        if not stdout.strip():
            raise ParserError("Grok CLI returned empty stdout while JSON output was expected")

        try:
            payload: dict[str, Any] = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise ParserError(f"Failed to decode Grok CLI JSON output: {exc}") from exc

        if not isinstance(payload, dict):
            raise ParserError("Grok CLI returned unexpected JSON payload")

        text = payload.get("text")
        content = text.strip() if isinstance(text, str) else ""
        if not content:
            raise ParserError("Grok CLI response is missing a non-empty 'text' field")

        metadata: dict[str, Any] = {"raw": payload}
        for key in ("stopReason", "sessionId", "requestId", "thought"):
            value = payload.get(key)
            if value is not None:
                metadata[key] = value

        stderr_text = stderr.strip()
        if stderr_text:
            metadata["stderr"] = stderr_text

        return ParsedCLIResponse(content=content, metadata=metadata)
