"""Parser for Antigravity CLI plain-text output."""

from __future__ import annotations

from .base import BaseParser, ParsedCLIResponse, ParserError


class AgyTextParser(BaseParser):
    """Parse stdout produced by `agy -p` print mode."""

    name = "agy_text"

    def parse(self, stdout: str, stderr: str) -> ParsedCLIResponse:
        content = stdout.strip()
        if not content:
            raise ParserError("Antigravity CLI returned empty stdout")

        metadata: dict[str, str] = {}
        stderr_text = stderr.strip()
        if stderr_text:
            metadata["stderr"] = stderr_text

        return ParsedCLIResponse(content=content, metadata=metadata)
