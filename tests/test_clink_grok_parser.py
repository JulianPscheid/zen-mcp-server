"""Tests for the Grok CLI JSON parser."""

import json

import pytest

from clink.parsers import get_parser
from clink.parsers.base import ParserError
from clink.parsers.grok import GrokJSONParser


def test_when_grok_json_has_text_should_extract_content_and_metadata():
    parser = GrokJSONParser()
    stdout = json.dumps(
        {
            "text": "Hello",
            "stopReason": "EndTurn",
            "sessionId": "s",
            "requestId": "r",
            "thought": "t",
        }
    )

    parsed = parser.parse(stdout=stdout, stderr="")

    assert parsed.content == "Hello"
    assert parsed.metadata["raw"] == {
        "text": "Hello",
        "stopReason": "EndTurn",
        "sessionId": "s",
        "requestId": "r",
        "thought": "t",
    }
    assert parsed.metadata["stopReason"] == "EndTurn"
    assert parsed.metadata["sessionId"] == "s"
    assert parsed.metadata["requestId"] == "r"
    assert parsed.metadata["thought"] == "t"


def test_when_parser_registered_should_return_grok_json_parser():
    parser = get_parser("grok_json")

    assert isinstance(parser, GrokJSONParser)


@pytest.mark.parametrize(
    "stdout",
    [
        json.dumps({"text": ""}),
        json.dumps({"text": "   "}),
        json.dumps({"message": "do not fall back"}),
        json.dumps({"error": "do not fall back"}),
    ],
)
def test_when_grok_json_has_empty_or_missing_text_should_raise_parser_error(stdout):
    parser = GrokJSONParser()

    with pytest.raises(ParserError):
        parser.parse(stdout=stdout, stderr="")


def test_when_grok_stdout_is_invalid_json_should_raise_parser_error():
    parser = GrokJSONParser()

    with pytest.raises(ParserError):
        parser.parse(stdout="not json", stderr="")


def test_when_stderr_present_should_preserve_stderr_metadata():
    parser = GrokJSONParser()

    parsed = parser.parse(stdout=json.dumps({"text": "Hello"}), stderr="warning")

    assert parsed.content == "Hello"
    assert parsed.metadata["stderr"] == "warning"
