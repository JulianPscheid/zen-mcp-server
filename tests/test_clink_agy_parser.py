"""Tests for the Antigravity CLI plain-text parser."""

import pytest

from clink.parsers import get_parser
from clink.parsers.agy import AgyTextParser
from clink.parsers.base import ParserError


def test_when_agy_stdout_has_text_should_strip_and_return_content():
    parser = AgyTextParser()

    parsed = parser.parse(stdout="\n  Hello from Agy  \n", stderr="")

    assert parsed.content == "Hello from Agy"
    assert parsed.metadata == {}


def test_when_stderr_present_should_preserve_stripped_stderr_metadata():
    parser = AgyTextParser()

    parsed = parser.parse(stdout="Hello", stderr="\nwarning: tool note\n")

    assert parsed.content == "Hello"
    assert parsed.metadata == {"stderr": "warning: tool note"}


def test_when_parser_registered_should_return_agy_text_parser():
    parser = get_parser("agy_text")

    assert isinstance(parser, AgyTextParser)


@pytest.mark.parametrize("stdout", ["", "   ", "\n\t\n"])
def test_when_agy_stdout_is_empty_should_raise_parser_error(stdout):
    parser = AgyTextParser()

    with pytest.raises(ParserError):
        parser.parse(stdout=stdout, stderr="warning without content")
