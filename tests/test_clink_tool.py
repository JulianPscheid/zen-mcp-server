import asyncio
import importlib
import json
import shutil
from pathlib import Path

import pytest

import tools.clink as clink_module
from clink import get_registry
from clink.agents import AgentOutput
from clink.parsers.base import ParsedCLIResponse
from tools.clink import MAX_RESPONSE_CHARS, CLinkRequest, CLinkTool

_AGY_STUB_PREFIX = "Follow the instructions in the file at "
_AGY_STUB_SUFFIX = ". That file contains your complete task; read it first."


class DummyAgyProcess:
    def __init__(self, *, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0):
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self.communicate_inputs: list[bytes | None] = []

    async def communicate(self, input_data=None):
        self.communicate_inputs.append(input_data)
        return self._stdout, self._stderr


def _agy_prompt_stub(command: list[str]) -> str:
    idx = command.index("-p")
    return command[idx + 1]


def _agy_prompt_file_path(command: list[str]) -> Path:
    stub = _agy_prompt_stub(command)
    assert stub.startswith(_AGY_STUB_PREFIX)
    assert stub.endswith(_AGY_STUB_SUFFIX)
    return Path(stub[len(_AGY_STUB_PREFIX) : -len(_AGY_STUB_SUFFIX)])


@pytest.mark.asyncio
async def test_clink_tool_execute(monkeypatch):
    tool = CLinkTool()

    async def fake_run(**kwargs):
        return AgentOutput(
            parsed=ParsedCLIResponse(content="Hello from Gemini", metadata={"model_used": "gemini-2.5-pro"}),
            sanitized_command=["gemini", "-o", "json"],
            returncode=0,
            stdout='{"response": "Hello from Gemini"}',
            stderr="",
            duration_seconds=0.42,
            parser_name="gemini_json",
            output_file_content=None,
        )

    class DummyAgent:
        async def run(self, **kwargs):
            return await fake_run(**kwargs)

    def fake_create_agent(client):
        return DummyAgent()

    monkeypatch.setattr("tools.clink.create_agent", fake_create_agent)

    arguments = {
        "prompt": "Summarize the project",
        "cli_name": "gemini",
        "role": "default",
        "absolute_file_paths": [],
        "images": [],
    }

    results = await tool.execute(arguments)
    assert len(results) == 1

    payload = json.loads(results[0].text)
    assert payload["status"] in {"success", "continuation_available"}
    assert "Hello from Gemini" in payload["content"]
    metadata = payload.get("metadata", {})
    assert metadata.get("cli_name") == "gemini"
    assert metadata.get("command") == ["gemini", "-o", "json"]


def test_registry_lists_roles():
    registry = get_registry()
    clients = registry.list_clients()
    assert set(clients) == {"agy", "claude", "codex", "gemini", "grok"}
    roles = registry.list_roles("gemini")
    assert "default" in roles
    assert "default" in registry.list_roles("codex")
    codex_client = registry.get_client("codex")
    # Verify codex stays sandboxed while keeping upstream web_search_request support.
    assert codex_client.pre_subcommand_args == ["--enable", "web_search_request"]
    assert codex_client.config_args == [
        "--json",
        "--sandbox",
        "workspace-write",
        "-c",
        'approval_policy="never"',
    ]
    grok_client = registry.get_client("grok")
    assert grok_client.parser == "grok_json"
    assert grok_client.runner == "grok"
    assert grok_client.internal_args == ["--output-format", "json"]
    assert grok_client.config_args == ["--permission-mode", "acceptEdits"]
    assert set(registry.list_roles("grok")) == {"default", "planner", "codereviewer", "codegen"}
    assert grok_client.get_role("default").prompt_path.name == "default.txt"
    assert grok_client.get_role("planner").prompt_path.name == "default_planner.txt"
    assert grok_client.get_role("codereviewer").prompt_path.name == "default_codereviewer.txt"
    assert grok_client.get_role("codegen").prompt_path.name == "default_codegen.txt"
    for role_name in registry.list_roles("grok"):
        assert grok_client.get_role(role_name).prompt_path.exists()
    agy_client = registry.get_client("agy")
    assert agy_client.parser == "agy_text"
    assert agy_client.runner == "agy"
    assert agy_client.internal_args == []
    assert agy_client.config_args == [
        "--model",
        "Gemini 3.1 Pro (High)",
        "--dangerously-skip-permissions",
        "--print-timeout",
        "30m",
    ]
    assert set(registry.list_roles("agy")) == {"default", "planner", "codereviewer", "codegen"}
    assert agy_client.get_role("default").prompt_path.name == "default.txt"
    assert agy_client.get_role("planner").prompt_path.name == "default_planner.txt"
    assert agy_client.get_role("codereviewer").prompt_path.name == "default_codereviewer.txt"
    assert agy_client.get_role("codegen").prompt_path.name == "default_codegen.txt"
    for role_name in registry.list_roles("agy"):
        assert agy_client.get_role(role_name).prompt_path.exists()


def test_input_schema_lists_all_cli_clients_and_agy_roles():
    tool = CLinkTool()
    schema = tool.get_input_schema()

    assert set(schema["properties"]["cli_name"]["enum"]) == {"agy", "claude", "codex", "gemini", "grok"}
    assert "agy: codegen, codereviewer, default, planner" in schema["properties"]["role"]["description"]
    assert "cli_name" in schema["required"]


def test_max_response_chars_defaults_to_20000(monkeypatch):
    monkeypatch.delenv("CLINK_MAX_RESPONSE_CHARS", raising=False)

    reloaded = importlib.reload(clink_module)
    try:
        assert reloaded.MAX_RESPONSE_CHARS == 20_000
    finally:
        importlib.reload(clink_module)


def test_max_response_chars_uses_env_override(monkeypatch):
    monkeypatch.setenv("CLINK_MAX_RESPONSE_CHARS", "12000")

    reloaded = importlib.reload(clink_module)
    try:
        assert reloaded.MAX_RESPONSE_CHARS == 12_000
    finally:
        monkeypatch.delenv("CLINK_MAX_RESPONSE_CHARS", raising=False)
        importlib.reload(clink_module)


def test_max_response_chars_clamps_too_small_override(monkeypatch):
    monkeypatch.setenv("CLINK_MAX_RESPONSE_CHARS", "12")

    reloaded = importlib.reload(clink_module)
    try:
        assert reloaded.MAX_RESPONSE_CHARS == reloaded.MIN_RESPONSE_CHARS
    finally:
        monkeypatch.delenv("CLINK_MAX_RESPONSE_CHARS", raising=False)
        importlib.reload(clink_module)


def test_max_response_chars_rejects_invalid_override(monkeypatch):
    monkeypatch.setenv("CLINK_MAX_RESPONSE_CHARS", "not-a-number")

    reloaded = importlib.reload(clink_module)
    try:
        assert reloaded.MAX_RESPONSE_CHARS == reloaded.DEFAULT_MAX_RESPONSE_CHARS
    finally:
        monkeypatch.delenv("CLINK_MAX_RESPONSE_CHARS", raising=False)
        importlib.reload(clink_module)


def test_codegen_role_available():
    """Verify that the codegen role is available for all CLI clients."""
    registry = get_registry()
    clients = registry.list_clients()

    for cli_name in clients:
        roles = registry.list_roles(cli_name)
        assert "codegen" in roles, f"codegen role not found for {cli_name}"

        # Verify the role can be retrieved and has correct prompt path
        client = registry.get_client(cli_name)
        codegen_role = client.get_role("codegen")
        assert codegen_role.name == "codegen"
        assert codegen_role.prompt_path.exists(), f"codegen prompt file missing for {cli_name}"
        assert "default_codegen.txt" in str(codegen_role.prompt_path)


@pytest.mark.asyncio
async def test_clink_tool_defaults_to_first_cli(monkeypatch):
    tool = CLinkTool()

    async def fake_run(**kwargs):
        return AgentOutput(
            parsed=ParsedCLIResponse(content="Default CLI response", metadata={"events": ["foo"]}),
            sanitized_command=["gemini"],
            returncode=0,
            stdout='{"response": "Default CLI response"}',
            stderr="",
            duration_seconds=0.1,
            parser_name="gemini_json",
            output_file_content=None,
        )

    class DummyAgent:
        async def run(self, **kwargs):
            return await fake_run(**kwargs)

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    arguments = {
        "prompt": "Hello",
        "absolute_file_paths": [],
        "images": [],
    }

    result = await tool.execute(arguments)
    payload = json.loads(result[0].text)
    metadata = payload.get("metadata", {})
    assert metadata.get("cli_name") == tool._default_cli_name
    assert metadata.get("events_removed_for_normal") is True


@pytest.mark.asyncio
async def test_clink_tool_truncates_large_output(monkeypatch):
    tool = CLinkTool()

    summary_section = "<SUMMARY>This is the condensed summary.</SUMMARY>"
    long_text = "A" * (MAX_RESPONSE_CHARS + 500) + summary_section

    async def fake_run(**kwargs):
        return AgentOutput(
            parsed=ParsedCLIResponse(content=long_text, metadata={"events": ["event1", "event2"]}),
            sanitized_command=["codex"],
            returncode=0,
            stdout="{}",
            stderr="",
            duration_seconds=0.2,
            parser_name="codex_jsonl",
            output_file_content=None,
        )

    class DummyAgent:
        async def run(self, **kwargs):
            return await fake_run(**kwargs)

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    arguments = {
        "prompt": "Summarize",
        "cli_name": tool._default_cli_name,
        "absolute_file_paths": [],
        "images": [],
    }

    result = await tool.execute(arguments)
    payload = json.loads(result[0].text)
    assert payload["status"] in {"success", "continuation_available"}
    assert payload["content"].strip() == "This is the condensed summary."
    metadata = payload.get("metadata", {})
    assert metadata.get("output_summarized") is True
    assert metadata.get("events_removed_for_normal") is True
    assert metadata.get("output_original_length") == len(long_text)


@pytest.mark.asyncio
async def test_clink_tool_truncates_without_summary(monkeypatch):
    tool = CLinkTool()

    long_text = "B" * (MAX_RESPONSE_CHARS + 1000)

    async def fake_run(**kwargs):
        return AgentOutput(
            parsed=ParsedCLIResponse(content=long_text, metadata={"events": ["event"]}),
            sanitized_command=["codex"],
            returncode=0,
            stdout="{}",
            stderr="",
            duration_seconds=0.2,
            parser_name="codex_jsonl",
            output_file_content=None,
        )

    class DummyAgent:
        async def run(self, **kwargs):
            return await fake_run(**kwargs)

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    arguments = {
        "prompt": "Summarize",
        "cli_name": tool._default_cli_name,
        "absolute_file_paths": [],
        "images": [],
    }

    result = await tool.execute(arguments)
    payload = json.loads(result[0].text)
    assert payload["status"] in {"success", "continuation_available"}
    assert "exceeding the configured clink limit" in payload["content"]
    metadata = payload.get("metadata", {})
    assert metadata.get("output_truncated") is True
    assert metadata.get("events_removed_for_normal") is True
    assert metadata.get("output_original_length") == len(long_text)


@pytest.mark.asyncio
async def test_clink_codegen_role_structured_output(monkeypatch):
    """Test that codegen role handles structured code generation output."""
    tool = CLinkTool()

    # Simulate structured code generation output from a CLI
    structured_code = """<GENERATED-CODE>
1. Create new file calculator.py with basic arithmetic operations

<NEWFILE: calculator.py>
def add(a, b):
    return a + b

def multiply(a, b):
    return a * b
</NEWFILE>

<SUMMARY>
Created calculator.py with add and multiply functions. Functions accept numeric inputs and return results.
Test with: python -c "from calculator import add; print(add(2, 3))"
</SUMMARY>
</GENERATED-CODE>"""

    async def fake_run(**kwargs):
        return AgentOutput(
            parsed=ParsedCLIResponse(content=structured_code, metadata={"model_used": "gemini-2.5-pro"}),
            sanitized_command=["gemini", "-o", "json"],
            returncode=0,
            stdout='{"response": "code generated"}',
            stderr="",
            duration_seconds=1.5,
            parser_name="gemini_json",
            output_file_content=None,
        )

    class DummyAgent:
        async def run(self, **kwargs):
            return await fake_run(**kwargs)

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    arguments = {
        "prompt": "Create a calculator module with add and multiply functions",
        "cli_name": "gemini",
        "role": "codegen",
        "absolute_file_paths": [],
        "images": [],
    }

    results = await tool.execute(arguments)
    assert len(results) == 1

    payload = json.loads(results[0].text)
    assert payload["status"] in {"success", "continuation_available"}
    content = payload["content"]

    # Verify structured code format is preserved
    assert "<GENERATED-CODE>" in content
    assert "<NEWFILE: calculator.py>" in content
    assert "def add(a, b):" in content
    assert "def multiply(a, b):" in content
    assert "<SUMMARY>" in content

    metadata = payload.get("metadata", {})
    assert metadata.get("cli_name") == "gemini"
    assert metadata.get("role") == "codegen"


def test_apply_output_limit_codegen_with_summary_keeps_only_summary():
    tool = CLinkTool()
    client = tool._registry.get_client("gemini")
    generated_code = "def generated_function():\n    return 'important generated code'\n"
    summary = "Generated a helper function."
    content = (
        "<GENERATED-CODE>\n"
        f"<NEWFILE: generated.py>\n{generated_code}</NEWFILE>\n"
        f"{'x' * MAX_RESPONSE_CHARS}\n"
        f"<SUMMARY>{summary}</SUMMARY>\n"
        "</GENERATED-CODE>"
    )

    limited, metadata = tool._apply_output_limit(client, content, {"role": "codegen", "events": ["raw"]})

    assert limited == summary
    assert generated_code not in limited
    assert metadata["output_summarized"] is True
    assert metadata["output_original_length"] == len(content)
    assert metadata["output_limit"] == MAX_RESPONSE_CHARS
    assert metadata["events_removed_for_summary"] is True


def test_apply_output_limit_codegen_without_summary_keeps_excerpt_only():
    tool = CLinkTool()
    client = tool._registry.get_client("gemini")
    generated_code = "def generated_function():\n    return 'important generated code'\n"
    content = (
        "<GENERATED-CODE>\n"
        f"<NEWFILE: generated.py>\n{generated_code}</NEWFILE>\n"
        f"{'x' * MAX_RESPONSE_CHARS}\n"
        "</GENERATED-CODE>"
    )

    limited, metadata = tool._apply_output_limit(client, content, {"role": "codegen", "events": ["raw"]})

    assert "exceeding the configured clink limit" in limited
    assert "--- Begin excerpt" in limited
    assert generated_code in limited
    assert limited.rstrip().endswith("--- End excerpt ---")
    assert metadata["output_truncated"] is True
    assert metadata["output_original_length"] == len(content)
    assert metadata["output_limit"] == MAX_RESPONSE_CHARS
    assert metadata["output_excerpt_length"] == min(4000, MAX_RESPONSE_CHARS // 2)
    assert metadata["events_removed_for_truncated"] is True


@pytest.mark.parametrize(
    ("cli_name", "expected_phrase"),
    [
        ("claude", "Claude Code agent"),
        ("codex", "Codex CLI agent"),
        ("gemini", "Gemini CLI agent"),
        ("grok", "Grok CLI agent"),
        ("agy", "Antigravity CLI agent (Gemini)"),
    ],
)
def test_agent_capabilities_guidance_reflects_cli_name(cli_name, expected_phrase):
    tool = CLinkTool()
    client = tool._registry.get_client(cli_name)
    guidance = tool._agent_capabilities_guidance(client)
    assert expected_phrase in guidance
    if cli_name != "gemini":
        assert "Gemini CLI agent" not in guidance


@pytest.mark.asyncio
async def test_prepare_prompt_includes_cli_specific_guidance():
    tool = CLinkTool()
    client = tool._registry.get_client("claude")
    role = client.get_role("default")
    request = CLinkRequest(
        prompt="Review auth module",
        cli_name="claude",
        role="default",
    )

    prompt = await tool._prepare_prompt_for_role(
        request,
        role,
        client=client,
        system_prompt="",
        include_system_prompt=False,
    )

    assert "Claude Code agent" in prompt
    assert "Gemini CLI agent" not in prompt


@pytest.mark.asyncio
async def test_prepare_prompt_defaults_cli_name():
    tool = CLinkTool()
    request = CLinkRequest(prompt="Review auth module")

    prompt = await tool.prepare_prompt(request)

    assert "Gemini CLI agent" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_name", "expected_phrase", "expected_external"),
    [
        ("claude", "Claude Code agent", True),
        ("grok", "Grok CLI agent", True),
        ("codex", "Codex CLI agent", False),
        ("gemini", "Gemini CLI agent", False),
        ("agy", "Antigravity CLI agent (Gemini)", False),
    ],
)
async def test_prepare_prompt_system_prompt_delivery_by_cli(cli_name, expected_phrase, expected_external):
    tool = CLinkTool()
    client = tool._registry.get_client(cli_name)
    role = client.get_role("default")
    request = CLinkRequest(
        prompt="Review auth module",
        cli_name=cli_name,
        role="default",
    )
    system_prompt = role.prompt_path.read_text(encoding="utf-8").strip()

    prompt = await tool.prepare_prompt(request)

    assert tool._use_external_system_prompt(client) is expected_external
    assert expected_phrase in prompt
    assert "=== USER REQUEST ===\nReview auth module" in prompt
    if expected_external:
        assert system_prompt not in prompt
    else:
        assert system_prompt in prompt


@pytest.mark.asyncio
async def test_clink_tool_agy_uses_inline_prompt_file_stub_and_pinned_model(monkeypatch):
    tool = CLinkTool()
    process = DummyAgyProcess(stdout=b"Agy response\n")
    captured: dict[str, object] = {}

    async def fake_create_subprocess_exec(*args, **kwargs):
        command = [str(arg) for arg in args]
        prompt_path = _agy_prompt_file_path(command)
        captured["args"] = command
        captured["kwargs"] = kwargs
        captured["prompt_file_path"] = prompt_path
        captured["prompt_file_content_at_launch"] = prompt_path.read_text(encoding="utf-8")
        return process

    def fake_which(executable_name, path=None):
        return f"/usr/bin/{executable_name}"

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", fake_which)

    results = await tool.execute(
        {
            "prompt": "Review auth module",
            "cli_name": "agy",
            "role": "default",
            "absolute_file_paths": [],
            "images": [],
        }
    )

    payload = json.loads(results[0].text)
    metadata = payload["metadata"]
    command = metadata["command"]
    stub = _agy_prompt_stub(command)
    prompt_path = captured["prompt_file_path"]
    prompt_file_content = captured["prompt_file_content_at_launch"]
    system_prompt = tool._registry.get_client("agy").get_role("default").prompt_path.read_text(encoding="utf-8").strip()

    assert payload["content"] == "Agy response"
    assert command == captured["args"]
    assert command.count("-p") == 1
    assert command[-2:] == ["-p", stub]
    assert str(prompt_path) in stub
    assert prompt_path.is_absolute()
    assert "--model" in command
    assert command[command.index("--model") + 1] == "Gemini 3.1 Pro (High)"
    assert "--print-timeout" in command
    assert command[command.index("--print-timeout") + 1] == "30m"
    assert "--dangerously-skip-permissions" in command
    assert process.communicate_inputs == [b""]
    assert "Antigravity CLI agent (Gemini)" in prompt_file_content
    assert "=== USER REQUEST ===\nReview auth module" in prompt_file_content
    assert system_prompt in prompt_file_content
    assert not prompt_path.exists()
