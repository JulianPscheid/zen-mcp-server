import asyncio
import json
import shutil
from pathlib import Path

import pytest

from clink.agents import create_agent
from clink.agents.base import CLIAgentError
from clink.agents.grok import GrokAgent
from clink.models import ResolvedCLIClient, ResolvedCLIRole


class DummyProcess:
    def __init__(
        self,
        *,
        stdout: bytes = b"",
        stderr: bytes = b"",
        returncode: int = 0,
        should_timeout: bool = False,
    ):
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self.should_timeout = should_timeout
        self.killed = False
        self.communicate_inputs: list[bytes | None] = []

    async def communicate(self, input_data=None):
        self.communicate_inputs.append(input_data)
        if self.should_timeout and not self.killed:
            await asyncio.sleep(10)
        return self._stdout, self._stderr

    def kill(self):
        self.killed = True


@pytest.fixture()
def grok_agent():
    prompt_path = Path("systemprompts/clink/default.txt").resolve()
    role = ResolvedCLIRole(name="default", prompt_path=prompt_path, role_args=[])
    client = ResolvedCLIClient(
        name="grok",
        executable=["grok"],
        internal_args=["--output-format", "json"],
        config_args=["--permission-mode", "acceptEdits"],
        env={},
        timeout_seconds=30,
        parser="grok_json",
        runner="grok",
        roles={"default": role},
        output_to_file=None,
        working_dir=None,
    )
    return GrokAgent(client), role


def _success_process(text: str = "42") -> DummyProcess:
    return DummyProcess(stdout=json.dumps({"text": text}).encode())


def _prompt_file_path(command: list[str]) -> Path:
    idx = command.index("--prompt-file")
    return Path(command[idx + 1])


async def _run_agent_with_process(
    monkeypatch,
    agent,
    role,
    process,
    *,
    prompt: str = "Respond with 42",
    system_prompt: str = "System prompt",
    captured: dict[str, object] | None = None,
):
    captured = captured if captured is not None else {}

    async def fake_create_subprocess_exec(*args, **kwargs):
        command = [str(arg) for arg in args]
        prompt_path = _prompt_file_path(command)
        captured["args"] = command
        captured["kwargs"] = kwargs
        captured["prompt_file_path"] = prompt_path
        captured["prompt_file_content_at_launch"] = prompt_path.read_text(encoding="utf-8")
        return process

    def fake_which(executable_name, path=None):
        return f"/usr/bin/{executable_name}"

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", fake_which)

    result = await agent.run(
        role=role,
        prompt=prompt,
        system_prompt=system_prompt,
        files=[],
        images=[],
    )
    return result, captured


@pytest.mark.asyncio
async def test_when_run_should_write_prompt_file_and_pass_prompt_file_arg(monkeypatch, grok_agent):
    agent, role = grok_agent

    result, captured = await _run_agent_with_process(monkeypatch, agent, role, _success_process())

    command = captured["args"]
    prompt_path = captured["prompt_file_path"]
    assert "--prompt-file" in command
    assert captured["prompt_file_content_at_launch"] == "Respond with 42"
    assert result.parsed.content == "42"
    assert not prompt_path.exists()


def test_when_agent_registered_should_create_grok_agent(grok_agent):
    agent, _ = grok_agent

    assert isinstance(create_agent(agent.client), GrokAgent)


@pytest.mark.asyncio
async def test_when_system_prompt_present_should_pass_rules_as_single_argv(monkeypatch, grok_agent):
    agent, role = grok_agent
    system_prompt = "System prompt\nSecond line with --flag-like text"

    _, captured = await _run_agent_with_process(
        monkeypatch,
        agent,
        role,
        _success_process(),
        system_prompt=system_prompt,
    )

    command = captured["args"]
    assert command.count("--rules") == 1
    idx = command.index("--rules")
    assert command[idx + 1] == system_prompt


@pytest.mark.asyncio
async def test_when_running_should_not_pipe_prompt_on_stdin(monkeypatch, grok_agent):
    agent, role = grok_agent
    process = _success_process()

    await _run_agent_with_process(monkeypatch, agent, role, process, prompt="Sensitive prompt")

    assert process.communicate_inputs == [b""]


@pytest.mark.asyncio
async def test_when_success_or_failure_should_cleanup_prompt_file(monkeypatch, grok_agent):
    agent, role = grok_agent
    result, captured = await _run_agent_with_process(monkeypatch, agent, role, _success_process())

    assert result.parsed.content == "42"
    assert not captured["prompt_file_path"].exists()

    failure_process = DummyProcess(stdout=json.dumps({"text": "error text"}).encode(), returncode=1)
    failure_captured: dict[str, object] = {}
    with pytest.raises(CLIAgentError):
        await _run_agent_with_process(
            monkeypatch,
            agent,
            role,
            failure_process,
            captured=failure_captured,
        )

    assert not failure_captured["prompt_file_path"].exists()


@pytest.mark.asyncio
async def test_when_parse_failure_should_cleanup_prompt_file(monkeypatch, grok_agent):
    agent, role = grok_agent
    process = DummyProcess(stdout=b"not json")
    captured: dict[str, object] = {}

    async def fake_create_subprocess_exec(*args, **kwargs):
        command = [str(arg) for arg in args]
        prompt_path = _prompt_file_path(command)
        captured["prompt_file_path"] = prompt_path
        return process

    def fake_which(executable_name, path=None):
        return f"/usr/bin/{executable_name}"

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", fake_which)

    with pytest.raises(CLIAgentError):
        await agent.run(role=role, prompt="Respond with 42", system_prompt="System prompt", files=[], images=[])

    assert not captured["prompt_file_path"].exists()


@pytest.mark.asyncio
async def test_when_launch_failure_should_cleanup_prompt_file(monkeypatch, grok_agent):
    agent, role = grok_agent
    captured: dict[str, object] = {}

    async def fake_create_subprocess_exec(*args, **kwargs):
        command = [str(arg) for arg in args]
        prompt_path = _prompt_file_path(command)
        captured["prompt_file_path"] = prompt_path
        assert prompt_path.exists()
        raise FileNotFoundError("grok")

    def fake_which(executable_name, path=None):
        return f"/usr/bin/{executable_name}"

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", fake_which)

    with pytest.raises(CLIAgentError):
        await agent.run(role=role, prompt="Respond with 42", system_prompt="System prompt", files=[], images=[])

    assert not captured["prompt_file_path"].exists()


@pytest.mark.asyncio
async def test_when_timeout_should_cleanup_prompt_file(monkeypatch, grok_agent):
    agent, role = grok_agent
    agent.client.timeout_seconds = 1
    process = DummyProcess(should_timeout=True)
    captured: dict[str, object] = {}

    async def fake_create_subprocess_exec(*args, **kwargs):
        command = [str(arg) for arg in args]
        prompt_path = _prompt_file_path(command)
        captured["prompt_file_path"] = prompt_path
        return process

    def fake_which(executable_name, path=None):
        return f"/usr/bin/{executable_name}"

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", fake_which)

    with pytest.raises(CLIAgentError):
        await agent.run(role=role, prompt="Respond with 42", system_prompt="System prompt", files=[], images=[])

    assert process.killed is True
    assert not captured["prompt_file_path"].exists()


@pytest.mark.asyncio
async def test_when_command_built_should_preserve_flag_order(monkeypatch):
    prompt_path = Path("systemprompts/clink/default.txt").resolve()
    role = ResolvedCLIRole(name="default", prompt_path=prompt_path, role_args=["--role-flag", "role-value"])
    client = ResolvedCLIClient(
        name="grok",
        executable=["grok"],
        pre_subcommand_args=["--pre", "pre-value"],
        internal_args=["--output-format", "json"],
        config_args=["--permission-mode", "acceptEdits"],
        env={},
        timeout_seconds=30,
        parser="grok_json",
        runner="grok",
        roles={"default": role},
        output_to_file=None,
        working_dir=None,
    )
    agent = GrokAgent(client)

    _, captured = await _run_agent_with_process(monkeypatch, agent, role, _success_process())

    prompt_file = str(captured["prompt_file_path"])
    assert captured["args"] == [
        "/usr/bin/grok",
        "--pre",
        "pre-value",
        "--output-format",
        "json",
        "--permission-mode",
        "acceptEdits",
        "--role-flag",
        "role-value",
        "--rules",
        "System prompt",
        "--prompt-file",
        prompt_file,
    ]
