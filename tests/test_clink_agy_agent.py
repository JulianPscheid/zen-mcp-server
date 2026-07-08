import asyncio
import shutil
from pathlib import Path

import pytest

from clink.agents import create_agent
from clink.agents.agy import AgyAgent
from clink.agents.base import CLIAgentError
from clink.models import ResolvedCLIClient, ResolvedCLIRole

_AGY_STUB_PREFIX = "Follow the instructions in the file at "
_AGY_STUB_SUFFIX = ". That file contains your complete task; read it first."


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
def agy_agent():
    prompt_path = Path("systemprompts/clink/default.txt").resolve()
    role = ResolvedCLIRole(name="default", prompt_path=prompt_path, role_args=[])
    client = ResolvedCLIClient(
        name="agy",
        executable=["agy"],
        internal_args=[],
        config_args=[
            "--model",
            "Gemini 3.1 Pro (High)",
            "--dangerously-skip-permissions",
            "--print-timeout",
            "30m",
        ],
        env={},
        timeout_seconds=30,
        parser="agy_text",
        runner="agy",
        roles={"default": role},
        output_to_file=None,
        working_dir=None,
    )
    return AgyAgent(client), role


def _success_process(text: str = "42") -> DummyProcess:
    return DummyProcess(stdout=f"{text}\n".encode())


def _prompt_stub(command: list[str]) -> str:
    idx = command.index("-p")
    return command[idx + 1]


def _prompt_file_path(command: list[str]) -> Path:
    stub = _prompt_stub(command)
    assert stub.startswith(_AGY_STUB_PREFIX)
    assert stub.endswith(_AGY_STUB_SUFFIX)
    return Path(stub[len(_AGY_STUB_PREFIX) : -len(_AGY_STUB_SUFFIX)])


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
async def test_when_run_should_write_prompt_file_and_pass_stub_print_arg(monkeypatch, agy_agent):
    agent, role = agy_agent

    result, captured = await _run_agent_with_process(monkeypatch, agent, role, _success_process())

    command = captured["args"]
    prompt_path = captured["prompt_file_path"]
    stub = _prompt_stub(command)
    assert command.count("-p") == 1
    assert command[-2:] == ["-p", stub]
    assert str(prompt_path) in stub
    assert prompt_path.is_absolute()
    assert captured["prompt_file_content_at_launch"] == "Respond with 42"
    assert result.parsed.content == "42"
    assert not prompt_path.exists()


def test_when_agent_registered_should_create_agy_agent(agy_agent):
    agent, _ = agy_agent

    assert isinstance(create_agent(agent.client), AgyAgent)


@pytest.mark.asyncio
async def test_when_system_prompt_present_should_not_add_rules_style_flags(monkeypatch, agy_agent):
    agent, role = agy_agent
    system_prompt = "System prompt\nSecond line with --flag-like text"

    _, captured = await _run_agent_with_process(
        monkeypatch,
        agent,
        role,
        _success_process(),
        system_prompt=system_prompt,
    )

    command = captured["args"]
    assert "--rules" not in command
    assert "--append-system-prompt" not in command
    assert command.count("-p") == 1
    assert command[-2] == "-p"


@pytest.mark.asyncio
async def test_when_running_should_not_pipe_prompt_on_stdin(monkeypatch, agy_agent):
    agent, role = agy_agent
    process = _success_process()

    await _run_agent_with_process(monkeypatch, agent, role, process, prompt="Sensitive prompt")

    assert process.communicate_inputs == [b""]


@pytest.mark.asyncio
async def test_when_success_or_failure_should_cleanup_prompt_file(monkeypatch, agy_agent):
    agent, role = agy_agent
    result, captured = await _run_agent_with_process(monkeypatch, agent, role, _success_process())

    assert result.parsed.content == "42"
    assert not captured["prompt_file_path"].exists()

    failure_process = DummyProcess(stdout=b"error text", returncode=1)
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
async def test_when_parse_failure_should_cleanup_prompt_file(monkeypatch, agy_agent):
    agent, role = agy_agent
    process = DummyProcess(stdout=b"   ")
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
async def test_when_launch_failure_should_cleanup_prompt_file(monkeypatch, agy_agent):
    agent, role = agy_agent
    captured: dict[str, object] = {}

    async def fake_create_subprocess_exec(*args, **kwargs):
        command = [str(arg) for arg in args]
        prompt_path = _prompt_file_path(command)
        captured["prompt_file_path"] = prompt_path
        assert prompt_path.exists()
        raise FileNotFoundError("agy")

    def fake_which(executable_name, path=None):
        return f"/usr/bin/{executable_name}"

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", fake_which)

    with pytest.raises(CLIAgentError):
        await agent.run(role=role, prompt="Respond with 42", system_prompt="System prompt", files=[], images=[])

    assert not captured["prompt_file_path"].exists()


@pytest.mark.asyncio
async def test_when_timeout_should_cleanup_prompt_file(monkeypatch, agy_agent):
    agent, role = agy_agent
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
async def test_when_command_built_should_preserve_flag_order_and_make_print_prompt_final(monkeypatch):
    prompt_path = Path("systemprompts/clink/default.txt").resolve()
    role = ResolvedCLIRole(name="default", prompt_path=prompt_path, role_args=["--mode", "plan"])
    client = ResolvedCLIClient(
        name="agy",
        executable=["agy"],
        pre_subcommand_args=["--pre", "pre-value"],
        internal_args=[],
        config_args=[
            "--model",
            "Gemini 3.1 Pro (High)",
            "--dangerously-skip-permissions",
            "--print-timeout",
            "30m",
        ],
        env={},
        timeout_seconds=30,
        parser="agy_text",
        runner="agy",
        roles={"default": role},
        output_to_file=None,
        working_dir=None,
    )
    agent = AgyAgent(client)

    _, captured = await _run_agent_with_process(monkeypatch, agent, role, _success_process())

    stub = _prompt_stub(captured["args"])
    assert captured["args"] == [
        "/usr/bin/agy",
        "--pre",
        "pre-value",
        "--model",
        "Gemini 3.1 Pro (High)",
        "--dangerously-skip-permissions",
        "--print-timeout",
        "30m",
        "--mode",
        "plan",
        "-p",
        stub,
    ]
    assert captured["args"].count("-p") == 1
