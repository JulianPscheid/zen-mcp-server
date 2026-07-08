"""Antigravity CLI agent hooks."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

from clink.models import ResolvedCLIRole

from .base import AgentOutput, BaseCLIAgent, CLIAgentError

_PRINT_PROMPT_STUB = (
    "Follow the instructions in the file at {path}. " "That file contains your complete task; read it first."
)


class AgyAgent(BaseCLIAgent):
    """Antigravity CLI agent with prompt-file delivery through print mode."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._active_prompt_file_path: Path | None = None

    async def run(
        self,
        *,
        role: ResolvedCLIRole,
        prompt: str,
        system_prompt: str | None = None,
        files: Sequence[str],
        images: Sequence[str],
    ) -> AgentOutput:
        prompt_file_path = self._write_prompt_file(prompt)
        self._active_prompt_file_path = prompt_file_path
        try:
            return await super().run(
                role=role,
                prompt="",
                system_prompt=system_prompt,
                files=files,
                images=images,
            )
        finally:
            self._active_prompt_file_path = None
            try:
                prompt_file_path.unlink(missing_ok=True)
            except OSError:  # pragma: no cover - best effort cleanup
                pass

    def _build_command(self, *, role: ResolvedCLIRole, system_prompt: str | None) -> list[str]:
        command = super()._build_command(role=role, system_prompt=system_prompt)

        if self._active_prompt_file_path is None:
            raise CLIAgentError("Antigravity prompt file was not prepared before building the command")
        command.extend(["-p", _PRINT_PROMPT_STUB.format(path=str(self._active_prompt_file_path))])
        return command

    def _write_prompt_file(self, prompt: str) -> Path:
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="clink-agy-",
            suffix=".txt",
            delete=False,
        )
        path = Path(handle.name)
        try:
            with handle:
                handle.write(prompt)
        except Exception:
            try:
                path.unlink(missing_ok=True)
            except OSError:  # pragma: no cover - best effort cleanup
                pass
            raise
        return path
