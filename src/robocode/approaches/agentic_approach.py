"""An approach that uses an LLM coding agent to generate approach code."""

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from robocode.approaches.agentic_base import GeneratedProgramApproach

logger = logging.getLogger(__name__)

# The first message of a continued session. It gives no evaluation result: the
# held-out evaluation suite must not reach the agent.
CONTINUE_PROMPT = (
    "Your previous session on this task has ended, and you now get a new budget "
    "of ${budget:.2f} to continue it. Continue from where you stopped: improve "
    "approach.py further, test each change, and commit each improvement. Your "
    "files, notes, and git history are still in the working directory. The "
    "environment server was restarted, so open new environment instances; "
    "env_client.py and env_spaces.json are up to date."
)


class AgenticApproach(GeneratedProgramApproach):
    """Generalized planning: one agent run writes one program for all seeds.

    ``train()`` runs the coding agent once (bounded by the dollar budget) and
    loads the resulting ``GeneratedApproach``; the runner then rolls that single
    frozen policy out over every eval seed at no further LLM cost. The reusable
    sandbox and prompt machinery lives in :class:`GeneratedProgramApproach`.

    With ``continue_from`` (the output directory of an earlier run), ``train()``
    copies that run's sandbox, with its git history and agent session, and
    continues the same agent conversation with a new budget of
    ``max_budget_usd``. The earlier run stays unchanged. ``continue_note`` (text)
    or ``continue_note_file`` (a file, for example in experiments/continue_notes)
    adds guidance to the first message of the continuation; ``results.json``
    records it.
    """

    def __init__(
        self,
        *args: Any,
        continue_from: str | None = None,
        continue_note: str | None = None,
        continue_note_file: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._continue_from = Path(continue_from) if continue_from else None
        self.continued_from: dict[str, Any] | None = None
        if self._continue_from is not None and self._load_dir is not None:
            raise ValueError("Use continue_from or load_dir, not both")
        if continue_note and continue_note_file:
            raise ValueError("Use continue_note or continue_note_file, not both")
        self._continue_note: str | None = None
        self._continue_note_source: str | None = None
        if continue_note_file:
            self._continue_note = (
                Path(continue_note_file).read_text(encoding="utf-8").strip()
            )
            self._continue_note_source = str(continue_note_file)
        elif continue_note:
            self._continue_note = str(continue_note).strip()
        if self._continue_note and self._continue_from is None:
            raise ValueError("continue_note needs continue_from")

    def train(self) -> None:
        if self._load_dir is not None:
            self._sandbox_dir = self._load_dir / "sandbox"
            self._load_first_policy()
            return

        sandbox_dir = self._output_dir / "sandbox"
        self._sandbox_dir = sandbox_dir
        prompt, system_prompt, init_files = self._build_agentic_prompts()
        resume = False
        if self._continue_from is not None:
            prompt = self._prepare_continuation(sandbox_dir)
            resume = True
        sandbox_dir.mkdir(parents=True, exist_ok=True)

        result = self._run_sandbox(
            sandbox_dir=sandbox_dir,
            prompt=prompt,
            system_prompt=system_prompt,
            max_budget_usd=self._max_budget_usd,
            init_files=init_files,
            resume_previous_session=resume,
        )

        self.total_cost_usd = result.total_cost_usd
        self.generation_metrics = result.generation_metrics

        if len(self.policy_files) > 1:
            # The sandbox reports success for the first policy file only; with
            # several policies, any written file is evaluated and a missing one is
            # recorded as missing by the evaluation.
            if result.error:
                logger.info(
                    "Agent stopped (%s); evaluating its policy files.", result.error
                )
            self._load_first_policy()
            return
        if result.success and result.output_file is not None:
            if result.error:
                logger.info(
                    "Agent stopped early (%s) but committed an approach; "
                    "evaluating it.",
                    result.error,
                )
            self._load_generated(result.output_file)
        else:
            raise RuntimeError(f"Agent failed to generate an approach: {result.error}")

    def _load_first_policy(self) -> None:
        """Load the first policy file that exists in the sandbox and loads.

        With several policy files, a file that does not load (for example one that
        fails the strict import check) is skipped here: the evaluation scores it 0
        and the other files normally. With one policy file, its load error is raised.
        """
        available = self.available_policy_files()
        if not available:
            raise FileNotFoundError(
                f"No policy file ({', '.join(self.policy_files)}) in {self._sandbox_dir}"
            )
        missing = sorted(set(self.policy_files) - set(available))
        if missing:
            logger.warning("Missing policy files: %s", ", ".join(missing))
        if len(self.policy_files) == 1:
            self.select_policy(available[0])
            return
        for name in available:
            try:
                self.select_policy(name)
                return
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception("Policy file %s does not load; it scores 0", name)
        logger.error("No policy file of %s loads", self._sandbox_dir)

    def _prepare_continuation(self, sandbox_dir: Path) -> str:
        """Copy the earlier sandbox here; return the first message to the agent."""
        assert self._continue_from is not None
        source = self._continue_from / "sandbox"
        if not any((source / name).exists() for name in self.policy_files):
            raise FileNotFoundError(f"No policy file to continue from in {source}")
        if not any((source / ".agent_sessions").glob("**/*.jsonl")):
            raise FileNotFoundError(
                f"No stored agent session in {source / '.agent_sessions'}"
            )
        if sandbox_dir.exists() and any(sandbox_dir.iterdir()):
            raise FileExistsError(f"{sandbox_dir} is not empty")
        if sandbox_dir.exists():
            sandbox_dir.rmdir()
        shutil.copytree(source, sandbox_dir, symlinks=True)
        previous: dict[str, Any] = {"run_dir": str(self._continue_from.resolve())}
        results_path = self._continue_from / "results.json"
        if results_path.exists():
            results = json.loads(results_path.read_text(encoding="utf-8"))
            previous["agent_cost_usd"] = results.get("agent_cost_usd")
            previous["continued_from"] = results.get("continued_from")
        message = CONTINUE_PROMPT.format(budget=self._max_budget_usd)
        if self._continue_note:
            message = f"{message}\n\n{self._continue_note}"
            previous["note"] = self._continue_note
            if self._continue_note_source:
                previous["note_file"] = self._continue_note_source
        self.continued_from = previous
        logger.info("Continuing the agent session of %s", self._continue_from)
        return message
