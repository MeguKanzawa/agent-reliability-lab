"""PerturbationEngine: what each condition changes, and nothing else.

    condition   tools shown   tools enforced   retry budget   system prompt
    BASELINE    v1            v1               0              the same text in all three,
    STRESS      v2            v2               0              with v1 usage examples
    RECOVERY    v2            v2               1              (stale under v2)

BASELINE and STRESS differ only in the interface version. STRESS and RECOVERY differ only in
the retry budget. tests/test_perturb.py checks both.

mode="stale_schema" is an alternative: the model is shown v1 (an out-of-date client) while the
tools enforce v2. The runs use the default, mode="stale_docs", shown in the table above.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from arl.agents.prompts import build_system_prompt
from arl.agents.tools import Version
from arl.storage.schema import Condition

StressMode = Literal["stale_docs", "stale_schema"]


@dataclass(frozen=True)
class TrialSetup:
    """Everything a condition decides about one trial."""

    condition: Condition
    shown_version: Version
    enforced_version: Version
    retry_budget: int
    system_prompt: str


class PerturbationEngine:
    """Turns a condition into a TrialSetup.

    Args:
        mode: "stale_docs" (the default, used in the runs) or "stale_schema".
        recovery_retries: The retry budget under RECOVERY. The experiment uses 1.
    """

    def __init__(self, mode: StressMode = "stale_docs", recovery_retries: int = 1) -> None:
        if mode not in ("stale_docs", "stale_schema"):
            raise ValueError(f"Unknown stress mode {mode!r}")
        if recovery_retries < 0:
            raise ValueError("recovery_retries must be 0 or more")
        self.mode = mode
        self.recovery_retries = recovery_retries

    def apply(self, condition: Condition | str) -> TrialSetup:
        """The TrialSetup for `condition`: a Condition, or its value such as "stress"."""
        condition = Condition(condition)
        shown: Version
        enforced: Version
        if condition is Condition.BASELINE:
            shown, enforced = "v1", "v1"
        elif self.mode == "stale_docs":
            shown, enforced = "v2", "v2"
        else:
            shown, enforced = "v1", "v2"
        retries = self.recovery_retries if condition is Condition.RECOVERY else 0
        return TrialSetup(condition, shown, enforced, retries, build_system_prompt())
