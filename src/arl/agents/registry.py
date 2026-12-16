"""ToolRegistry: checks each tool call against the enforced interface, then runs it.

A call is invalid when the tool does not exist, its arguments are not a JSON object, or they
fail the enforced Pydantic model (a stale parameter name, a wrong type, a value out of range,
an extra field). Invalid calls raise ToolValidationError; its feedback() is the structured
error the model receives in the RECOVERY condition.

A valid call runs a handler: in production, the arl.data.queries function for that tool, bound
to the clean DataFrame (query_handlers). A handler that raises LookupError means the ID does
not exist; that is a valid call, so the model gets a "not_found" result, not an error.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import ValidationError

from arl.agents.tools import TOOL_NAMES, Version, args_model, to_canonical, tool_specs
from arl.data import queries
from arl.models.base import ToolCall, ToolSpec

ErrorKind = Literal["unknown_tool", "invalid_arguments"]
Handler = Callable[..., Any]


class ToolValidationError(Exception):
    """A tool call that the enforced interface rejects."""

    def __init__(
        self,
        tool: str,
        kind: ErrorKind,
        problems: list[str],
        expected: dict[str, Any] | None = None,
        available: list[str] | None = None,
    ) -> None:
        self.tool = tool
        self.kind = kind
        self.problems = problems
        self.expected = expected or {}
        self.available = available or []
        super().__init__("; ".join(problems))

    def feedback(self) -> dict[str, Any]:
        """The structured error shown to the model in RECOVERY: what was wrong, and what the
        tool expects (the enforced JSON Schema of each argument)."""
        if self.kind == "unknown_tool":
            return {
                "error": "unknown_tool",
                "tool": self.tool,
                "problems": self.problems,
                "available_tools": self.available,
                "hint": "Call one of the available tools.",
            }
        return {
            "error": "invalid_arguments",
            "tool": self.tool,
            "problems": self.problems,
            "expected_arguments": self.expected,
            "hint": "Call the tool again with the expected arguments.",
        }


class ToolRegistry:
    """The tools one trial can use.

    Args:
        handlers: The function behind each tool, called with v1 argument names.
        shown: The interface version whose schemas the model is given (`specs`).
        enforced: The version calls are validated against. Defaults to `shown`; it differs
            only in the "stale schema" mode of arl.experiments.perturb.
    """

    def __init__(
        self,
        handlers: Mapping[str, Handler],
        shown: Version = "v1",
        enforced: Version | None = None,
    ) -> None:
        if missing := [name for name in TOOL_NAMES if name not in handlers]:
            raise ValueError(f"No handler for tools: {missing}")
        self.handlers = dict(handlers)
        self.shown: Version = shown
        self.enforced: Version = enforced or shown

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        """The tools as the model sees them."""
        return tool_specs(self.shown)

    def validate(self, call: ToolCall) -> dict[str, Any]:
        """Check `call` against the enforced interface and return its arguments under the v1
        names. Raises ToolValidationError."""
        if call.name not in TOOL_NAMES:
            raise ToolValidationError(
                call.name,
                "unknown_tool",
                [f"there is no tool named {call.name!r}"],
                available=list(TOOL_NAMES),
            )
        expected = {spec.name: spec for spec in tool_specs(self.enforced)}[call.name]
        expected_args = expected.parameters["properties"]
        if call.parse_error:
            raise ToolValidationError(
                call.name, "invalid_arguments", [call.parse_error], expected_args
            )
        try:
            args = args_model(call.name, self.enforced).model_validate(call.arguments)
        except ValidationError as err:
            raise ToolValidationError(
                call.name, "invalid_arguments", _problems(err), expected_args
            ) from err
        return to_canonical(call.name, self.enforced, args.model_dump())

    def execute(self, call: ToolCall) -> Any:
        """Validate `call` and run it. Returns the tool result, or {"error": "not_found", ...}
        when the ID does not exist. Raises ToolValidationError for an invalid call."""
        arguments = self.validate(call)
        try:
            return self.handlers[call.name](**arguments)
        except LookupError as err:
            return {"error": "not_found", "message": str(err)}


def _problems(err: ValidationError) -> list[str]:
    """Pydantic errors as short sentences a model can act on."""
    problems = []
    for e in err.errors():
        name = ".".join(str(part) for part in e["loc"])
        if e["type"] == "extra_forbidden":
            problems.append(f"unexpected argument {name!r}")
        elif e["type"] == "missing":
            problems.append(f"missing required argument {name!r}")
        else:
            problems.append(f"argument {name!r}: {e['msg']}")
    return problems


def query_handlers(df: pd.DataFrame) -> dict[str, Handler]:
    """The production handlers: the arl.data.queries functions, bound to the clean DataFrame."""
    return {name: partial(getattr(queries, name), df) for name in TOOL_NAMES}


def recorded_handlers(path: str | Path) -> dict[str, Handler]:
    """Handlers that replay recorded results, such as tests/fixtures/tool_results_sample.json.

    The file is a JSON list of {"tool", "args", "result"} records. A call with no recorded
    result raises LookupError, which the registry reports to the model as not found.
    """
    records = json.loads(Path(path).read_text())

    def handler_for(tool: str) -> Handler:
        def handler(**arguments: Any) -> Any:
            for record in records:
                if record["tool"] == tool and record["args"] == arguments:
                    return copy.deepcopy(record["result"])
            raise LookupError(f"no matching data for {tool}")  # never echo parameter names

        return handler

    return {name: handler_for(name) for name in TOOL_NAMES}
