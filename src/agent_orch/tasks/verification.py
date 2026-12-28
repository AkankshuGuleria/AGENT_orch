"""Fixed, non-executing validators for explicitly selected repository evidence."""

import subprocess
import sys
from enum import StrEnum

from agent_orch.indexing.discovery import DiscoveredFile
from agent_orch.models import VerificationResultStatus


class Check(StrEnum):
    PYTHON = "python-syntax"
    JSON = "json-syntax"


# The checked content is only stdin. Isolated mode prevents imports from the checkout.
_VALIDATOR = """
import json, sys, warnings
warnings.simplefilter("ignore")
source = sys.stdin.buffer.read().decode("utf-8")
try:
    if sys.argv[1] == "python-syntax":
        compile(source, "<input>", "exec")
    else:
        json.loads(source, parse_constant=lambda x: int(x))
except (SyntaxError, json.JSONDecodeError) as error:
    print(error.lineno or 1)
    sys.exit(10)
except ValueError:
    sys.exit(10)
"""


def observe(check: Check, source: DiscoveredFile) -> tuple[VerificationResultStatus, str]:
    expected = {Check.PYTHON: "python", Check.JSON: "json"}[check]
    if source.language != expected:
        return "skipped", "File language does not match the selected check."
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", _VALIDATOR, check.value],
            input=source.content.encode("utf-8"),
            capture_output=True,
            timeout=10,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "inconclusive", "Validator timed out."
    except OSError:
        return "unavailable", "Could not launch the local interpreter."
    if result.returncode == 0:
        return "passed", "Syntax check passed."
    if result.returncode == 10:
        line = result.stdout.strip()
        if line.isdigit() and len(line) < 10:
            return "failed", f"Syntax error on line {int(line)}."
        return "failed", "Invalid syntax."
    return "inconclusive", f"Validator exited unexpectedly ({result.returncode})."
