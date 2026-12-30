"""Plain-words description -> agent spec YAML.

The model fills the spec's fields and lists what it had to assume; the YAML is written by code and must
pass `load_spec` (retried with the validation error otherwise). The person checks it before reviewing.
"""

from __future__ import annotations

import yaml

from preflight.render import spec_dict
from preflight.facts import is_fact
from preflight.schemas import AgentSpec, SpecError, load_spec

HEADER = "# Drafted from your description. Check it before reviewing.\n"


def describe_to_yaml(backend, text: str, max_attempts: int = 3) -> str:
    """YAML for the described agent, with one '# assumed: …' line per assumption. Raises SpecError."""
    if not text.strip():
        raise SpecError("Describe the agent first: what it is for, who uses it, and what it can do.")
    errors: list[str] = []
    for _ in range(max_attempts):
        drafted = backend.spec_from_description(text, errors)
        body = yaml.safe_dump(spec_dict(drafted.spec), sort_keys=False, allow_unicode=True,
                              width=100)
        notes = "".join(f"# assumed: {' '.join(a.split())}\n" for a in drafted.assumptions)
        try:
            spec = AgentSpec.model_validate(drafted.spec.model_dump())
            guesses = [p for p in dict.fromkeys(drafted.guessed) if is_fact(p, spec)]
        except ValueError:                      # load_spec below reports the error back to the model
            guesses = []
        notes += "".join(f"# guessed: {p}\n" for p in guesses)
        out = HEADER + notes + body
        try:
            load_spec(out)
        except SpecError as e:
            errors = [str(e)]
            continue
        return out
    raise SpecError(f"Could not draft a valid spec from the description: {errors[0]}")
