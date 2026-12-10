"""What every domain pack must provide.

A domain pack is everything industry-specific: what can go wrong, what to do about it,
which tables the agent can query, and the runbooks it searches. The agent, tools,
retrieval and evals are shared, and only ever talk to a DomainPack. Adding banking
later means writing a new pack, not changing the agent.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DomainPack:
    name: str                 # e.g. "telecom"
    description: str          # one sentence, used in the agent's instructions and the UI
    entity: str               # what one case is about, e.g. "region"
    entities: dict[str, str]  # id -> display name, e.g. {"ON": "Ontario"}
    diagnoses: dict[str, str]  # diagnosis id -> what it means, in plain words
    actions: dict[str, str]    # action id -> what it does
    action_for: dict[str, str]  # diagnosis id -> the correct action for it
    schema_doc: str           # the tables the agent may query, one line each
    runbook_dir: Path         # folder of Markdown runbooks to search

    def __post_init__(self):
        """Catch mistakes in a pack as soon as it loads, not halfway through an eval."""
        if set(self.action_for) != set(self.diagnoses):
            raise ValueError(f"{self.name}: every diagnosis needs exactly one action")
        unknown = set(self.action_for.values()) - set(self.actions)
        if unknown:
            raise ValueError(f"{self.name}: action_for uses unknown actions {sorted(unknown)}")
        if not any(self.runbook_dir.glob("*.md")):
            raise ValueError(f"{self.name}: no runbooks found in {self.runbook_dir}")
