import re
from dataclasses import replace

import pytest

from agentic_telecom import domains


def test_telecom_is_available_and_loads():
    assert "telecom" in domains.available()
    pack = domains.load("telecom")
    assert pack.entity == "region"
    assert set(pack.entities) == {"ON", "QC", "BC", "AB"}


def test_default_domain_comes_from_settings():
    assert domains.load().name == "telecom"


def test_unknown_domain_gives_a_clear_error():
    with pytest.raises(ValueError, match="Available: .*telecom"):
        domains.load("banking")


def test_every_runbook_has_an_id_and_sections():
    """Retrieval splits runbooks on '## ' headings and cites them by their RB id."""
    pack = domains.load("telecom")
    for f in pack.runbook_dir.glob("*.md"):
        text = f.read_text(encoding="utf-8")
        assert re.match(r"# .+\(RB-\d\d\)", text), f"{f.name}: title needs an (RB-xx) id"
        assert "\n## " in text, f"{f.name}: needs at least one '## ' section"


def test_pack_rejects_a_diagnosis_without_an_action():
    pack = domains.load("telecom")
    with pytest.raises(ValueError, match="every diagnosis needs exactly one action"):
        replace(pack, diagnoses={**pack.diagnoses, "new_problem": "something new"})
