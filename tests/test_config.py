from agentic_telecom.config import ROOT, settings


def test_root_is_project_folder():
    assert (ROOT / "pyproject.toml").exists()


def test_defaults():
    assert settings.domain == "telecom"
    assert settings.data_dir.name == "data"
