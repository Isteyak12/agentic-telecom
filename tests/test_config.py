from agentic_telecom.config import ROOT, settings


def test_root_is_project_folder():
    assert (ROOT / "pyproject.toml").exists()


def test_defaults():
    assert settings.domain == "telecom"
    assert settings.data_dir.name == "data"


def test_model_names_look_right():
    assert settings.chat_model.startswith("command-")
    assert settings.embed_model.startswith("embed-")
    assert settings.rerank_model.startswith("rerank-")
