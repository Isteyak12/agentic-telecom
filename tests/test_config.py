from agentic_telecom.config import ROOT, settings


def test_root_is_project_folder():
    assert (ROOT / "pyproject.toml").exists()


def test_defaults():
    assert settings.domain == "telecom"
    assert settings.data_dir.name == "data"


def test_api_key_is_never_printed():
    from dataclasses import replace
    s = replace(settings, cohere_api_key="secret-test-key-123")
    assert "secret-test-key-123" not in repr(s) and "secret-test-key-123" not in str(s)
    assert s.live
    s = replace(settings, backboard_api_key="secret-test-key-456")
    assert "secret-test-key-456" not in repr(s) and "secret-test-key-456" not in str(s)


def test_model_names_look_right():
    assert settings.chat_model.startswith("command-")
    assert settings.embed_model.startswith("embed-")
    assert settings.rerank_model.startswith("rerank-")
