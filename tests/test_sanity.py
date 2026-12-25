from modules.m01.sanity_test import get_env_specs, write_artifact


def test_env_specs_has_python_313():
    specs = get_env_specs()
    assert str(specs["python"]).startswith("3.13")
    assert int(specs["cpu_count"]) >= 1


def test_write_artifact(tmp_path):
    target = tmp_path / "artifact.txt"
    saved = write_artifact(target, "ok")
    assert saved.exists()
    assert saved.read_text(encoding="utf-8") == "ok"
