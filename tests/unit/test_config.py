from pathlib import Path

import pytest

from mrp.config import ConfigError, Settings


def test_defaults() -> None:
    s = Settings.from_env({})
    assert s.mode == "demo"
    assert s.db_path == Path("data/demo.db")
    assert s.ollama_url == "http://localhost:11434"
    assert s.bind == "127.0.0.1"
    assert s.port == 8000
    assert s.demo_speed == 0.5
    assert s.sample_interval == 0.5


def test_real_mode_uses_its_own_database() -> None:
    s = Settings.from_env({"MRP_MODE": "real"})
    assert s.mode == "real"
    assert s.db_path == Path("data/real.db")


def test_data_dir_and_db_override() -> None:
    assert Settings.from_env({"MRP_DATA_DIR": "/tmp/x"}).db_path == Path("/tmp/x/demo.db")
    assert Settings.from_env({"MRP_DB": "/tmp/custom.db"}).db_path == Path("/tmp/custom.db")


def test_trailing_slash_removed_from_ollama_url() -> None:
    s = Settings.from_env({"MRP_OLLAMA_URL": "http://host:11434/"})
    assert s.ollama_url == "http://host:11434"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MRP_MODE", "production"),
        ("MRP_PORT", "abc"),
        ("MRP_PORT", "0"),
        ("MRP_DEMO_SPEED", "-1"),
        ("MRP_SAMPLE_INTERVAL", "0"),
    ],
)
def test_invalid_values_are_rejected(name: str, value: str) -> None:
    with pytest.raises(ConfigError, match=name):
        Settings.from_env({name: value})


def test_demo_speed_zero_is_allowed() -> None:
    assert Settings.from_env({"MRP_DEMO_SPEED": "0"}).demo_speed == 0.0
