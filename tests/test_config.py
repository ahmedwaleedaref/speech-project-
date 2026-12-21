from pathlib import Path

import pytest

from asrx.config import Config, apply_override, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_attribute_access_and_nesting():
    cfg = Config({"a": {"b": {"c": 1}}, "xs": [{"y": 2}]})
    assert cfg.a.b.c == 1
    assert cfg.xs[0].y == 2
    with pytest.raises(AttributeError):
        _ = cfg.missing


def test_to_dict_is_plain_and_independent():
    cfg = Config({"a": {"b": [1, 2]}})
    plain = cfg.to_dict()
    assert type(plain["a"]) is dict
    plain["a"]["b"].append(3)
    assert cfg.a.b == [1, 2]


def test_override_parses_yaml_types_and_creates_keys():
    data = {"train": {"learning_rate": 1e-5}}
    apply_override(data, "train.learning_rate=3e-5")
    apply_override(data, "new.flag=true")
    apply_override(data, "ablate.batch=[1, 16]")
    assert data["train"]["learning_rate"] == pytest.approx(3e-5)
    assert data["new"]["flag"] is True
    assert data["ablate"]["batch"] == [1, 16]


def test_override_rejects_malformed():
    with pytest.raises(ValueError):
        apply_override({}, "no_equals_sign")
    with pytest.raises(ValueError):
        apply_override({"a": 1}, "a.b=2")


@pytest.mark.parametrize("name", ["en_ami.yaml", "ar_sada.yaml"])
def test_shipped_configs_load(name):
    cfg = load_config(CONFIG_DIR / name, overrides=["decoding.strategy=beam"])
    assert cfg.decoding.strategy == "beam"
    assert cfg.cut_merge.max_dur == 30.0
    assert cfg.train.per_device_train_batch_size * cfg.train.gradient_accumulation_steps == 16
    assert cfg.config_path.endswith(name)
