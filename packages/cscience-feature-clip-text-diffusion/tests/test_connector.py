from importlib.metadata import entry_points
from unittest.mock import Mock

import pytest
import torch
from cscience.features.clip_text_diffusion import (
    ClipTextDiffusionConfig as Config,
)
from cscience.features.clip_text_diffusion import (
    ClipTextDiffusionConnector as Connector,
)
from cscience.features.clip_text_diffusion import (
    ClipTextDiffusionConversionProvider,
    DecodeOptions,
    EmbeddingSpace,
)
from cscience.features.clip_text_diffusion.encoder import device_for


def test_discovery():
    (entry,) = entry_points(group="cscience.features", name="clip_text_diffusion")
    registry = Mock()
    entry.load()(registry)
    registry.register.assert_called_once_with(
        "clip_text_diffusion", ClipTextDiffusionConversionProvider
    )
    assert set(Connector.get_service_info().operations) == {"decode", "decode_batch"}


def test_single_batch_and_namespace_isolation(tiny):
    config = Config.load_defaults(namespace="small")
    one = Connector(config)
    other = Connector(Config.load_defaults(namespace="other"))
    assert one.feature is Connector(config).feature
    assert one.feature is not other.feature
    assert one.get_feature_info().device == "cpu"
    options = DecodeOptions(initial_text="a", steps=1, candidates=6)
    x, y = tiny.encode(tiny.tokenizer(["b", "c"])).tolist()
    first = one.decode(x, options=options)
    second = other.decode(y, options=options)
    assert first.text != second.text
    batch = one.decode_batch({31: x, 4: y}, options=options)
    assert list(batch) == [4, 31]
    assert batch == {31: first, 4: second}
    assert other.decode_batch([x, y], options=options) == {0: first, 1: second}
    with torch.inference_mode():
        assert one.decode(x, options=options) == first
    config.force_device = True
    with pytest.raises(ValueError, match="namespace|Namespace"):
        Connector(config)
    with pytest.raises(ValueError, match="reserved"):
        Connector(Config.load_defaults(namespace="core"))


@pytest.mark.parametrize(
    "value",
    [[], [1.0], [0.0] * 3, [float("inf"), 0.0, 0.0], [float("nan"), 0.0, 0.0], [True, 0.0, 0.0]],
)
def test_invalid_inputs(tiny, value):
    with pytest.raises((TypeError, ValueError)):
        Connector().decode(value)


def test_invalid_options_and_metadata(tiny):
    with pytest.raises(ValueError, match="space"):
        Connector().decode([1.0, 2.0, 3.0], space=EmbeddingSpace("other", "openai"))
    with pytest.raises(ValueError):
        Connector().decode_batch({})
    with pytest.raises(TypeError):
        Connector().decode_batch({"x": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        DecodeOptions(initial_text="a", initial_token_ids=(1,))
    with pytest.raises(ValueError):
        Config.load_defaults(overrides={"pretrained": "other"})


def test_device_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert device_for(Config.load_defaults()) == torch.device("cpu")
    with pytest.raises(RuntimeError, match="unavailable"):
        device_for(Config.load_defaults(overrides={"force_device": True}))
