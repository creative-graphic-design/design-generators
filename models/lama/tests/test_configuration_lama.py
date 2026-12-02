import pytest
from lama import LamaConfig


def test_config_round_trip(tmp_path):
    config = LamaConfig(ngf=16, n_downsampling=2, n_blocks=4, modulo=16)
    config.save_pretrained(tmp_path)
    loaded = LamaConfig.from_pretrained(tmp_path, local_files_only=True)
    assert (loaded.ngf, loaded.n_downsampling, loaded.n_blocks, loaded.modulo) == (
        16,
        2,
        4,
        16,
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"ngf": 0}, "positive"),
        ({"n_downsampling": 0}, "positive"),
        ({"n_blocks": -1}, "positive"),
    ],
)
def test_config_rejects_invalid_dimensions(kwargs, message):
    with pytest.raises(ValueError, match=message):
        LamaConfig(**kwargs)
