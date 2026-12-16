from .config import MarianMTConfig
from .registry import get_config

_defaults = get_config("marianmt")

config = MarianMTConfig(
    dataset_dir=_defaults["dataset_dir"],
    output_dir=_defaults["output_dir"],
    model_ckpt=_defaults["model_ckpt"],
)
