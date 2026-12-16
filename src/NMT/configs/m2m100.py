from .config import M2M100Config
from .registry import get_config

_defaults = get_config("m2m100")

config = M2M100Config(
    dataset_dir=_defaults["dataset_dir"],
    output_dir=_defaults["output_dir"],
    model_ckpt=_defaults["model_ckpt"],
)
