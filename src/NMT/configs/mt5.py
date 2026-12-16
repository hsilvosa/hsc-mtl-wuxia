from .config import MT5Config
from .registry import get_config

_defaults = get_config("mt5")

config = MT5Config(
    dataset_dir=_defaults["dataset_dir"],
    output_dir=_defaults["output_dir"],
    model_ckpt=_defaults["model_ckpt"],
    use_instruction_prefix=True,
    translation_prefix="translate Chinese to English: ",
)
