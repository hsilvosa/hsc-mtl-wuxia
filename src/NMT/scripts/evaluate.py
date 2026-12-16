import argparse
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[2]))

from NMT.configs.config import (
    M2M100Config,
    MarianMTConfig,
    MBartConfig,
    MT5Config,
)
from NMT.configs.registry import DEFAULT_DATASET_NAME, MODEL_DIR_NAMES, OUTPUTS_DIR
from NMT.utils.data import select_fraction
from NMT.utils.generation import (
    compute_all_metrics,
    configure_tokenizer_languages,
    generate_text,
    resolve_forced_bos_token_id,
)
from NMT.utils.reproducibility import set_seed

MODEL_CONFIGS = {
    "marianmt": MarianMTConfig,
    "m2m100": M2M100Config,
    "mbart": MBartConfig,
    "mt5": MT5Config,
}


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_dataset_dir() -> Path:
    return Path(
        os.environ.get(
            "WUXIA_DATASET_DIR",
            get_project_root() / "processed_data" / DEFAULT_DATASET_NAME,
        )
    )


def find_best_or_latest_checkpoint(model_dir: Path) -> Path:
    """Prefer `best/` saved by train.py, then root checkpoint, then latest `checkpoint-*`."""
    best_dir = model_dir / "best"
    if best_dir.is_dir() and any(best_dir.iterdir()):
        return best_dir
    if (model_dir / "config.json").is_file():
        return model_dir
    candidates = sorted(
        (p for p in model_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if not candidates:
        raise FileNotFoundError(f"No best/ or checkpoint-* found in {model_dir}")
    return candidates[-1]


TRANSLATE_DIR = get_project_root() / "src" / "NMT" / "evaluation" / "translate"


def main():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned Seq2Seq NMT model.")
    parser.add_argument("model", choices=MODEL_CONFIGS.keys(), help="Model name")
    parser.add_argument("--dataset-dir", default=str(default_dataset_dir()))
    parser.add_argument("--out-file", default=None, help="Filename saved in src/NMT/evaluation/translate/")
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--num-sentences", type=int, default=None, help="Limit evaluation to first N sentences")
    parser.add_argument("--checkpoint", default=None, help="Explicit checkpoint path (default: best/ or latest)")
    parser.add_argument("--bertscore-rescale", action="store_true", help="Enable BERTScore baseline rescaling (default: False)")
    args = parser.parse_args()

    cfg_cls = MODEL_CONFIGS[args.model]
    model_dir_name = MODEL_DIR_NAMES[args.model]
    model_dir = OUTPUTS_DIR / model_dir_name
    checkpoint_dir = Path(args.checkpoint) if args.checkpoint else find_best_or_latest_checkpoint(model_dir)

    cfg = cfg_cls(
        dataset_dir=Path(args.dataset_dir),
        output_dir=model_dir,
        model_ckpt=str(checkpoint_dir),
    )

    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from datasets import load_from_disk

    dataset = load_from_disk(str(cfg.dataset_dir))
    test_ds = select_fraction(dataset["test"], args.fraction, cfg.seed)

    # Preserve raw Chinese source texts (without instruction prefix) for COMET and logging.
    src_texts = [str(x[cfg.src_col]) for x in test_ds]
    ref_texts = [str(x[cfg.tgt_col]) for x in test_ds]
    if args.num_sentences is not None:
        src_texts = src_texts[: args.num_sentences]
        ref_texts = ref_texts[: args.num_sentences]

    tokenizer = AutoTokenizer.from_pretrained(str(cfg.model_ckpt))
    src_lang = getattr(cfg, "src_lang", None)
    tgt_lang = getattr(cfg, "tgt_lang", None)
    configure_tokenizer_languages(tokenizer, src_lang=src_lang, tgt_lang=tgt_lang)
    forced_bos = resolve_forced_bos_token_id(tokenizer, tgt_lang)

    model = AutoModelForSeq2SeqLM.from_pretrained(str(cfg.model_ckpt))
    model.to(device)
    model.eval()

    prefix = (
        cfg.translation_prefix
        if getattr(cfg, "use_instruction_prefix", False)
        else ""
    )

    preds = generate_text(
        model,
        tokenizer,
        src_texts,
        max_length=args.max_length,
        num_beams=args.num_beams,
        batch_size=args.batch_size,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        forced_bos_token_id=forced_bos,
        prefix=prefix,
    )

    metrics = compute_all_metrics(
        src_texts,
        preds,
        ref_texts,
        bertscore_lang="en",
        bertscore_rescale=args.bertscore_rescale,
    )
    print("Metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    default_name = args.out_file if args.out_file else f"{args.model}_eval.txt"
    out_path = TRANSLATE_DIR / default_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("Metrics:\n")
        for name, value in metrics.items():
            f.write(f"  {name}: {value:.4f}\n")
        f.write("\n")
        for src, ref, hyp in zip(src_texts, ref_texts, preds):
            f.write(f"SRC: {src}\nREF: {ref}\nHYP: {hyp}\n\n")
    print(f"Results saved to {out_path}")
    return metrics


if __name__ == "__main__":
    main()
