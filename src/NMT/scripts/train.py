import argparse
import inspect
import os
import sys
from pathlib import Path

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

sys.path.append(str(Path(__file__).resolve().parents[2]))

from NMT.configs.config import (
    M2M100Config,
    MarianMTConfig,
    MBartConfig,
    MT5Config,
)
from NMT.configs.registry import DEFAULT_DATASET_NAME, MODEL_DIR_NAMES, OUTPUTS_DIR
from NMT.utils.constants import LABEL_PAD_TOKEN_ID
from NMT.utils.data import select_fraction
from NMT.utils.generation import (
    configure_tokenizer_languages,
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


def load_dataset(cfg):
    from datasets import load_from_disk

    dataset = load_from_disk(str(cfg.dataset_dir))
    return dataset["train"], dataset["validation"], dataset["test"]


def preprocess_function(examples, tokenizer, cfg):
    inputs = [str(x) for x in examples[cfg.src_col]]
    targets = [str(x) for x in examples[cfg.tgt_col]]

    configure_tokenizer_languages(
        tokenizer,
        src_lang=getattr(cfg, "src_lang", None),
        tgt_lang=getattr(cfg, "tgt_lang", None),
    )

    # Dynamic padding (padding=False) lets DataCollatorForSeq2Seq pad labels with -100.
    model_inputs = tokenizer(
        inputs,
        max_length=cfg.max_source_length,
        truncation=True,
        padding=False,
    )

    try:
        labels = tokenizer(
            text_target=targets,
            max_length=cfg.max_target_length,
            truncation=True,
            padding=False,
        )
    except TypeError:
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                targets,
                max_length=cfg.max_target_length,
                truncation=True,
                padding=False,
            )

    pad_id = tokenizer.pad_token_id
    if pad_id is not None:
        model_inputs["labels"] = [
            [LABEL_PAD_TOKEN_ID if tok == pad_id else tok for tok in seq]
            for seq in labels["input_ids"]
        ]
    else:
        model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def train(args):
    cfg_cls = MODEL_CONFIGS[args.model]
    model_dir_name = MODEL_DIR_NAMES[args.model]
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else OUTPUTS_DIR / model_dir_name
    )

    cfg = cfg_cls(
        dataset_dir=Path(args.dataset_dir),
        output_dir=output_dir,
        model_ckpt=args.model_ckpt or cfg_cls.__dataclass_fields__["model_ckpt"].default,
        fraction=args.fraction,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_ds, val_ds, _ = load_dataset(cfg)
    train_ds = select_fraction(train_ds, cfg.fraction, cfg.seed)

    tokenizer = AutoTokenizer.from_pretrained(str(cfg.model_ckpt))
    configure_tokenizer_languages(
        tokenizer,
        src_lang=getattr(cfg, "src_lang", None),
        tgt_lang=getattr(cfg, "tgt_lang", None),
    )

    if getattr(cfg, "use_instruction_prefix", False) and getattr(cfg, "translation_prefix", ""):
        prefix = cfg.translation_prefix

        def add_prefix(example):
            example[cfg.src_col] = prefix + str(example[cfg.src_col])
            return example

        train_ds = train_ds.map(add_prefix)
        val_ds = val_ds.map(add_prefix)

    remove_cols = list(train_ds.column_names) if hasattr(train_ds, "column_names") else None
    train_tok = train_ds.map(
        lambda ex: preprocess_function(ex, tokenizer, cfg),
        batched=True,
        remove_columns=remove_cols,
    )
    val_tok = val_ds.map(
        lambda ex: preprocess_function(ex, tokenizer, cfg),
        batched=True,
        remove_columns=remove_cols,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(str(cfg.model_ckpt))
    forced_bos = resolve_forced_bos_token_id(tokenizer, getattr(cfg, "tgt_lang", None))
    if forced_bos is not None:
        model.config.forced_bos_token_id = forced_bos
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.forced_bos_token_id = forced_bos
    model.to(device)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=LABEL_PAD_TOKEN_ID,
    )

    training_kwargs = {
        "output_dir": str(cfg.output_dir),
        "num_train_epochs": cfg.epochs,
        "per_device_train_batch_size": cfg.batch_size,
        "per_device_eval_batch_size": cfg.batch_size,
        "learning_rate": cfg.learning_rate,
        "weight_decay": cfg.weight_decay,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "predict_with_generate": True,
        "fp16": (device == "cuda" and args.model != "mt5"),
        "push_to_hub": False,
        "logging_steps": 100,
        "seed": cfg.seed,
    }
    ta_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    if "eval_strategy" in ta_params:
        training_kwargs["eval_strategy"] = "epoch"
    else:
        training_kwargs["evaluation_strategy"] = "epoch"

    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_tok,
        "eval_dataset": val_tok,
        "data_collator": data_collator,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    }
    trainer_params = inspect.signature(Seq2SeqTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    print("Starting training...")
    trainer.train()

    best_dir = cfg.output_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    print(f"Best model saved to {best_dir}")
    return best_dir


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a Seq2Seq NMT model.")
    parser.add_argument("model", choices=MODEL_CONFIGS.keys(), help="Model name")
    parser.add_argument("--dataset-dir", default=str(default_dataset_dir()))
    parser.add_argument("--output-dir", default=None, help="Output directory (default: models/{model_dir})")
    parser.add_argument("--model-ckpt", default=None)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
