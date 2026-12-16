from __future__ import annotations

from typing import Optional

import torch
from tqdm.auto import tqdm


def configure_tokenizer_languages(
    tokenizer,
    src_lang: Optional[str] = None,
    tgt_lang: Optional[str] = None,
) -> None:
    """Configure source and target language codes on multilingual tokenizers."""
    if src_lang and hasattr(tokenizer, "src_lang"):
        tokenizer.src_lang = src_lang
    if tgt_lang and hasattr(tokenizer, "tgt_lang"):
        tokenizer.tgt_lang = tgt_lang


def resolve_forced_bos_token_id(
    tokenizer,
    tgt_lang: Optional[str] = None,
) -> Optional[int]:
    """Resolve forced_bos_token_id for mBART-50 and M2M-100 style tokenizers."""
    if not tgt_lang:
        return None
    if hasattr(tokenizer, "lang_code_to_id") and tgt_lang in tokenizer.lang_code_to_id:
        return tokenizer.lang_code_to_id[tgt_lang]
    if hasattr(tokenizer, "get_lang_id"):
        try:
            return tokenizer.get_lang_id(tgt_lang)
        except (KeyError, ValueError):
            return None
    return None


def generate_text(
    model,
    tokenizer,
    texts,
    max_length: int = 128,
    num_beams: int = 4,
    batch_size: int = 8,
    src_lang: Optional[str] = None,
    tgt_lang: Optional[str] = None,
    forced_bos_token_id: Optional[int] = None,
    prefix: str = "",
):
    device = next(model.parameters()).device
    model.eval()
    configure_tokenizer_languages(tokenizer, src_lang=src_lang, tgt_lang=tgt_lang)

    if forced_bos_token_id is None and tgt_lang:
        forced_bos_token_id = resolve_forced_bos_token_id(tokenizer, tgt_lang)

    gen_kwargs = {
        "max_length": max_length,
        "num_beams": num_beams,
    }
    if forced_bos_token_id is not None:
        gen_kwargs["forced_bos_token_id"] = forced_bos_token_id

    preds = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Generating"):
        batch = [f"{prefix}{t}" for t in texts[i : i + batch_size]] if prefix else texts[i : i + batch_size]
        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        with torch.no_grad():
            generated_ids = model.generate(**encoded, **gen_kwargs)
        preds.extend(tokenizer.batch_decode(generated_ids, skip_special_tokens=True))
    return preds


def decode_ids_to_text(dataset, id_col: str):
    return [row[id_col] for row in dataset]


def compute_rougeL_f1(hyp_list, ref_list) -> float:
    if not hyp_list:
        return 0.0
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(ref_list, hyp_list)]
    return (sum(scores) / len(scores)) * 100.0


def compute_meteor(hyp_list, ref_list) -> float:
    if not hyp_list:
        return 0.0
    import nltk
    from nltk.translate.meteor_score import meteor_score

    for resource in ("corpora/wordnet", "corpora/wordnet.zip"):
        try:
            nltk.data.find(resource)
            break
        except LookupError:
            continue
    else:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)

    scores = [
        meteor_score([str(r).split()], str(h).split())
        for r, h in zip(ref_list, hyp_list)
    ]
    return (sum(scores) / len(scores)) * 100.0


def compute_bleu(hyp_list, ref_list) -> float:
    if not hyp_list:
        return 0.0
    import sacrebleu

    return sacrebleu.corpus_bleu(hyp_list, [ref_list]).score


def compute_chrf(hyp_list, ref_list) -> float:
    if not hyp_list:
        return 0.0
    import sacrebleu

    return sacrebleu.corpus_chrf(hyp_list, [ref_list]).score


def compute_ter(hyp_list, ref_list) -> float:
    if not hyp_list:
        return 0.0
    import sacrebleu

    return sacrebleu.corpus_ter(hyp_list, [ref_list]).score


def compute_bertscore(
    hyp_list,
    ref_list,
    lang: str = "en",
    rescale_with_baseline: bool = False,
) -> float:
    """Compute unified English BERTScore F1 (0-100 scale) across all models."""
    if not hyp_list:
        return 0.0
    from bert_score import score as calc_bertscore

    _, _, f1 = calc_bertscore(
        hyp_list,
        ref_list,
        lang=lang,
        rescale_with_baseline=rescale_with_baseline,
        verbose=False,
    )
    return float(f1.mean()) * 100.0


_comet_models = {}


def get_comet_model(model_name: str = "Unbabel/wmt22-comet-da"):
    if model_name not in _comet_models:
        from comet import download_model, load_from_checkpoint

        ckpt_path = download_model(model_name)
        model = load_from_checkpoint(ckpt_path)
        model.eval()
        _comet_models[model_name] = model
    return _comet_models[model_name]


def compute_comet(
    src_list: list[str],
    hyp_list: list[str],
    ref_list: list[str],
    model_name: str = "Unbabel/wmt22-comet-da",
    batch_size: int = 8,
) -> float:
    """Compute COMET (0-100 scale) using real source text, MT hypothesis, and reference."""
    if not hyp_list:
        return 0.0
    model = get_comet_model(model_name)
    data = [
        {"src": s, "mt": h, "ref": r}
        for s, h, r in zip(src_list, hyp_list, ref_list)
    ]
    output = model.predict(
        data,
        batch_size=batch_size,
        gpus=1 if torch.cuda.is_available() else 0,
    )
    system_score = getattr(output, "system_score", None)
    if system_score is None:
        seg_scores = output[0] if isinstance(output, tuple) else output
        system_score = sum(seg_scores) / len(seg_scores) if seg_scores else 0.0
    return float(system_score) * 100.0


def compute_all_metrics(
    src_list,
    hyp_list,
    ref_list,
    bertscore_lang: str = "en",
    bertscore_rescale: bool = False,
    comet_model_name: str = "Unbabel/wmt22-comet-da",
    comet_batch_size: int = 8,
    include_bertscore: bool = True,
    include_comet: bool = True,
):
    metrics = {
        "bleu": compute_bleu(hyp_list, ref_list),
        "chrf2": compute_chrf(hyp_list, ref_list),
        "ter": compute_ter(hyp_list, ref_list),
        "rougeL_f1": compute_rougeL_f1(hyp_list, ref_list),
        "meteor": compute_meteor(hyp_list, ref_list),
    }
    if include_bertscore:
        metrics["bertscore"] = compute_bertscore(
            hyp_list,
            ref_list,
            lang=bertscore_lang,
            rescale_with_baseline=bertscore_rescale,
        )
    if include_comet:
        metrics["comet"] = compute_comet(
            src_list,
            hyp_list,
            ref_list,
            model_name=comet_model_name,
            batch_size=comet_batch_size,
        )
    return metrics
