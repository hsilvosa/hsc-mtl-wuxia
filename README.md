# TFG-UDC Hugo Silvosa Cuervo

**Enfoques de traducción automática con modelos de lenguaje en obras *wuxia***  
Machine Translation Approaches with Language Models in Wuxia Literature

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
![Academic-TFG](https://img.shields.io/badge/Degree-Data_Science_and_Engineering-darkred.svg)
[![Hugging Face Collection](https://img.shields.io/badge/Hugging_Face-Collection-yellow.svg)](https://huggingface.co/collections/hsilvosa/mt-wuxia-tfg-6ab635874bea45d9a5d89135)
[![Live Demo](https://img.shields.io/badge/Hugging_Face-Live_Demo-orange.svg)](https://huggingface.co/spaces/hsilvosa/wuxia-zh-en-translator)

This repository ([`hsilvosa/hsc-mtl-wuxia`](https://github.com/hsilvosa/hsc-mtl-wuxia)) contains the core codebase, configurations, and thesis documentation for the Bachelor's Thesis (**Trabajo de Fin de Grado - TFG**) titled *"Enfoques de traducción automática con modelos de lenguaje en obras wuxia"* (Facultade de Informática, Universidade da Coruña, June 2026).

The objective of this research is to study Machine Translation approaches—comparing **Neural Machine Translation (NMT)** architectures and **Large Language Models (LLMs)**—applied to the culturally rich and domain-specific literary genre of *wuxia* and *xianxia* (Chinese martial arts and cultivation fantasy) translated into English.

---

## Table of Contents
- [TFG-UDC Hugo Silvosa Cuervo](#tfg-udc-hugo-silvosa-cuervo)
  - [Table of Contents](#table-of-contents)
  - [Thesis Documentation](#thesis-documentation)
  - [Abstract](#abstract)
    - [\[EN\]](#en)
    - [\[ES\]](#es)
    - [\[ZH\]](#zh)
  - [Pretrained Models & Demo (Hugging Face)](#pretrained-models--demo-hugging-face)
  - [Headline Quantitative Results](#headline-quantitative-results)
    - [NMT Models (Base vs. Fine-tuned)](#nmt-models-base-vs-fine-tuned)
    - [Open-Weight LLMs (Base vs. QLoRA, Zero-Shot Best Prompt)](#open-weight-llms-base-vs-qlora-zero-shot-best-prompt)
  - [Project Overview & Methodology](#project-overview--methodology)
  - [Corpus Scope & Data Availability](#corpus-scope--data-availability)
  - [Repository Structure](#repository-structure)
  - [Tracked Implementation Modules](#tracked-implementation-modules)
    - [1. Corpus Utilities & Chinese Segmentation (`wuxia_corpus/`)](#1-corpus-utilities--chinese-segmentation-wuxia_corpus)
    - [2. Neural Machine Translation Pipeline (`src/NMT/`)](#2-neural-machine-translation-pipeline-srcnmt)
    - [3. LLM Prompt Templates (`src/LLM/prompts.json`)](#3-llm-prompt-templates-srcllmpromptsjson)
  - [Installation & Requirements](#installation--requirements)
  - [Usage Examples](#usage-examples)
  - [Acknowledgments](#acknowledgments)

---

## Thesis Documentation

- **Full Thesis (Memoria TFG):** [`docs/memoria-TFG-Hugo Silvosa Cuervo.pdf`](docs/memoria-TFG-Hugo%20Silvosa%20Cuervo.pdf)
- **Defense Presentation (Slides):** [`docs/TFG-defensa-HSilvosa.pdf`](docs/TFG-defensa-HSilvosa.pdf)

---

## Abstract

### [EN]
Translating Chinese web literature of the *wuxia* and *xianxia* genres into English can be a complex task due to its heavy idiomatic and cultural load. In this work, we contrast the effectiveness of neural machine translation (NMT) systems against large language models (LLMs) using an ad hoc, domain-specific parallel corpus. To adapt the models to this domain, we trained the NMT models through conventional fine-tuning. Meanwhile, for the LLMs, we experimented with various techniques, such as prompt engineering and in-context learning, culminating in their fine-tuning using QLoRA. Upon evaluation, we observed that while NMT leads in lexical overlap metrics, LLMs achieve comparable semantic equivalence. This analysis is complemented by a comparison with commercial systems and a qualitative evaluation that briefly reviews the main issues encountered in the translations. Thus, the results demonstrate that, compared to the rigidity and contextual limitations of NMT, domain-adapted LLMs manage to prioritize narrative pacing and cultural context, performing in a manner much closer to that of a professional human translator when dealing with highly complex texts.

### [ES]
Traducir literatura web china de los géneros *wuxia* y *xianxia* al inglés puede resultar una tarea compleja debido a su fuerte carga idiomática y cultural. En este trabajo contrastamos la eficacia de los sistemas de traducción automática neuronal (NMT, por sus siglas en inglés) frente a los grandes modelos de lenguaje (LLM, por sus siglas en inglés) mediante el uso de un corpus paralelo ad hoc específico al dominio. Para adaptar los modelos a este dominio, entrenamos los modelos NMT mediante ajuste fino convencional. Por su parte, en los LLMs se experimentó con diferentes técnicas, como la ingeniería de instrucciones y el aprendizaje en contexto, hasta culminar en su ajuste con QLoRA. Tras la evaluación, observamos que, si bien la NMT lidera en métricas de solapamiento léxico, los LLM logran una equivalencia semántica comparable. Este análisis se complementa con una comparativa con sistemas comerciales y una evaluación cualitativa en la que, brevemente, se revisan las principales problemáticas encontradas en las traducciones. De esta manera, los resultados demuestran que, frente a la rigidez y las limitaciones contextuales de la NMT, los LLM ajustados al dominio logran priorizar el ritmo narrativo y el contexto cultural, actuando de una manera mucho más cercana a la de un traductor humano profesional en textos de dominios muy específicos.

### [ZH]
由于包含丰富的习语和文化内涵，将“武侠”（*wuxia*）和“仙侠”（*xianxia*）题材的中国网络文学翻译为英文是一项复杂的任务。在本文中，我们使用针对该领域特制的平行语料库，对比了神经机器翻译（NMT）系统与大型语言模型（LLM）的有效性。为了使模型适应此领域，我们使用常规微调（conventional fine-tuning）对NMT模型进行了训练。而在LLM方面，我们实验了多种技术，包括提示工程（prompt engineering）和上下文学习（in-context learning），最终使用QLoRA对其进行了微调。评估结果显示，尽管NMT在词汇重叠度指标上保持领先，但LLM能够达到与之相当的语义对等。此外，我们还将分析结果与商业系统进行了对比，并进行了定性评估，简要回顾了翻译中遇到的主要问题。结果表明，与NMT的僵硬和上下文局限相比，经过领域适应的LLM能够更好地兼顾叙事节奏和文化语境，在处理高度专业领域的文本时，其表现更接近于专业的人类译者。

---

## Pretrained Models & Demo (Hugging Face)

All domain-adapted checkpoints and the interactive translator demo are hosted on Hugging Face:

- **Hugging Face Collection:** [`hsilvosa/mt-wuxia-tfg`](https://huggingface.co/collections/hsilvosa/mt-wuxia-tfg-6ab635874bea45d9a5d89135)
- **Interactive Demo Space:** [`hsilvosa/wuxia-zh-en-translator`](https://huggingface.co/spaces/hsilvosa/wuxia-zh-en-translator)

| Family | Model | Adaptation | Hugging Face Repository |
| :--- | :--- | :--- | :--- |
| **LLM** | Llama 3.3 70B Instruct | QLoRA (4-bit NF4) | [`hsilvosa/hsc-wuxia-llama-3.3-70b`](https://huggingface.co/hsilvosa/hsc-wuxia-llama-3.3-70b) |
| **LLM** | Gemma 3 27B IT | QLoRA (4-bit NF4) | [`hsilvosa/hsc-wuxia-gemma-3-27b`](https://huggingface.co/hsilvosa/hsc-wuxia-gemma-3-27b) |
| **LLM** | Qwen 3 30B A3B Instruct | QLoRA (4-bit NF4) | [`hsilvosa/hsc-wuxia-qwen-3-30b-a3b`](https://huggingface.co/hsilvosa/hsc-wuxia-qwen-3-30b-a3b) |
| **LLM** | GLM-4 32B | QLoRA (4-bit NF4) | [`hsilvosa/hsc-wuxia-glm-4-32b`](https://huggingface.co/hsilvosa/hsc-wuxia-glm-4-32b) |
| **NMT** | mBART-large-50 (680M) | Full Fine-Tuning | [`hsilvosa/hsc-wuxia-mbart-large-50`](https://huggingface.co/hsilvosa/hsc-wuxia-mbart-large-50) |
| **NMT** | M2M-100 (418M) | Full Fine-Tuning | [`hsilvosa/hsc-wuxia-m2m100-418m`](https://huggingface.co/hsilvosa/hsc-wuxia-m2m100-418m) |
| **NMT** | MarianMT (`opus-mt-zh-en`, 78M) | Full Fine-Tuning | [`hsilvosa/hsc-wuxia-marianmt-zh-en`](https://huggingface.co/hsilvosa/hsc-wuxia-marianmt-zh-en) |
| **NMT** | MarianMT (`opus-mt-zh-en`, ONNX) | INT8 ONNX Export | [`hsilvosa/hsc-wuxia-marianmt-zh-en-onnx`](https://huggingface.co/hsilvosa/hsc-wuxia-marianmt-zh-en-onnx) |
| **NMT** | mT5-small (300M) | Full Fine-Tuning | [`hsilvosa/hsc-wuxia-mt5-small`](https://huggingface.co/hsilvosa/hsc-wuxia-mt5-small) |

---

## Headline Quantitative Results

Evaluated on the 1,000-sequence test set reported in Chapters 8 and Appendix A of [`memoria-TFG-Hugo Silvosa Cuervo.pdf`](docs/memoria-TFG-Hugo%20Silvosa%20Cuervo.pdf) (Tables 8.1 & 8.2).

### NMT Models (Base vs. Fine-tuned)

| Model | State | SacreBLEU | chrF | ROUGE-L | METEOR | COMET |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| mT5-small | Base | 0 | 1.25 | 0 | 0 | 0 |
| **mT5-small** | **Fine-tuned** | **16.98** | **39.41** | **46.33** | **43.93** | **68.92** |
| M2M-100 (418M) | Base | 5.10 | 25.19 | 27.27 | 24.16 | 56.17 |
| **M2M-100 (418M)** | **Fine-tuned** | **33.09** | **53.24** | **60.07** | **59.03** | **78.52** |
| MarianMT (Opus-MT zh-en) | Base | 5.12 | 23.56 | 27.80 | 23.71 | 59.06 |
| **MarianMT (Opus-MT zh-en)** | **Fine-tuned** | **28.39** | **50.02** | **57.40** | **56.55** | **77.57** |
| mBART-large-50 | Base | 6.33 | 26.73 | 29.26 | 25.79 | 60.86 |
| **mBART-large-50** | **Fine-tuned** | **37.73** | **56.22** | **62.45** | **61.91** | **79.96** |

### Open-Weight LLMs (Base vs. QLoRA, Zero-Shot Best Prompt)

| Model | State | Prompt | SacreBLEU | chrF | ROUGE-L | METEOR | COMET |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Gemma 3 27B | Base | BASE | 10.64 | 36.46 | 40.29 | 39.41 | 71.50 |
| **Gemma 3 27B** | **QLoRA** | **LIT** | **26.72** | **49.17** | **55.57** | **55.51** | **79.22** |
| Llama 3.3 70B | Base | BASE | 9.50 | 30.20 | 30.78 | 30.02 | 62.52 |
| **Llama 3.3 70B** | **QLoRA** | **LIT** | **27.47** | **49.41** | **55.91** | **55.72** | **79.17** |
| Qwen 3 30B A3B | Base | MT | 10.20 | 34.07 | 34.73 | 33.54 | 66.59 |
| **Qwen 3 30B A3B** | **QLoRA** | **LIT** | **25.41** | **47.62** | **54.92** | **54.26** | **78.69** |
| GLM-4 32B | Base | BASE | 9.57 | 36.27 | 39.47 | 38.97 | 72.49 |
| **GLM-4 32B** | **QLoRA** | **ACAD** | **24.20** | **47.02** | **54.01** | **53.89** | **78.52** |

---

## Project Overview & Methodology

Wuxia and xianxia literature presents steep challenges for machine translation due to culturally bound idioms (*chengyu*), martial arts and cultivation terminology, naming conventions, sect hierarchies, and metaphysical world-building concepts.

This project investigates domain adaptation across encoder-decoder NMT models and decoder-only LLMs (prompt engineering, in-context learning, and 4-bit NF4 QLoRA fine-tuning) on Chinese-to-English *wuxia* literary text, alongside comparisons with commercial API models and human / LLM-as-a-Judge qualitative evaluation.

---

## Corpus Scope & Data Availability

The research draws from three *wuxia*/*xianxia* works:
* **AWE**: *A Will Eternal* (Er Gen)
* **CONDOR**: *The Condor Trilogy* (Jin Yong — 3 volumes)
* **GU**: *Reverend Insanity* (Gu Zhen Ren)

> **Data & Artifact Availability Notice:**  
> Raw and aligned novel corpora (`wuxia_corpus/data/`, `processed_data/`), local model checkpoints (`models/`), and intermediate evaluation outputs (`results/`) are excluded from this Git repository via `.gitignore` due to literary copyright restrictions on the underlying works and repository size constraints. Pretrained checkpoints are available on Hugging Face (see links above). Users running the corpus or training scripts locally must supply their own lawfully obtained source texts and local dataset splits.

---

## Repository Structure

```text
CORPUS/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── memoria-TFG-Hugo Silvosa Cuervo.pdf   # Full thesis document (TFG)
│   └── TFG-defensa-HSilvosa.pdf              # Defense presentation slides
├── wuxia_corpus/
│   ├── README.md
│   ├── config.yaml
│   └── src/
│       ├── __init__.py
│       ├── common/
│       │   ├── config_loader.py   # YAML configuration loader
│       │   ├── pdf_reader.py      # Configurable PDF text extraction utility
│       │   └── utils.py           # Shared filesystem & text utilities
│       └── preprocessing/
│           └── chinese.py         # Chinese chapter segmentation
└── src/
    ├── __init__.py
    ├── LLM/
    │   └── prompts.json           # Translation prompt templates (BASE–ACAD)
    └── NMT/
        ├── configs/               # Per-model NMT configuration classes & registry
        │   ├── __init__.py
        │   ├── config.py
        │   ├── m2m100.py
        │   ├── marianmt.py
        │   ├── mbart.py
        │   ├── mt5.py
        │   └── registry.py
        ├── scripts/               # Unified NMT training, evaluation & translation CLIs
        │   ├── train.py
        │   ├── evaluate.py
        │   └── translate.py
        └── utils/                 # Data subsetting, generation, metrics & seeding
            ├── __init__.py
            ├── constants.py
            ├── data.py
            ├── generation.py
            └── reproducibility.py
```

---

## Tracked Implementation Modules

### 1. Corpus Utilities & Chinese Segmentation (`wuxia_corpus/`)

Provides YAML configuration loading (`wuxia_corpus/src/common/config_loader.py`), configurable PDF extraction (`wuxia_corpus/src/common/pdf_reader.py`), shared text utilities (`wuxia_corpus/src/common/utils.py`), and Chinese chapter segmentation (`wuxia_corpus/src/preprocessing/chinese.py`). See [wuxia_corpus/README.md](wuxia_corpus/README.md) for module-specific details.

### 2. Neural Machine Translation Pipeline (`src/NMT/`)

Integrates unified training, evaluation, and translation scripts for the four seq2seq NMT backbones evaluated in the thesis:

| Model Key | Base Checkpoint | Description |
| :--- | :--- | :--- |
| `marianmt` | `Helsinki-NLP/opus-mt-zh-en` | Helsinki-NLP Chinese-to-English bilingual NMT (78M) |
| `m2m100` | `facebook/m2m100_418M` | Meta multilingual NMT (418M) |
| `mbart` | `facebook/mbart-large-50-many-to-many-mmt` | Meta multilingual denoising NMT (680M) |
| `mt5` | `google/mt5-small` | Google multilingual text-to-text encoder-decoder (300M) |

### 3. LLM Prompt Templates (`src/LLM/prompts.json`)

Stores the five structured prompt templates (`BASE`, `FANT`, `LIT`, `MT`, `ACAD`) spanning baseline direct translation, modern fantasy adaptation, literary translation, strict NMT-style fidelity, and formal culturally aware translation, along with the transversal pinyin romanization instruction described in Chapter 7.

---

## Installation & Requirements

Create a Python 3.9+ virtual environment and install dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

> **Note on PyTorch / CUDA:** `requirements.txt` pins `torch==2.8.0` and `torchvision==0.23.0` without hardware-specific wheel suffixes for cross-platform portability. If running on a CUDA-enabled GPU or HPC cluster, install the matching CUDA build of PyTorch from the official PyTorch index before running `pip install -r requirements.txt`.

Key dependencies include `torch`, `transformers`, `datasets`, `sentence-transformers`, `peft`, `bitsandbytes`, `sacrebleu`, `rouge_score`, `nltk`, `bert-score`, `unbabel-comet`, `jieba`, `pandas`, `numpy`, and `PyYAML`.

---

## Usage Examples

Run commands from the repository root after placing your local datasets under `processed_data/` (or passing `--dataset-dir`):

```bash
# 1. Segment Chinese chapters (requires locally placed raw texts under wuxia_corpus/data/)
python wuxia_corpus/src/preprocessing/chinese.py --novela awe --input awe_ch.txt --outname segmented/chapter

# 2. Fine-tune an NMT model (marianmt | m2m100 | mbart | mt5)
python src/NMT/scripts/train.py m2m100 --dataset-dir processed_data/<your_dataset> --fraction 0.1 --epochs 3

# 3. Evaluate a fine-tuned NMT checkpoint on the test split (SacreBLEU, chrF, ROUGE-L, METEOR, BERTScore, COMET)
python src/NMT/scripts/evaluate.py m2m100 --dataset-dir processed_data/<your_dataset>

# 4. Generate translations from a fine-tuned NMT checkpoint
python src/NMT/scripts/translate.py m2m100 --dataset-dir processed_data/<your_dataset> --out-file m2m100.txt
```

---

## Acknowledgments

This research project was made possible through the access granted by the Galician Supercomputing Center (CESGA) to its supercomputing infrastructure. The supercomputer FinisTerrae III and its permanent data storage system have been funded by the NextGeneration EU 2021 Recovery, Transformation and Resilience Plan, ICT2021-006904, and also from the Pluriregional Operational Programme of Spain 2014-2020 of the European Regional Development Fund (ERDF), ICTS-2019-02-CESGA-3, and from the State Programme for the Promotion of Scientific and Technical Research of Excellence of the State Plan for Scientific and Technical Research and Innovation 2013-2016 State subprogramme for scientific and technical infrastructures and equipment of ERDF, CESG15-DE-3114.
