# Wuxia Corpus Utilities

Configuration and preprocessing utilities for segmenting Chinese-English *wuxia*/*xianxia* novels into chapter-level inputs for parallel corpus construction.

## Data Availability

Raw, segmented, and aligned novel texts (`wuxia_corpus/data/`) are **not distributed** in this repository (excluded via `.gitignore`) because the underlying literary works and their professional translations are protected by copyright. Users wishing to run the preprocessing utilities must supply their own lawfully obtained source texts under `wuxia_corpus/data/<novel>/raw/`.

## Source Novels

| Key | Novel | Notes |
| --- | ----- | ----- |
| **AWE** | *A Will Eternal* (Er Gen) | Chinese–English web novel |
| **CONDOR** | *The Condor Trilogy* (Jin Yong) | 3 volumes (`condor_1`, `condor_2`, `condor_3`) |
| **GU** | *Reverend Insanity* (Gu Zhen Ren) | Chinese–English web novel |

## Project Structure

```text
wuxia_corpus/
├── config.yaml                  # Centralized relative paths and parameters
├── README.md
└── src/
    ├── __init__.py              # Package exports
    ├── preprocessing/
    │   └── chinese.py           # Chinese chapter segmentation CLI
    └── common/
        ├── config_loader.py     # YAML configuration loader
        ├── pdf_reader.py        # Generic PDF-to-text extractor CLI
        └── utils.py             # Shared logging, file-pairing, and text helpers
```

## Usage

### 1. Chinese Chapter Segmentation

Place source text files in `wuxia_corpus/data/<novel>/raw/` and run from either the repository root or `wuxia_corpus/`:

```bash
python wuxia_corpus/src/preprocessing/chinese.py --novela awe --input awe_ch.txt --outname segmented/chapter
python wuxia_corpus/src/preprocessing/chinese.py --novela condor --input chinese_condor_1.txt --outname segmented/Condor1
python wuxia_corpus/src/preprocessing/chinese.py --novela gu --input guzhenren_ch.txt --outname segmented/chapter
```

### 2. PDF Text Extraction

```bash
python wuxia_corpus/src/common/pdf_reader.py --input path/to/book.pdf --output path/to/output.txt
```

Optional `--ignore-pattern` arguments can be passed to filter recurring headers, footers, or page artifacts during extraction.
