# AI-assisted educational accessibility and learner analysis

Research software developed in the context of the MIT LEAP Group UROP. The project explores vision-language models for accessible educational materials and statistical analysis of learner interactions. This code-only portfolio snapshot excludes original research data, course materials and generated results.

## Project structure

| File | Purpose |
| --- | --- |
| `transcribe_boardnotes.py` | Render PDF pages, generate Markdown transcriptions and alt text with Ollama, cache rendered pages and record inference timings. |
| `analyze_images.py` | Generate technical descriptions and accessible alt text for standalone figures. |
| `analyze_learner_data.py` | Pair pre/post assessments, compare learning conditions, summarize responses and surveys, and produce plots and exploratory statistics. |
| `detect_errors.py` | Flag potential LaTeX and notation errors in generated transcriptions. |
| `dashboard/` | Flask interface for transcript-grounded mathematical claim evaluation. |
| `data/` | Local input directories; contents are ignored by Git. |

## Setup

Use Python 3.10 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install and start Ollama separately for the AI workflows. Choose an available vision-capable chat model for image processing and a text-capable model for the dashboard. See [local input requirements](data/README.md).

## Run

```bash
# Learner analysis (requires authorized JSON exports)
python analyze_learner_data.py

# List available model aliases
python transcribe_boardnotes.py --list-models

# Transcribe five PDF pages and generate alt text
python transcribe_boardnotes.py --model gemma --max-pages 5

# Analyze standalone figures
python analyze_images.py --model gemma --max-images 5

# Transcription-only mode and offline error review
python transcribe_boardnotes.py --model gemma --transcription-only --max-pages 5
python detect_errors.py --input outputs/vision/gemma_transcription_only/transcriptions

# Launch the evaluation dashboard
python dashboard/app.py --judge gemma4:e2b
```

Open http://127.0.0.1:5050 for the dashboard. Each script with CLI options supports `--help`. Outputs are written under `outputs/` and excluded from Git.

## Design and limitations

The board-note pipeline renders PDF pages, supplies a LaTeX formatting reference to a vision-language model, and saves structured transcription and alt-text outputs by model. Existing completed pages can be skipped; `--force` regenerates them. JSON schemas constrain output structure, not factual accuracy.

The dashboard compares generated mathematical claims with lecture captions using a separate model. Its score is supported / (supported + contradicted), excluding unverifiable claims. This measures transcript agreement, not ground-truth image transcription accuracy. Offline error flags are heuristics, not correctness scores. Learner statistics are exploratory and do not establish causality.

## Data and sharing

Original learner exports, lecture PDFs, captions, images, reference book PDF and generated results are intentionally excluded. Obtain supervisor approval before publishing research code or sending research materials to cloud models. Use authorized local inputs and verify generated content against source materials.
