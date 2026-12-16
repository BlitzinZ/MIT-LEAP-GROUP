"""Batch local/cloud vision processing for educational board notes.

Examples:
    python3 transcribe_boardnotes.py --max-pages 10
    python3 transcribe_boardnotes.py --choose-model --max-pages 5
    python3 transcribe_boardnotes.py --model gemma --max-pages 5
    python3 transcribe_boardnotes.py --model deepseek --reset

For each page, the script creates a faithful transcription and accessible alt
text, saves both outputs, and records timing for that page.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import hashlib
import re
import time
from pathlib import Path

import pymupdf
import ollama

ROOT = Path(__file__).resolve().parent
BOARDNOTES = ROOT / "data" / "boardnotes"
OUT = ROOT / "outputs" / "vision"
IMAGE_DIR = OUT / "images"

PROMPT_VERSION = "v4_reference_guide_enforced"
LATEX_GUIDE = ROOT / "data" / "reference" / "latex_guide.pdf"

# Friendly aliases so you do not have to remember the full Ollama names.
# Note: embeddinggemma-2 is an embedding model and cannot generate free-form 

# transcriptions/alt text, so it is listed but blocked with a clear message.
MODEL_CHOICES = {
    "gemma": "gemma4:e2b",
    "deepseek": "deepseek-v4.1-flash:cloud",
    "glm": "glm-5.3-flash:cloud",
    "embeddinggemma": "embeddinggemma-2",
    "clef": "clef-flash:latest",
    "qwen": "qwen3.5:latest",
    "llama": "llama3.2-vision:11b",
    "glm-ocr": "glm-ocr:latest"
}

glossary = {
    "variables": ["v", "v_x", "v_y", "v_z"],
    "unit_vectors": ["\\hat{i}", "\\hat{j}", "\\hat{k}"]
}

TRANSCRIPTION_PROMPT = r"""


Transcribe all handwritten and printed content in this document as accurately as possible.



IMPORTANT:
- Carefully distinguish i from a.
- Preserve subscripts and superscripts.
- Keep variable formatting consistent.

Rules:
- Do NOT summarize, explain, or correct the source.
- Preserve headings, labels, arrows, units, and diagram annotations.
- Write mathematical expressions in LaTeX, never Python notation.
- Use the document Chapter 09 – Writing Math Formulas – LaTeX Beginner's Guide for reference on LaTeX syntax.
- Put inline math inside \(...\) and display equations inside \[...\].
- Preserve signs, coefficients, superscripts, subscripts, and units exactly as shown.
- If text or math is genuinely uncertain, write [unclear: ...] rather than guessing.
- Do not invent content that is not visible.
- keep variable formatting and labelling consistent throughout.

""".strip()

ALT_TEXT_PROMPT = r"""
Generate accessible alt text for this educational board-note image.

Describe the information a student who cannot see the page needs to understand it, including:
- the page's main topic and organization,
- important diagrams and spatial relationships,
- arrows, axes, labels, and force/vector directions,
- important equations and values using LaTeX,
- connections between the diagram and the equations.

Rules:
- Be concise but sufficiently detailed for technical accessibility.
- Do not claim a mathematical value or relationship unless it is visible.
- If a handwritten element is unclear, explicitly mark it as uncertain instead of guessing.
- Use LaTeX rather than Python-style math such as sqrt(x) or x**2.
""".strip()


def resolve_model(value: str) -> str:
    """Accept either a friendly alias or a full Ollama model name."""
    return MODEL_CHOICES.get(value.lower(), value)


def choose_model() -> str:
    items = list(MODEL_CHOICES.items())
    print("\nChoose a model:")
    for i, (alias, model) in enumerate(items, start=1):
        note = " (embedding only; not usable for transcription)" if alias == "embeddinggemma" else ""
        print(f"  {i}. {alias:14s} -> {model}{note}")

    while True:
        choice = input(f"Enter 1-{len(items)}: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(items):
            return items[int(choice) - 1][1]
        print(f"Please enter a number from 1 to {len(items)}.")


# A single image inference can produce both artifacts, avoiding a second vision
# prefill. Separate prompts remain available for highest-quality comparison.
COMBINED_PROMPT = (
    TRANSCRIPTION_PROMPT
    + "\n\nKnown mathematical variables:\n"
    + json.dumps(glossary, indent=2)
    + "\n\nAlso generate accessible alt text describing "
      "diagrams, spatial relationships, and equations."
    + "\n\nReturn the transcription and alt text "
      "in the required JSON structure."
)


# Ollama's JSON-schema response format enforces predictable output fields.
# The existing Markdown files remain unchanged for dashboard compatibility.
COMBINED_SCHEMA = {
    "type": "object",
    "properties": {
        "transcription": {"type": "string"},
        "alt_text": {"type": "string"},
    },
    "required": ["transcription", "alt_text"],
    "additionalProperties": False,
}
SINGLE_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}


def parse_structured(content: str, schema: dict) -> dict:
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Model did not return valid structured JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("Structured response must be a JSON object")
    required = schema["required"]
    if any(not isinstance(data.get(key), str) or not data[key].strip() for key in required):
        raise ValueError("Structured response missing nonempty required text fields")
    return data


def create_custom_model(name: str, base_model: str, system_prompt: str, *,
                        context: int, temperature: float, repeat_penalty: float,
                        top_k: int, top_p: float, min_p: float):
    if name == base_model:
        raise ValueError("Custom model name must differ from the base model name")
    if not name.strip() or not base_model.strip():
        raise ValueError("Model names cannot be empty")
    ollama.create(
        model=name,
        from_=base_model,
        system=system_prompt,
        parameters={
            "num_ctx": context,
            "temperature": temperature,
            "repeat_penalty": repeat_penalty,
            "top_k": top_k,
            "top_p": top_p,
            "min_p": min_p,
        },
    )


def load_reference_guide() -> str:
    """Actually read the provided LaTeX PDF; merely naming it in a prompt is not enough."""
    guide_path = LATEX_GUIDE
    if not guide_path.is_file():
        candidates = list(LATEX_GUIDE.parent.glob("Chapter 09*Guide.pdf"))
        if len(candidates) == 1:
            guide_path = candidates[0]
    if not guide_path.is_file():
        raise FileNotFoundError(f"Required LaTeX reference is missing: {LATEX_GUIDE}")
    with pymupdf.open(guide_path) as guide:
        content = "\n".join(page.get_text(sort=True) for page in guide)
    content = "".join(char for char in content if char in "\n\t" or ord(char) >= 32)
    if len(content.strip()) < 300:
        raise ValueError("LaTeX reference has too little extractable text")
    return content


def validate_transcription(text: str) -> list[str]:
    """Detect objectively testable formatting violations; not a correctness proof."""
    problems = []
    if not text.strip():
        problems.append("Transcription is empty")
    if "```" in text:
        problems.append("No code fences in transcription")
    if "$$" in text:
        problems.append("Use LaTeX \\[...\\] instead of $$...$$")
    if re.search(r"(?<!\w)[A-Za-z][A-Za-z0-9_]*\s*\*\*\s*\d", text):
        problems.append("Python exponentiation detected; write LaTeX superscripts")
    return problems


def model_text(model: str, prompt: str, image_path: Path, *,
               context: int, max_tokens: int, thinking: bool,
               structured: bool = True, combined: bool = True, guide_text: str = "", feedback: str = ""):
    start = time.perf_counter()
    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": (
                "Follow the provided LaTeX formatting guide when transcribing mathematics. "
                "The image is the sole source of factual content; the reference guide provides "
                "syntax examples only and MUST NOT be transcribed as board-note content. "
                "If symbols are unreadable, mark them [unclear: ...] rather than guessing. "
                "Use \\(...\\) inline and \\[...\\] for display math.\n\n"
                "REFERENCE GUIDE TEXT:\n" + guide_text
            )},
            {"role": "user", "content": prompt + ("\n\nCORRECT THESE VIOLATIONS: " + feedback if feedback else ""), "images": [str(image_path)]}
        ],
        keep_alive="5m",  # Keep hot between pages; release sooner afterward.
        options={"num_ctx": context, "num_predict": max_tokens, "temperature": 0},
    )
    if structured:
        kwargs["format"] = COMBINED_SCHEMA if combined else SINGLE_SCHEMA
        kwargs["messages"][-1]["content"] += (
            "\n\nReturn ONLY a JSON object matching the requested schema. "
            "Keep LaTeX as strings and do not drop unclear content."
        )
    # Only pass `think` to models which expose that capability.
    if model in ("qwen3-vl:4b", "gemma4:e2b"):
        kwargs["think"] = thinking
    response = ollama.chat(**kwargs)
    elapsed = time.perf_counter() - start
    return response["message"]["content"], elapsed


def split_combined(response: str):
    transcription_marker = "===TRANSCRIPTION==="
    alt_marker = "===ALT_TEXT==="
    if transcription_marker not in response or alt_marker not in response:
        raise ValueError("Combined output missing section markers. Retry with --separate for this page.")
    transcription = response.split(transcription_marker, 1)[1].split(alt_marker, 1)[0].strip()
    alt = response.split(alt_marker, 1)[1].strip()
    if not transcription or not alt:
        raise ValueError("Combined output contains an empty section. Retry with --separate.")
    return transcription, alt


def render_page(pdf_path: Path, page_index: int, scale: float = 1.0) -> Path:
    """Cache each image by PDF, page and *scale* to avoid stale-resolution reuse."""
    key = hashlib.sha256(f"{pdf_path.resolve()}|{pdf_path.stat().st_mtime_ns}|{scale:.3f}".encode()).hexdigest()[:10]
    out = IMAGE_DIR / f"{pdf_path.stem}_page_{page_index + 1:03d}_{key}.png"
    if out.exists():
        return out
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_index]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        pix.save(out)
    return out


def page_jobs(max_pages: int | None):
    count = 0
    for pdf_path in sorted(BOARDNOTES.glob("*.pdf")):
        doc = pymupdf.open(pdf_path)
        page_count = len(doc)
        doc.close()
        for page_index in range(page_count):
            if max_pages is not None and count >= max_pages:
                return
            yield pdf_path, page_index
            count += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="gemma",
        help="Model alias (gemma/deepseek/glm/qwen/llama/embeddinggemma/clef) or full Ollama model name",
    )
    parser.add_argument("--choose-model", action="store_true", help="Select a model from a simple numbered menu")
    parser.add_argument("--list-models", action="store_true", help="Print model aliases and exit")
    parser.add_argument("--max-pages", type=int, default=10, help="Maximum pages to process; use 0 for all pages")
    parser.add_argument("--scale", type=float, default=1.0, help="PDF render scale (default 1.0; raise to 1.5 for tiny handwriting)")
    parser.add_argument("--context", type=int, default=8192, help="Ollama context token budget (default 8192; includes PDF guide)")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Maximum generated tokens per request (default 2048)")
    parser.add_argument("--thinking", action="store_true", help="Enable thinking for supported models (slower)")
    parser.add_argument("--transcription-only", action="store_true", help="Generate only transcription, no alt text or AI retry")
    parser.add_argument("--separate", action="store_true", help="Use two image calls per page (transcription + alt text) for comparison")
    parser.add_argument("--legacy-output", action="store_true", help="Use old delimiter/plain-text responses instead of JSON schemas")
    parser.add_argument("--create-model", metavar="NAME", help="Create a custom Ollama model, then exit (does not process pages)")
    parser.add_argument("--base-model", default="gemma", help="Base Ollama model for --create-model (default: gemma)")
    parser.add_argument("--system-file", type=Path, help="Optional UTF-8 system prompt file for the custom model")
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temperature for custom model (default: 0)")
    parser.add_argument("--repeat-penalty", type=float, default=1.1, help="Custom model repetition penalty (default: 1.1)")
    parser.add_argument("--top-k", type=int, default=40, help="Custom model top-k (default: 40)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Custom model top-p (default: 0.9)")
    parser.add_argument("--min-p", type=float, default=0.0, help="Custom model min-p (default: 0)")
    parser.add_argument("--force", action="store_true", help="Reprocess pages even if outputs already exist")
    parser.add_argument("--reset", action="store_true", help="Delete saved outputs for the selected model after confirmation")
    args = parser.parse_args()

    if args.list_models:
        for alias, model in MODEL_CHOICES.items():
            print(f"{alias:14s} {model}")
        return

    if args.create_model:
        if args.context < 1024 or not (0 <= args.temperature <= 2) or args.repeat_penalty <= 0 or args.top_k < 0 or not (0 <= args.top_p <= 1) or not (0 <= args.min_p <= 1):
            parser.error("Invalid custom model settings; check context, temperature, and sampling values")
        base = resolve_model(args.base_model)
        system_prompt = (args.system_file.read_text(encoding="utf-8")
                         if args.system_file else TRANSCRIPTION_PROMPT + "\n\n" + ALT_TEXT_PROMPT)
        create_custom_model(args.create_model, base, system_prompt,
                            context=args.context, temperature=args.temperature,
                            repeat_penalty=args.repeat_penalty, top_k=args.top_k,
                            top_p=args.top_p, min_p=args.min_p)
        print(f"Created model {args.create_model} from {base}.")
        print(f"Use: python3 transcribe_boardnotes.py --model {args.create_model} --max-pages 5")
        return

    model = choose_model() if args.choose_model else resolve_model(args.model)
    if not (0.5 <= args.scale <= 3.0) or args.context < 1024 or args.max_tokens < 256:
        parser.error("Use scale 0.5–3.0, context >= 1024, max-tokens >= 256")

    if model == MODEL_CHOICES["embeddinggemma"]:
        raise SystemExit(
            "embeddinggemma-2 is an embedding model. It can encode images/text for similarity/search, "
            "but it cannot generate board-note transcriptions or alt text. Choose gemma, qwen, llama, deepseek, or glm."
        )

    if model in (MODEL_CHOICES["clef"], "clef-flash"):
        raise SystemExit(
            "Clef Flash supports vision/decision but not chat/completion. "
            "This script requires ollama.chat for transcription. "
            "Use gemma, qwen, llama, or a compatible cloud vision model."
        )

    # Model-specific results prevent one model's completed pages from
    # causing another model's run to be skipped. Image rendering is shared.
    alias = next((name for name, value in MODEL_CHOICES.items() if value == model), None)
    model_folder = alias or re.sub(r"[^a-zA-Z0-9._-]+", "_", model).strip("._-")
    if not model_folder:
        raise SystemExit("Invalid model name for output directory")
    model_out = OUT / (model_folder + "_transcription_only" if args.transcription_only else model_folder)
    transcript_dir = model_out / "transcriptions"
    alt_dir = model_out / "alt_text"

    if args.reset:
        if model_out.exists():
            answer = input(f"Delete ALL saved results for '{model}' in {model_out}? [y/N]: ").strip().lower()
            if answer not in ("y", "yes"):
                print("Reset cancelled; no files deleted.")
                return
            shutil.rmtree(model_out)
            print(f"Reset completed for {model}. Other models and cached images were not changed.")
        else:
            print(f"No saved outputs to reset for {model}.")
        return  # Reset is a separate operation, not a processing run.

    guide_text = load_reference_guide()
    if not any(BOARDNOTES.glob("*.pdf")):
        parser.error(f"No board-note PDFs found in {BOARDNOTES}")

    for directory in [OUT, IMAGE_DIR, model_out, transcript_dir] + ([] if args.transcription_only else [alt_dir]):
        directory.mkdir(parents=True, exist_ok=True)

    max_pages = None if args.max_pages == 0 else args.max_pages
    metadata_path = model_out / "results.jsonl"
    timing_path = model_out / "timings.csv"

    timing_rows = []
    processed = 0
    skipped = 0
    total_run_start = time.perf_counter()

    # Append so previous runs/model comparisons are preserved.
    with metadata_path.open("a", encoding="utf-8") as metadata_file:
        for pdf_path, page_index in page_jobs(max_pages):
            stem = f"{pdf_path.stem}_page_{page_index + 1:03d}"
            transcript_path = transcript_dir / f"{stem}_transcription.md"
            alt_path = alt_dir / f"{stem}_alt_text.md"

            if not args.force and transcript_path.exists() and (args.transcription_only or alt_path.exists()):
                print(f"SKIP {stem} (outputs already exist)")
                skipped += 1
                continue

            image_path = render_page(pdf_path, page_index, args.scale)
            print(f"Processing {stem} with {model}...")
            page_start = time.perf_counter()

            try:
                settings = dict(context=args.context, max_tokens=args.max_tokens,
                                thinking=args.thinking, structured=not args.legacy_output, guide_text=guide_text)
                if args.transcription_only:
                    raw, transcription_seconds = model_text(model, TRANSCRIPTION_PROMPT, image_path, combined=False, **settings)
                    transcription = raw if args.legacy_output else parse_structured(raw, SINGLE_SCHEMA)["text"]
                    alt_seconds = 0.0
                elif args.separate:
                    transcription, transcription_seconds = model_text(model, TRANSCRIPTION_PROMPT, image_path, combined=False, **settings)
                    alt_text, alt_seconds = model_text(model, ALT_TEXT_PROMPT, image_path, combined=False, **settings)
                    if not args.legacy_output:
                        transcription = parse_structured(transcription, SINGLE_SCHEMA)["text"]
                        alt_text = parse_structured(alt_text, SINGLE_SCHEMA)["text"]
                else:
                    combined, transcription_seconds = model_text(model, COMBINED_PROMPT, image_path, **settings)
                    if args.legacy_output:
                        transcription, alt_text = split_combined(combined)
                    else:
                        parsed = parse_structured(combined, COMBINED_SCHEMA)
                        transcription, alt_text = parsed["transcription"], parsed["alt_text"]
                    alt_seconds = 0.0

                # Retry the same model for objectively detectable instruction violations.
                # This cannot verify visual fidelity; use your transcript-based judge for that.
                violations = validate_transcription(transcription)
                if violations and not args.transcription_only:
                    print("  Checking guide compliance; retrying transcription: " + "; ".join(violations))
                    corrected, correction_seconds = model_text(
                        model, TRANSCRIPTION_PROMPT, image_path, combined=False,
                        feedback="; ".join(violations), **settings
                    )
                    transcription_seconds += correction_seconds
                    transcription = (parse_structured(corrected, SINGLE_SCHEMA)["text"]
                                     if not args.legacy_output else corrected)
                    remaining = validate_transcription(transcription)
                    if remaining:
                        raise ValueError("Transcription still violates formatting checks: " + "; ".join(remaining))
            except Exception as exc:
                page_seconds = time.perf_counter() - page_start
                print(f"  ERROR after {page_seconds:.1f}s: {exc}")
                metadata_file.write(json.dumps({
                    "source_pdf": pdf_path.name,
                    "page": page_index + 1,
                    "model": model,
                    "error": str(exc),
                    "page_total_seconds": round(page_seconds, 3),
                }) + "\n")
                # A missing model or unsupported chat API will fail identically
                # on every page. Stop early rather than repeating the same error.
                error_text = str(exc).lower()
                if ("status code: 404" in error_text or "status code: 400" in error_text
                        or "not found" in error_text or "does not support chat" in error_text):
                    print("  Stopping this model run: fix the model name or API compatibility before retrying.")
                    break
                continue

            page_seconds = time.perf_counter() - page_start
            transcript_path.write_text(transcription + "\n", encoding="utf-8")
            if not args.transcription_only:
                alt_path.write_text(alt_text + "\n", encoding="utf-8")

            record = {
                "source_pdf": pdf_path.name,
                "page": page_index + 1,
                "model": model,
                "prompt_version": PROMPT_VERSION,
                "output_format": "legacy" if args.legacy_output else "json_schema",
                "render_scale": args.scale,
                "context_tokens": args.context,
                "max_output_tokens": args.max_tokens,
                "thinking": args.thinking,
                "mode": "transcription_only" if args.transcription_only else ("separate" if args.separate else "combined"),
                "image": str(image_path.relative_to(ROOT)),
                "transcription_file": str(transcript_path.relative_to(ROOT)),
                "alt_text_file": None if args.transcription_only else str(alt_path.relative_to(ROOT)),
                "transcription_seconds": round(transcription_seconds, 3),
                "alt_text_seconds": round(alt_seconds, 3),
                "page_total_seconds": round(page_seconds, 3),
            }
            metadata_file.write(json.dumps(record) + "\n")
            metadata_file.flush()

            timing_rows.append({
                "board_note": pdf_path.name,
                "page": page_index + 1,
                "model": model,
                "transcription_seconds": round(transcription_seconds, 3),
                "alt_text_seconds": round(alt_seconds, 3),
                "total_seconds": round(page_seconds, 3),
            })
            processed += 1
            if args.transcription_only:
                print(f"  transcription: {transcription_seconds:.1f}s")
            elif args.separate:
                print(f"  transcription: {transcription_seconds:.1f}s | alt text: {alt_seconds:.1f}s | total: {page_seconds:.1f}s")
            else:
                print(f"  combined transcription + alt text: {transcription_seconds:.1f}s | total: {page_seconds:.1f}s")

    # Save the timing from THIS invocation in a very simple CSV.
    if timing_rows:
        # Append (instead of overwriting historical experiment timings).
        exists = timing_path.exists() and timing_path.stat().st_size > 0
        with timing_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=timing_rows[0].keys())
            if not exists:
                writer.writeheader()
            writer.writerows(timing_rows)

    run_seconds = time.perf_counter() - total_run_start
    print(f"\nProcessed {processed} page(s); skipped {skipped}.")
    if timing_rows:
        avg = sum(row["total_seconds"] for row in timing_rows) / len(timing_rows)
        print(f"Average time per processed page: {avg:.1f}s")
    print(f"Total command time: {run_seconds:.1f}s")
    print(f"Outputs: {model_out}")
    if timing_rows:
        print(f"Per-page timing: {timing_path}")


if __name__ == "__main__":
    main()
