
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODELS = {
    "gemma": "gemma4:e2b",
    "qwen": "qwen3.5:latest",
    "llama": "llama3.2-vision:11b",
    "glm-ocr": "glm-ocr:latest",
    "glm": "glm-ocr:latest",
    "deepseek": "deepseek-v4.1-flash:cloud",
}

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
IMAGE_DIR = ROOT / "data" / "images"
PROMPT_VERSION = "image-v2"

ANALYSIS_PROMPT = r"""
Analyze this educational image for accessibility. It may be an engineering
diagram, plot, graph, table, equation, photograph, or another type of figure.
The image is the only factual source. Return readable Markdown, not JSON or a code block.

Use these headings:

## Overview
Identify the figure type, subject, and overall layout. If the image contains
multiple panels, describe each in reading order.

## Visible labels and equations
List every readable label exactly as printed. Transcribe mathematical expressions
in LaTeX. Explain a label's meaning only when supported; otherwise mark the
meaning as uncertain.

## Geometry and spatial relationships
Describe shapes, dimensions, orientations, connections, and relative positions.
Explain which objects each dimension line or annotation refers to. For plots,
identify axes, units, scales, legends, plotted series, and visible trends; do
not invent data points. For tables, report headers and readable entries.
For photographs, describe relevant visible features and annotations.

## Arrows, loads, and boundary conditions
Describe the location, visible direction, color if meaningful, and label of each
arrow, including dimension arrows, coordinate arrows, force or moment arrows.
Distinguish observed visual features from possible engineering interpretations.
If there are no such features, say so.

## Uncertainty and interpretation
Flag any ambiguous or unreadable labels, directions, relationships, or support
types. Do not solve the engineering problem or add unshown equations or values.

Rules:
- Preserve exact capitalization, subscripts, superscripts, signs and Greek letters.
- Carefully distinguish i from a, O from 0, and Q from O.
- Use \(...\) for inline math and \[...\] for display math.
- If something is unreadable, write [unclear: ...] instead of guessing.
- Keep notation consistent throughout.
- Do not infer unseen geometry or conditions.
- Describe only visible features as facts.
- Label engineering inferences explicitly.
""".strip()



TRANSCRIPTION_PROMPT = r"""
Convert the entire image into a detailed, accurate textual
representation that can be understood without seeing the image.

The image may contain engineering diagrams, graphs, plots,
tables, equations, photographs, or illustrations.

Requirements:
- Describe all relevant visual elements, even if the image
  contains no written text.
- Preserve all visible labels, equations, numbers, and units.
- Describe shapes, geometry, orientations, and dimensions.
- Explain spatial relationships and connections between objects.
- Describe arrows, their directions, and what they connect.
- Identify forces, loads, supports, and boundary conditions
  when visibly indicated.
- For graphs, describe axes, scales, legends, curves, and trends.
- For tables, preserve headers, rows, columns, and values.
- Preserve mathematical notation, including subscripts,
  superscripts, Greek letters, and signs.
- Use LaTeX for mathematical expressions.
- Use \(...\) for inline math and \[...\] for display math.
- Carefully distinguish i from a, O from 0, and Q from O.
- Mark ambiguous or unreadable details as [unclear].
- Do not invent information or assume missing details.
- Do not solve the problem or introduce new equations.
- Do not omit visual information simply because it has no text.
- Return a detailed, structured Markdown transcription,
  not a short alt-text summary.
""".strip()



ALT_PROMPT = r"""
Write accessible text for this educational image, whether it is a diagram,
chart, plot, table, photograph, or another figure.

Return Markdown with these two headings:

## Short alt text
Write 1–2 concise sentences identifying the diagram and its main relationship.

## Extended description
Describe the important objects, labels, equations, dimensions, spatial
relationships and arrow directions in a logical reading order.

For plots, include axes, units, legends and visible trends.
For tables, include relevant headers and entries.

Include all details essential to understanding the figure.
Use \(...\) for inline math and \[...\] for display math.
Preserve exact subscripts, superscripts, signs, and variable labels.
Distinguish visible facts from uncertain interpretations.
Flag unreadable elements.
Do not invent values, equations, force components, or support conditions.
Do not solve the problem.
Do not return JSON.
""".strip()


def image_jobs(path: Path):
    if path.is_file():
        if path.suffix.lower() not in EXTENSIONS:
            raise ValueError(f"Unsupported image: {path}")
        return [path]

    if not path.is_dir():
        raise ValueError(f"Input not found: {path}")

    return sorted(
        p for p in path.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
        and not p.name.startswith("._")
        and "__MACOSX" not in p.parts
    )


def generate(model, image, prompt, context, max_tokens):
    import ollama

    start = time.perf_counter()

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [str(image.resolve())],
            }
        ],
        keep_alive="5m",
        options={
            "temperature": 0,
            "num_ctx": context,
            "num_predict": max_tokens,
        },
    )

    content = response["message"]["content"].strip()

    if not content:
        raise ValueError("Empty model response")

    if response.get("done_reason") == "length":
        raise ValueError(
            "Response truncated; increase --max-tokens"
        )

    return content, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(
        description="Analyze or transcribe educational images using Ollama."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=IMAGE_DIR,
        help="Image file or folder",
    )

    parser.add_argument("--model", default="gemma")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--choose-model", action="store_true")

    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="0 = all images",
    )

    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=2048)

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "diagram_analysis",
    )

    parser.add_argument(
        "--transcription-only",
        action="store_true",
        help="Transcribe visible text and equations only",
    )

    parser.add_argument("--force", action="store_true")

    parser.add_argument(
        "--allow-cloud",
        action="store_true",
        help="Explicitly allow sending images to cloud models",
    )

    args = parser.parse_args()

    if args.list_models:
        for alias, name in MODELS.items():
            print(f"{alias:12s} -> {name}")
        return 0

    if args.choose_model:
        choices = list(MODELS)

        for i, alias in enumerate(choices, 1):
            print(f"{i}. {alias} -> {MODELS[alias]}")

        while True:
            choice = input(
                f"Choose 1-{len(choices)}: "
            ).strip()

            if choice.isdigit() and 1 <= int(choice) <= len(choices):
                args.model = choices[int(choice) - 1]
                break

    if (
        args.max_images < 0
        or args.context < 1024
        or args.max_tokens < 256
    ):
        parser.error(
            "Use max-images >= 0, context >= 1024 "
            "and max-tokens >= 256"
        )

    model = MODELS.get(args.model.lower(), args.model)

    if ":cloud" in model.lower() and not args.allow_cloud:
        parser.error(
            "Cloud models transmit images off-device. "
            "Use --allow-cloud only if authorized."
        )

    try:
        jobs = image_jobs(args.input)
    except ValueError as exc:
        parser.error(str(exc))

    if not jobs:
        parser.error(f"No supported images found in {args.input}")

    if args.max_images:
        jobs = jobs[:args.max_images]

    input_root = (
        args.input.resolve()
        if args.input.is_dir()
        else args.input.resolve().parent
    )

    folder = re.sub(
        r"[^a-zA-Z0-9._-]+", "_", model
    ).strip("._-")

    if not folder:
        parser.error("Invalid model name")

    out = args.output / folder

    analysis_dir = out / "analysis"
    alt_dir = out / "alt_text"
    transcript_dir = out / "transcriptions"

    directories = (
        [transcript_dir]
        if args.transcription_only
        else [analysis_dir, alt_dir]
    )

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0
    failed = 0

    with (out / "results.jsonl").open(
        "a", encoding="utf-8"
    ) as log:

        for index, image in enumerate(jobs, 1):

            relative = image.resolve().relative_to(input_root)

            digest = hashlib.sha256(
                image.read_bytes()
            ).hexdigest()[:12]

            stem = f"{image.name}_{digest}"

            analysis_path = (
                analysis_dir
                / relative.parent
                / f"{stem}_analysis.md"
            )

            alt_path = (
                alt_dir
                / relative.parent
                / f"{stem}_alt_text.md"
            )

            if args.transcription_only:
                analysis_path = (
                    transcript_dir
                    / relative.parent
                    / f"{stem}_transcription.md"
                )

            analysis_path.parent.mkdir(
                parents=True, exist_ok=True
            )

            if not args.transcription_only:
                alt_path.parent.mkdir(
                    parents=True, exist_ok=True
                )

            if (
                not args.force
                and analysis_path.exists()
                and (
                    args.transcription_only
                    or alt_path.exists()
                )
            ):
                print(f"SKIP {image.name}")
                skipped += 1
                continue

            print(
                f"[{index}/{len(jobs)}] "
                f"Processing {image.name} with {model}...",
                flush=True,
            )

            record = {
                "image": relative.as_posix(),
                "sha256_prefix": digest,
                "model": model,
                "prompt_version": (
                    "image-transcription-v1"
                    if args.transcription_only
                    else PROMPT_VERSION
                ),
                "mode": (
                    "transcription_only"
                    if args.transcription_only
                    else "analysis_and_alt_text"
                ),
                "context_tokens": args.context,
                "max_output_tokens": args.max_tokens,
            }

            started = time.perf_counter()

            try:
                analysis_seconds = 0.0
                alt_seconds = 0.0

                if args.force or not analysis_path.exists():

                    prompt = (
                        TRANSCRIPTION_PROMPT
                        if args.transcription_only
                        else ANALYSIS_PROMPT
                    )

                    analysis, analysis_seconds = generate(
                        model,
                        image,
                        prompt,
                        args.context,
                        args.max_tokens,
                    )

                    analysis_path.write_text(
                        analysis + "\n",
                        encoding="utf-8",
                    )

                if not args.transcription_only:

                    if args.force or not alt_path.exists():

                        alt, alt_seconds = generate(
                            model,
                            image,
                            ALT_PROMPT,
                            args.context,
                            args.max_tokens,
                        )

                        alt_path.write_text(
                            alt + "\n",
                            encoding="utf-8",
                        )

                if args.transcription_only:

                    record.update(
                        status="ok",
                        transcription_file=str(analysis_path),
                        transcription_seconds=round(
                            analysis_seconds, 3
                        ),
                    )

                else:

                    record.update(
                        status="ok",
                        analysis_file=str(analysis_path),
                        alt_text_file=str(alt_path),
                        analysis_seconds=round(
                            analysis_seconds, 3
                        ),
                        alt_text_seconds=round(
                            alt_seconds, 3
                        ),
                    )

                processed += 1

            except Exception as exc:
                record.update(
                    status="error",
                    error=str(exc),
                )

                failed += 1
                print(f"  ERROR: {exc}", flush=True)

            record["total_seconds"] = round(
                time.perf_counter() - started, 3
            )

            log.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            log.flush()

            print(
                f"  {record['status']} "
                f"in {record['total_seconds']:.1f}s",
                flush=True,
            )

    print(
        f"Processed {processed}; "
        f"skipped {skipped}; "
        f"failed {failed}. "
        f"Outputs: {out}"
    )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())


