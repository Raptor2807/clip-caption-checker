from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from clip_caption_checker.checker import ClipCaptionChecker


def run_single(args: argparse.Namespace) -> int:
    checker = ClipCaptionChecker(
        device=args.device,
        threshold_relevant=args.relevant,
        threshold_borderline=args.borderline,
    )

    result = checker.check(args.image, args.caption)

    print(f"Label: {result.label}")
    print(f"Score: {result.score:.4f}")
    print(
        f"Thresholds: relevant>={result.threshold_relevant}, "
        f"borderline>={result.threshold_borderline}"
    )
    return 0


def run_batch(args: argparse.Namespace) -> int:
    checker = ClipCaptionChecker(
        device=args.device,
        threshold_relevant=args.relevant,
        threshold_borderline=args.borderline,
    )

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path.resolve()}")

    rows_out = []
    with input_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "image_path" not in reader.fieldnames or "caption" not in reader.fieldnames:
            raise ValueError("CSV must have headers: image_path,caption")

        for i, row in enumerate(reader, start=1):
            image_path = (row.get("image_path") or "").strip()
            caption = (row.get("caption") or "").strip()

            if not image_path or not caption:
                rows_out.append(
                    {
                        "row": i,
                        "image_path": image_path,
                        "caption": caption,
                        "score": "",
                        "label": "error",
                        "error": "Missing image_path or caption",
                    }
                )
                continue

            try:
                result = checker.check(image_path, caption)
                rows_out.append(
                    {
                        "row": i,
                        "image_path": image_path,
                        "caption": caption,
                        "score": f"{result.score:.4f}",
                        "label": result.label,
                        "error": "",
                    }
                )
            except Exception as e:
                rows_out.append(
                    {
                        "row": i,
                        "image_path": image_path,
                        "caption": caption,
                        "score": "",
                        "label": "error",
                        "error": str(e),
                    }
                )

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["row", "image_path", "caption", "score", "label", "error"]
        )
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Processed {len(rows_out)} rows -> {output_path.resolve()}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check caption relevance to images using CLIP cosine similarity."
    )

    parser.add_argument("--image", help="Path to image (single mode)")
    parser.add_argument("--caption", help="Caption text (single mode)")

    parser.add_argument("--input", help="Input CSV path (batch mode)")
    parser.add_argument("--output", help="Output CSV path (batch mode)")

    parser.add_argument("--relevant", type=float, default=0.30, help="Relevant threshold")
    parser.add_argument("--borderline", type=float, default=0.22, help="Borderline threshold")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: auto)")

    args = parser.parse_args()

    try:
        if args.input and args.output:
            sys.exit(run_batch(args))
        if args.image and args.caption:
            sys.exit(run_single(args))
        parser.error("Provide either --image + --caption OR --input + --output")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
