"""Build a static ForgeSense preview from the repository smoke test."""

import csv
import html
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST = (
    "tests/test_evaluate.py::"
    "test_cli_exports_frozen_run_and_never_reads_normal_split_wavs"
)
DECISIONS = {
    "no_anomaly_detected": "No anomaly detected",
    "review": "Review recommended",
    "uncertain": "Uncertain",
}
EXAMPLES = {
    "normal": "Reference-like tone",
    "abnormal": "Different-frequency tone",
    "quiet": "Silence",
}


def build(output: Path) -> None:
    """Generate the known fixtures and publish only selected result fields."""
    with tempfile.TemporaryDirectory(prefix="forgesense-preview-") as temp:
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", TEST, "--basetemp", temp],
            cwd=ROOT,
            check=True,
        )
        (run,) = (
            directory / "runs/demo"
            for directory in Path(temp).iterdir()
            if not directory.is_symlink() and (directory / "runs/demo").is_dir()
        )
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        if metrics["dataset_kind"] != "fixture":
            raise ValueError("Expected a synthetic fixture run")
        with (run / "predictions.csv").open(newline="", encoding="utf-8") as stream:
            predictions = list(csv.DictReader(stream))

    cards = []
    for row in predictions:
        title = EXAMPLES[row["clip_id"]]
        decision = DECISIONS[row["decision"]]
        score = format(float(row["score"]), ".6g") if row["score"] else "Unavailable"
        reasons = html.escape(row["reason_codes"].replace("_", " ").replace("|", ", "))
        cards.append(f"""<details>
          <summary>{title} <strong>{decision}</strong></summary>
          <dl><dt>Distance score</dt><dd>{score}</dd><dt>Reasons</dt><dd>{reasons}</dd></dl>
        </details>""")

    overall = metrics["overall"]
    coverage = f"{overall['coverage']:.0%}"
    page = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ForgeSense · Acoustic inspection preview</title>
<style>
  :root { color-scheme: light; font-family: system-ui, sans-serif; color: #1c2b26; background: #f4f5ef; }
  main { max-width: 46rem; padding: 2rem 1rem; margin: auto; }
  h1 { font-size: clamp(2.8rem, 8vw, 5rem); letter-spacing: -.06em; margin: .2em 0; }
  details { background: white; border: 1px solid #cdd6ce; border-radius: .6rem; padding: 1rem; margin: .5rem 0; }
  summary { cursor: pointer; }
  strong { display: inline-block; margin-inline-start: .4rem; color: #205743; }
  dd { margin: 0 0 .6rem; } a { color: #205743; }
  :focus-visible { outline: 3px solid #126fd1; outline-offset: 3px; }
</style>
<main>
  <header><p>Acoustic inspection preview</p><h1>ForgeSense</h1>
    <p>Explore three synthetic recordings evaluated by the ForgeSense pipeline.</p>
  </header>
  <section aria-labelledby="examples">
    <h2 id="examples">Synthetic fixture smoke test</h2>
    <p>Coverage __COVERAGE__ across __TOTAL__ generated clips.</p>
    __CARDS__
  </section>
  <p>Use the local demo to inspect your own WAV recordings. Follow your usual inspection and maintenance procedures.</p>
  <p><a href="https://github.com/shaypat112/ForgeSense/blob/main/notes/m8.md">Run ForgeSense locally</a></p>
</main>
"""
    page = page.replace("__COVERAGE__", coverage).replace("__TOTAL__", str(overall["total"]))
    page = page.replace("__CARDS__", "\n".join(cards))
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "index.html"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output, delete=False
    ) as stream:
        stream.write(page)
    os.replace(stream.name, destination)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python apps/preview/build.py OUTPUT_DIRECTORY")
    build(Path(sys.argv[1]))
