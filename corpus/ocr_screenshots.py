#!/usr/bin/env python3
"""Batch Windows WinRT OCR for Luganda flashcard screenshots + KB indexing.

    python -m corpus.ocr_screenshots --push-kb
    python -m corpus.ocr_screenshots --skip-ocr --push-kb
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from .langid import LUG_MARKERS, PREFIX_RE, WORD_RE
from .text_extract import extract

_UI_LINE_RES = [
    re.compile(r"^\d{1,2}:\d{2}(?:\s+\d+)?$"),
    re.compile(r"^5G\b", re.IGNORECASE),
    re.compile(r"^-?\d{1,3}%?$"),
    re.compile(r"^(?:x|lx|1x|\|\||▶)$", re.IGNORECASE),
    re.compile(r"^\d{1,2}:\d{2}\s*[AP]M$", re.IGNORECASE),
    re.compile(r"^SM\s+Media$", re.IGNORECASE),
    re.compile(r"^yesterday\b", re.IGNORECASE),
    re.compile(r"^Reply$", re.IGNORECASE),
    re.compile(r"Learn\s+Lu?g?a?n?da", re.IGNORECASE),
    re.compile(r"Learn\s+[uw;]+th\s+", re.IGNORECASE),
    re.compile(r"@LearnLuganda", re.IGNORECASE),
    re.compile(r"^KAZI\s+MWASOMA", re.IGNORECASE),
]

_PS_OCR_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Foundation, ContentType = WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}

$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if (-not $engine) {
    throw "Could not initialize Windows.Media.Ocr.OcrEngine"
}
$rawDir = $env:YOGERA_OCR_RAW_DIR
$outPath = $env:YOGERA_OCR_RAW_OUT
$parentDir = Split-Path -Parent $outPath
if ($parentDir -and -not (Test-Path $parentDir)) {
    New-Item -ItemType Directory -Force -Path $parentDir | Out-Null
}
$files = Get-ChildItem -Path $rawDir -File | Where-Object { $_.Extension -ieq '.png' } | Sort-Object Name
$writer = [System.IO.StreamWriter]::new($outPath, $false, [System.Text.UTF8Encoding]::new($false))
$count = 0
try {
    foreach ($f in $files) {
        $stream = $null
        $bitmap = $null
        try {
            $storageFile = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($f.FullName)) ([Windows.Storage.StorageFile])
            $stream = Await ($storageFile.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
            $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $lines = @($result.Lines | ForEach-Object { $_.Text })
            $obj = [ordered]@{ file = $f.Name; lines = $lines }
            $writer.WriteLine(($obj | ConvertTo-Json -Compress))
            $count++
            if ($count % 50 -eq 0) {
                [GC]::Collect()
            }
        } finally {
            if ($bitmap) { $bitmap.Dispose() }
            if ($stream) { $stream.Dispose() }
        }
    }
} finally {
    $writer.Flush()
    $writer.Dispose()
}
Write-Output "OCR_DONE:$count"
"""


def clean_screenshot_lines(lines: list[str]) -> str:
    """Strip phone/social UI chrome and fix common numbered-list 0->O OCR merges."""
    cleaned: list[str] = []
    for raw in lines:
        line = " ".join(str(raw).split()).strip()
        if not line:
            continue
        if any(rx.search(line) for rx in _UI_LINE_RES):
            continue
        line = re.sub(
            r"^(\d{1,2})\.0[1lI]([A-Za-z]{2,})",
            lambda m: f"{m.group(1)}. Ol{m.group(2).lower()}",
            line,
        )
        line = re.sub(
            r"^(\d{1,2})\.0([A-Za-z]{2,})",
            lambda m: f"{m.group(1)}. O{m.group(2)}",
            line,
        )
        cleaned.append(line)
    return "\n".join(cleaned)


def ocr_folder_winrt(raw_dir: Path, raw_jsonl: Path) -> int:
    """Run Windows WinRT OCR once across all .png files in *raw_dir*."""
    import os

    raw_dir = raw_dir.resolve()
    raw_jsonl = raw_jsonl.resolve()
    env = dict(os.environ)
    env["YOGERA_OCR_RAW_DIR"] = str(raw_dir)
    env["YOGERA_OCR_RAW_OUT"] = str(raw_jsonl)
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", _PS_OCR_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"WinRT OCR failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    match = re.search(r"OCR_DONE:(\d+)", proc.stdout)
    return int(match.group(1)) if match else 0


def build_flashcards_jsonl(raw_jsonl: Path, out_jsonl: Path) -> dict:
    """Clean raw OCR lines into segment-compatible flashcard JSONL records."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    images_in = 0
    cards_written = 0
    words = 0
    with raw_jsonl.open(encoding="utf-8") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            images_in += 1
            fname = rec.get("file", "")
            cleaned = clean_screenshot_lines(rec.get("lines") or [])
            w = len(cleaned.split())
            if w < 4:
                continue
            row = {
                "text": cleaned,
                "source": f"screenshot:{fname}",
                "kind": "flashcard",
                "locator": fname,
                "verified": False,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            cards_written += 1
            words += w
    return {"images_in": images_in, "cards_written": cards_written, "words": words}


def _has_luganda_signal(text: str) -> bool:
    tokens = [t.lower() for t in WORD_RE.findall(text)]
    hits = sum(1 for t in tokens if t in LUG_MARKERS or PREFIX_RE.search(t))
    return hits >= 2


def index_bilingual_materials_into_kb(flashcards_jsonl: Path, lessons_dir: Path) -> dict:
    """Idempotently add cleaned flashcards and .pptx lessons to the app's FTS5 KB."""
    from app.knowledge import _conn, add_document  # noqa: PLC0415

    with _conn() as conn:
        existing_sources = {
            r["source"] for r in conn.execute("SELECT DISTINCT source FROM documents").fetchall()
        }

    flashcards_indexed = 0
    if flashcards_jsonl.exists():
        with flashcards_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                src = rec.get("source", "")
                text = rec.get("text", "")
                if not src or src in existing_sources or not _has_luganda_signal(text):
                    continue
                add_document(
                    title=f"Luganda flashcard ({rec.get('locator', src)})",
                    text=text,
                    source=src,
                )
                existing_sources.add(src)
                flashcards_indexed += 1

    lessons_indexed = 0
    if lessons_dir.exists():
        for pptx_path in sorted(lessons_dir.glob("*.pptx")):
            src = f"lesson:{pptx_path.name}"
            if src in existing_sources:
                continue
            segs = extract(pptx_path)
            joined = "\n\n".join(s.text for s in segs if s.text)
            if not joined.strip():
                continue
            add_document(
                title=pptx_path.stem.replace("_", " "),
                text=joined,
                source=src,
            )
            existing_sources.add(src)
            lessons_indexed += 1

    return {"flashcards_indexed": flashcards_indexed, "lessons_indexed": lessons_indexed}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="screenshots/raw", help="folder of PNG screenshots")
    ap.add_argument("--raw-out", default="screenshots/ocr_raw.jsonl", help="raw OCR output JSONL")
    ap.add_argument("--out", default="screenshots/flashcards_ocr.jsonl", help="cleaned flashcard JSONL")
    ap.add_argument("--lessons-dir", default="textbooks/lessons", help="folder of .pptx lessons")
    ap.add_argument("--skip-ocr", action="store_true", help="reuse existing --raw-out instead of running OCR")
    ap.add_argument("--push-kb", action="store_true", help="index flashcards and .pptx lessons into SQLite KB")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_out = Path(args.raw_out)
    out_jsonl = Path(args.out)

    if not args.skip_ocr:
        count = ocr_folder_winrt(raw_dir, raw_out)
        print(f"WinRT OCR processed {count} image(s) -> {raw_out}")
    elif not raw_out.exists():
        print(f"--skip-ocr set but {raw_out} does not exist.", file=sys.stderr)
        return 1

    stats = build_flashcards_jsonl(raw_out, out_jsonl)
    print(f"Flashcards built: {stats} -> {out_jsonl}")

    if args.push_kb:
        kb_stats = index_bilingual_materials_into_kb(out_jsonl, Path(args.lessons_dir))
        print(f"KB indexed: {kb_stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
