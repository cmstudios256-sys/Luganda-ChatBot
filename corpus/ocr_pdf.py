#!/usr/bin/env python3
"""300-DPI row-aligned WinRT OCR for scanned Luganda reference PDFs (e.g., Nsimbi 1980).

    python -m corpus.ocr_pdf --push-kb
    python -m corpus.ocr_pdf --skip-ocr --push-kb
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

DEFAULT_PDF = "clans/Nsimbi_1980_Luganda_Names_Clans_and_Totems_MALN_52-53.pdf"
DEFAULT_RAW_OUT = "clans/nsimbi_1980_raw_ocr.jsonl"
DEFAULT_OUT = "clans/nsimbi_1980_ocr.jsonl"

_PS_PDF_OCR_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType = WindowsRuntime]
$null = [Windows.Data.Pdf.PdfPageRenderOptions, Windows.Data.Pdf, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Foundation, ContentType = WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
$asTaskVoid = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
function AwaitVoid($WinRtAction) {
    $netTask = $asTaskVoid.Invoke($null, @($WinRtAction))
    $netTask.Wait(-1) | Out-Null
}

$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if (-not $engine) {
    throw "Could not initialize Windows.Media.Ocr.OcrEngine"
}
$pdfPath = $env:YOGERA_PDF_PATH
$outPath = $env:YOGERA_PDF_RAW_OUT
$scale = [double]$env:YOGERA_PDF_SCALE
$yTol = [double]$env:YOGERA_PDF_YTOL

$parentDir = Split-Path -Parent $outPath
if ($parentDir -and -not (Test-Path $parentDir)) {
    New-Item -ItemType Directory -Force -Path $parentDir | Out-Null
}

$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($pdfPath)) ([Windows.Storage.StorageFile])
$pdf = Await ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($file)) ([Windows.Data.Pdf.PdfDocument])
$writer = [System.IO.StreamWriter]::new($outPath, $false, [System.Text.UTF8Encoding]::new($false))
$count = 0
try {
    for ($i = 0; $i -lt $pdf.PageCount; $i++) {
        $page = $null
        $mem = $null
        $bmp = $null
        try {
            $page = $pdf.GetPage([uint32]$i)
            $opts = [Windows.Data.Pdf.PdfPageRenderOptions]::new()
            $opts.DestinationWidth = [uint32]([math]::Max(1, [math]::Round($page.Size.Width * $scale)))
            $opts.DestinationHeight = [uint32]([math]::Max(1, [math]::Round($page.Size.Height * $scale)))
            $mem = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
            AwaitVoid ($page.RenderToStreamAsync($mem, $opts))
            $mem.Seek(0)
            $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($mem)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bmp = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])

            $words = @()
            foreach ($ln in $res.Lines) {
                foreach ($w in $ln.Words) {
                    $words += $w
                }
            }
            $rows = @()
            if ($words.Count -gt 0) {
                $sortedY = $words | Sort-Object { $_.BoundingRect.Y }
                $curRow = @()
                $curY = -1e9
                foreach ($w in $sortedY) {
                    if ([math]::Abs($w.BoundingRect.Y - $curY) -gt $yTol) {
                        if ($curRow.Count -gt 0) {
                            $rows += (($curRow | Sort-Object { $_.BoundingRect.X } | ForEach-Object { $_.Text }) -join " ")
                        }
                        $curRow = @($w)
                        $curY = $w.BoundingRect.Y
                    } else {
                        $curRow += $w
                    }
                }
                if ($curRow.Count -gt 0) {
                    $rows += (($curRow | Sort-Object { $_.BoundingRect.X } | ForEach-Object { $_.Text }) -join " ")
                }
            }
            $obj = [ordered]@{ page = ($i + 1); lines = $rows }
            $writer.WriteLine(($obj | ConvertTo-Json -Compress))
            $count++
            if ($count % 25 -eq 0) {
                [GC]::Collect()
            }
        } finally {
            if ($bmp) { $bmp.Dispose() }
            if ($mem) { $mem.Dispose() }
            if ($page) { $page.Dispose() }
        }
    }
} finally {
    $writer.Flush()
    $writer.Dispose()
}
Write-Output "PDF_OCR_DONE:$count"
"""


def clean_nsimbi_page(lines: list[str]) -> str:
    """Strip OCR tone-mark umlauts/accents and repair common typewriter-kerning splits."""
    cleaned: list[str] = []
    for raw in lines:
        line = str(raw)
        line = (
            line.replace("æ", "ae")
            .replace("Æ", "AE")
            .replace("ß", "ss")
            .replace("—", "-")
            .replace("–", "-")
        )
        line = "".join(
            c for c in unicodedata.normalize("NFKD", line) if unicodedata.category(c) != "Mn"
        )
        line = re.sub(r"\bn\s+'([Aa]b)", r"n'\1", line)
        line = re.sub(r"(?<=[A-Za-z])j\s+j\s*(?=[A-Za-z])", "jj", line)
        line = " ".join(line.split()).strip()
        if line:
            cleaned.append(line)
    return "\n".join(cleaned)


def ocr_pdf_winrt(
    pdf_path: Path,
    raw_jsonl: Path,
    *,
    scale: float = 3.0,
    y_tol: int = 22,
) -> int:
    """Render each PDF page at *scale*x and run row-aligned WinRT OCR once."""
    env = dict(os.environ)
    env["YOGERA_PDF_PATH"] = str(pdf_path.resolve())
    env["YOGERA_PDF_RAW_OUT"] = str(raw_jsonl.resolve())
    env["YOGERA_PDF_SCALE"] = str(scale)
    env["YOGERA_PDF_YTOL"] = str(y_tol)
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", _PS_PDF_OCR_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"WinRT PDF OCR failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    match = re.search(r"PDF_OCR_DONE:(\d+)", proc.stdout)
    return int(match.group(1)) if match else 0


def build_and_index_nsimbi(
    raw_jsonl: Path,
    out_jsonl: Path,
    *,
    title_prefix: str = "M. B. Nsimbi (1980) Luganda Names, Clans, and Totems",
    source_id: str = "Nsimbi_1980_MALN_52-53.pdf",
    push_kb: bool = True,
) -> dict:
    """Clean row-aligned OCR pages and idempotently index them into the FTS5 KB."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    pages_in = 0
    pages_written = 0
    words = 0
    records: list[dict] = []

    with raw_jsonl.open(encoding="utf-8") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            pages_in += 1
            pg = int(rec["page"])
            cleaned = clean_nsimbi_page(rec.get("lines") or [])
            w = len(cleaned.split())
            if w < 5:
                continue
            row = {
                "page": pg,
                "text": cleaned,
                "source": f"pdf_ocr:{source_id}",
                "kind": "handbook",
                "locator": f"p.{pg}",
                "verified": False,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            records.append(row)
            pages_written += 1
            words += w

    kb_pages_added = 0
    if push_kb and records:
        from app.knowledge import _conn, add_document  # noqa: PLC0415

        with _conn() as conn:
            existing = {
                r["source"] for r in conn.execute("SELECT DISTINCT source FROM documents").fetchall()
            }
        for row in records:
            page_src = f"pdf_ocr:{source_id}#p.{row['page']}"
            if page_src in existing:
                continue
            add_document(
                title=f"{title_prefix} — p.{row['page']}",
                text=row["text"],
                source=page_src,
            )
            existing.add(page_src)
            kb_pages_added += 1

    return {
        "pages_in": pages_in,
        "pages_written": pages_written,
        "words": words,
        "kb_pages_added": kb_pages_added,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", default=DEFAULT_PDF)
    ap.add_argument("--raw-out", default=DEFAULT_RAW_OUT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--skip-ocr", action="store_true")
    ap.add_argument("--push-kb", action="store_true")
    args = ap.parse_args()

    pdf_path = Path(args.pdf)
    raw_out = Path(args.raw_out)
    out_jsonl = Path(args.out)

    if not args.skip_ocr:
        count = ocr_pdf_winrt(pdf_path, raw_out)
        print(f"WinRT PDF OCR processed {count} page(s) -> {raw_out}")
    elif not raw_out.exists():
        print(f"--skip-ocr set but {raw_out} does not exist.", file=sys.stderr)
        return 1

    stats = build_and_index_nsimbi(raw_out, out_jsonl, push_kb=args.push_kb)
    print(f"Nsimbi OCR built: {stats} -> {out_jsonl}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
