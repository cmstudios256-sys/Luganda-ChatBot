#!/usr/bin/env python3
"""OCR + parse the clan name-list / clan-profile screenshots (parchment cards).

    python -m corpus.ocr_clan_screenshots --push-kb
    python -m corpus.ocr_clan_screenshots --skip-ocr --push-kb

Cards are dark ink over parchment with a grey pencil drawing behind the text, and
black phone letterbox bars.  Before OCR we crop the bars and binarise (lum < 95 ->
black) which erases the pencil drawing.  Everything is extracted verbatim and kept
verified:false; nothing here touches the human-verified corpus segments.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_RAW_DIR = "clans/name_screenshots/raw"
DEFAULT_RAW_OUT = "clans/name_screenshots/ocr_raw.jsonl"
DEFAULT_OUT = "clans/clan_name_cards.jsonl"
DEFAULT_MASTER = "clans/clans_master.csv"
DEFAULT_NAMES_JSON = "clans/clans_names_by_clan.json"

_PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
Add-Type -AssemblyName System.Drawing
Add-Type -TypeDefinition @"
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
public static class Prep {
    public static string Run(string src, string dst, int thresh) {
        using (Bitmap bmp = new Bitmap(src)) {
            int w = bmp.Width, h = bmp.Height;
            Rectangle full = new Rectangle(0, 0, w, h);
            BitmapData d = bmp.LockBits(full, ImageLockMode.ReadWrite, PixelFormat.Format32bppArgb);
            int stride = d.Stride;
            byte[] buf = new byte[stride * h];
            Marshal.Copy(d.Scan0, buf, 0, buf.Length);
            double[] rowMean = new double[h];
            for (int y = 0; y < h; y++) {
                long sum = 0;
                for (int x = 0; x < w; x++) {
                    int i = y * stride + x * 4;
                    sum += (buf[i + 2] * 299 + buf[i + 1] * 587 + buf[i] * 114) / 1000;
                }
                rowMean[y] = sum / (double)w;
            }
            int top = 0, bot = h - 1;
            while (top < h - 1 && rowMean[top] < 25) top++;
            while (bot > top && rowMean[bot] < 25) bot--;
            double mid = 0; int n = 0;
            for (int y = top; y <= bot; y++) { mid += rowMean[y]; n++; }
            mid = n > 0 ? mid / n : 0;
            bool light = mid >= 115;
            if (light) {
                for (int y = 0; y < h; y++) {
                    for (int x = 0; x < w; x++) {
                        int i = y * stride + x * 4;
                        int lum = (buf[i + 2] * 299 + buf[i + 1] * 587 + buf[i] * 114) / 1000;
                        byte v = (byte)(lum < thresh ? 0 : 255);
                        buf[i] = v; buf[i + 1] = v; buf[i + 2] = v; buf[i + 3] = 255;
                    }
                }
            }
            Marshal.Copy(buf, 0, d.Scan0, buf.Length);
            bmp.UnlockBits(d);
            Rectangle crop = new Rectangle(0, top, w, bot - top + 1);
            using (Bitmap outb = bmp.Clone(crop, PixelFormat.Format32bppArgb)) {
                outb.Save(dst, ImageFormat.Png);
            }
            return (light ? "light" : "dark") + ":" + top + ":" + bot;
        }
    }
}
"@ -ReferencedAssemblies System.Drawing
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
if (-not $engine) { throw "Could not initialize Windows.Media.Ocr.OcrEngine" }
$rawDir = $env:YOGERA_OCR_RAW_DIR
$outPath = $env:YOGERA_OCR_RAW_OUT
$thresh = [int]$env:YOGERA_OCR_THRESH
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) "yogera_clan_prep.png"
$parentDir = Split-Path -Parent $outPath
if ($parentDir -and -not (Test-Path $parentDir)) { New-Item -ItemType Directory -Force -Path $parentDir | Out-Null }
$files = Get-ChildItem -Path $rawDir -File | Where-Object { $_.Extension -ieq '.png' } | Sort-Object Name
$writer = [System.IO.StreamWriter]::new($outPath, $false, [System.Text.UTF8Encoding]::new($false))
$count = 0
try {
    foreach ($f in $files) {
        $stream = $null; $bitmap = $null
        try {
            $mode = [Prep]::Run($f.FullName, $tmp, $thresh)
            $storageFile = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($tmp)) ([Windows.Storage.StorageFile])
            $stream = Await ($storageFile.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
            $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $lines = @($result.Lines | ForEach-Object { $_.Text })
            $obj = [ordered]@{ file = $f.Name; mode = $mode; lines = $lines }
            $writer.WriteLine(($obj | ConvertTo-Json -Compress))
            $count++
        } finally {
            if ($bitmap) { $bitmap.Dispose() }
            if ($stream) { $stream.Dispose() }
        }
    }
} finally {
    $writer.Flush(); $writer.Dispose()
}
Write-Output "OCR_DONE:$count"
"""

# --------------------------------------------------------------------------- #
# Parsing (pure Python, offline-testable)
# --------------------------------------------------------------------------- #
_HEADER_WORDS = {
    "AMANNYA", "FAMILY", "MASIGA", "AGENJAWULO", "CLAN", "EKIKA", "MU", "GA", "BA",
    "ABAANA", "ABAWALA", "ABALENZI", "GABALENZI", "GABAWALA", "BAWALA", "BALENZI",
    "GA'BALENZI", "GA'BAWALA", "G'ABAANA", "OF", "THE", "AND", "NAMES",
}
_ALIASES = {  # leading-vowel / spelling variants -> needed.csv clan key
    "akasimba": "kasimba", "ekinyomo": "kinyomo", "akabe": "kibe", "ekibe": "kibe",
    "effumbe": "ffumbe", "emmogo": "mbogo", "embogo": "mbogo", "emmbogo": "mbogo",
    "engo": "ngo", "ente": "nte", "enjovu": "njovu", "emmamba": "mmamba",
    "enkima": "nkima", "endiga": "ndiga", "embuzi": "mbuzi", "embwa": "mbwa",
    "engabi": "ngabi", "envubu": "nvubu", "ennyonyi": "nnyonyi", "empologoma": "mpologoma",
    "ennyonyi nnyange": "nnyonyi nnyange", "engeye": "ngeye", "ensenene": "nseenene",
    "enseenene": "nseenene", "ekkobe": "kkobe", "ekkobe": "kkobe", "ekibuba": "kibuba",
}
_PROFILE_KEYS = {
    "OMUZIRO": "omuziro", "AKABBIRO": "akabbiro", "AKASOLYA": "obutaka",
    "OBUTAKA": "obutaka", "OWAKASOLYA": "omutaka", "OMUTAKA": "omutaka",
}


def _fix_ocr(line: str) -> str:
    s = " ".join(str(line).split())
    s = re.sub(r"\bMIJ\b", "MU", s)
    s = s.replace("OMIJTAKA", "OMUTAKA").replace("OMIJZIRO", "OMUZIRO")
    s = s.replace("FFIJMBE", "FFUMBE").replace("MBOGO FAMILY", "MBOGO FAMILY")
    return s.strip()


def _strip_marker(line: str) -> str:
    s = re.sub(r"^\s*(?:\d{1,2}|[A-Za-z]|[lI]{1,3})\s*[\.\):]\s+", "", line)
    s = re.sub(r"^\s*(?:\d{1,2})\s+(?=[A-Za-z])", "", s)
    return s.strip(" _.-—–|")


def clan_key(name: str) -> str:
    s = re.sub(r"\b(clan|family|ekika|kya)\b", " ", name.lower())
    s = " ".join(s.replace("’", "'").split())
    return _ALIASES.get(s, s)


def _extract_clan(header: str) -> str:
    m = re.search(r"\bMU\s+(.+?)\s+(?:FAMILY|CLAN|EKIKA)\b", header, re.I)
    if m:
        return clan_key(m.group(1))
    m = re.search(r"^\s*(.+?)\s+CLAN\b", header, re.I)
    if m:
        return clan_key(m.group(1))
    return ""


def parse_clan_screenshot(lines: list[str], filename: str = "") -> dict:
    """Classify one OCR'd card and extract its fields verbatim. Always verified:false."""
    fixed = [_fix_ocr(l) for l in lines if str(l).strip()]
    joined = "\n".join(fixed)
    up = joined.upper()
    rec: dict = {"file": filename, "type": "unknown", "clan": "", "verified": False,
                 "raw_text": joined}

    if re.search(r"\b(OMUZIRO|AKABBIRO|OWAKASOLYA|AKASOLYA|OMUBALA)\b", up):
        n_clan_hdr = sum(1 for l in fixed if re.search(r"\bCLAN\s*$", l, re.I))
        if n_clan_hdr != 1:  # multi-clan list page: keep text only, never guess which clan owns what
            rec["type"] = "reference"
            return rec
        rec["type"] = "profile"
        header = next((l for l in fixed if re.search(r"\bCLAN\b", l, re.I)), "")
        rec["clan"] = _extract_clan(header)
        in_motto = False
        motto: list[str] = []
        for l in fixed:
            m = re.match(r"^\s*([A-Za-z]+)\s*[\.\u2026:_·\-]{2,}\s*(.*)$", l)
            if m and m.group(1).upper() in _PROFILE_KEYS and m.group(2).strip():
                rec[_PROFILE_KEYS[m.group(1).upper()]] = m.group(2).strip(" .")
                in_motto = False
                continue
            if re.match(r"^\s*OMUBALA\b", l, re.I):
                in_motto = True
                rest = re.sub(r"^\s*OMUBALA\s*[\.\u2026:_·\-]*\s*", "", l, flags=re.I)
                if rest:
                    motto.append(rest)
                continue
            if in_motto:
                motto.append(l)
        if motto:
            rec["omubala"] = " ".join(motto).strip()
        return rec

    header_idx = next((i for i, l in enumerate(fixed) if "AMANNYA" in l.upper()), None)
    if header_idx is not None:
        header = fixed[header_idx]
        # header may wrap over two lines
        if header_idx + 1 < len(fixed) and not re.search(r"FAMILY|CLAN|EKIKA", header, re.I):
            header += " " + fixed[header_idx + 1]
            header_idx += 1
        hu = header.upper()
        if re.search(r"BAWALA|ABAWALA|ABAANA\s+ABAWALA", hu):
            gender = "girls"
        elif re.search(r"BALENZI|ABALENZI", hu):
            gender = "boys"
        else:
            gender = "mixed"
        rec.update(type="names", gender=gender, clan=_extract_clan(header))
        names: list[str] = []
        for l in fixed[header_idx + 1:]:
            for tok in re.split(r"\s{2,}|\t", _strip_marker(l)):
                for part in _split_names(tok):
                    if part not in names:
                        names.append(part)
        rec["names"] = names
        return rec
    if len(joined.split()) >= 6:
        rec["type"] = "reference"   # un-headed screenshot (e.g. scrolled list): raw text only
    return rec


def _split_names(chunk: str) -> list[str]:
    out = []
    # OCR joins columns with single spaces: "KAYAGA 2. KAYITAMU" -> split on markers
    for piece in re.split(r"\s+(?:\d{1,2}|[A-Z])[\.\)]\s*", " " + chunk):
        piece = _strip_marker(piece)
        for w in piece.split():
            w = w.strip(" _.,;:-—–|\"'")
            if len(w) >= 3 and re.fullmatch(r"[A-Za-z’']+", w) and w.upper() not in _HEADER_WORDS:
                out.append(w.capitalize() if w.isupper() else w)
    return out


def ocr_folder(raw_dir: Path, raw_out: Path, thresh: int = 95) -> int:
    env = dict(os.environ)
    env["YOGERA_OCR_RAW_DIR"] = str(raw_dir.resolve())
    env["YOGERA_OCR_RAW_OUT"] = str(raw_out.resolve())
    env["YOGERA_OCR_THRESH"] = str(thresh)
    proc = subprocess.run(["powershell.exe", "-NoProfile", "-Command", _PS_SCRIPT],
                          env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"clan OCR failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    m = re.search(r"OCR_DONE:(\d+)", proc.stdout)
    return int(m.group(1)) if m else 0


def build_cards(raw_out: Path, out_jsonl: Path) -> list[dict]:
    cards: list[dict] = []
    with raw_out.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                cards.append(parse_clan_screenshot(rec.get("lines") or [], rec.get("file", "")))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for c in cards:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    return cards


def aggregate_names(cards: list[dict]) -> dict[str, dict[str, list[str]]]:
    agg: dict[str, dict[str, list[str]]] = {}
    for c in cards:
        if c.get("type") != "names" or not c.get("clan"):
            continue
        slot = agg.setdefault(c["clan"], {"boys": [], "girls": [], "mixed": []})
        for n in c.get("names", []):
            if n not in slot[c["gender"]]:
                slot[c["gender"]].append(n)
    return agg


def enrich_master(master_csv: Path, cards: list[dict], names_json: Path) -> dict:
    agg = aggregate_names(cards)
    profiles = {c["clan"]: c for c in cards if c.get("type") == "profile" and c.get("clan")}
    names_json.parent.mkdir(parents=True, exist_ok=True)
    names_json.write_text(json.dumps(agg, ensure_ascii=False, indent=1), encoding="utf-8")
    stats = {"boys": 0, "girls": 0, "omutaka": 0, "obutaka": 0, "unmatched_name_clans": []}
    if not master_csv.exists():
        return stats
    with master_csv.open(encoding="utf-8", newline="") as fh:
        rdr = csv.DictReader(fh)
        fields = rdr.fieldnames or []
        rows = list(rdr)
    matched: set[str] = set()
    for row in rows:
        key = clan_key(row["clan"])
        keys = {key}
        for k in keys:
            if k in agg:
                matched.add(k)
                if agg[k]["boys"]:
                    row["boys_list"] = ", ".join(agg[k]["boys"]); stats["boys"] += 1
                if agg[k]["girls"]:
                    row["girls_list"] = ", ".join(agg[k]["girls"]); stats["girls"] += 1
            p = profiles.get(k)
            if p:
                matched.add(k)
                if p.get("omutaka") and not row.get("omutaka"):
                    row["omutaka"] = p["omutaka"]; stats["omutaka"] += 1
                if p.get("obutaka") and not row.get("obutaka"):
                    row["obutaka"] = p["obutaka"]; stats["obutaka"] += 1
                extra = []
                if p.get("akabbiro"):
                    extra.append(f"Akabbiro: {p['akabbiro']}")
                if p.get("omubala") and "Omubala" not in (row.get("notes") or ""):
                    extra.append(f"Omubala: {p['omubala']}")
                if extra:
                    row["notes"] = " | ".join(x for x in [row.get("notes", "")] + extra if x)
    stats["unmatched_name_clans"] = sorted((set(agg) | set(profiles)) - matched)
    with master_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return stats


def index_cards_into_kb(cards: list[dict], agg: dict) -> dict:
    from app.knowledge import _conn, add_document  # noqa: PLC0415

    with _conn() as conn:
        existing = {r["source"] for r in conn.execute("SELECT DISTINCT source FROM documents")}
    added = 0
    for c in cards:
        src = f"clan_shot:{c['file']}"
        if src in existing or c["type"] == "unknown":
            continue
        clan = c["clan"].title() or "Unknown"
        if c["type"] == "reference":
            title = f"Buganda clan reference screenshot ({c['file']})"
            text = f"{title}\n{c['raw_text']}"
        elif c["type"] == "names":
            lbl = {"girls": "Girls' Names (Amannya g'Abawala)",
                   "boys": "Boys' Names (Amannya g'Abalenzi)"}.get(c["gender"], "Names (Amannya)")
            title = f"{clan} Clan — {lbl}"
            text = f"{title}\n" + ", ".join(c["names"])
        else:
            title = f"{clan} Clan — Omuziro, Akabbiro, Obutaka, Owakasolya & Omubala"
            parts = [title]
            for k, lab in [("omuziro", "Omuziro (totem)"), ("akabbiro", "Akabbiro (secondary totem)"),
                           ("obutaka", "Obutaka/Akasolya (ancestral seat)"),
                           ("omutaka", "Owakasolya (clan head)"), ("omubala", "Omubala (motto)")]:
                if c.get(k):
                    parts.append(f"{lab}: {c[k]}")
            text = "\n".join(parts)
        if len(text.split()) < 6:
            continue
        add_document(title=title, text=text, source=src)
        added += 1
    return {"kb_cards_added": added}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    ap.add_argument("--raw-out", default=DEFAULT_RAW_OUT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--master", default=DEFAULT_MASTER)
    ap.add_argument("--names-json", default=DEFAULT_NAMES_JSON)
    ap.add_argument("--thresh", type=int, default=95)
    ap.add_argument("--skip-ocr", action="store_true")
    ap.add_argument("--push-kb", action="store_true")
    a = ap.parse_args()
    raw_out = Path(a.raw_out)
    if not a.skip_ocr:
        print(f"OCR'd {ocr_folder(Path(a.raw_dir), raw_out, a.thresh)} image(s) -> {raw_out}")
    elif not raw_out.exists():
        print(f"{raw_out} missing", file=sys.stderr)
        return 1
    cards = build_cards(raw_out, Path(a.out))
    types: dict[str, int] = {}
    for c in cards:
        types[c["type"]] = types.get(c["type"], 0) + 1
    print(f"Cards: {len(cards)} {types}")
    print("Master CSV:", enrich_master(Path(a.master), cards, Path(a.names_json)))
    if a.push_kb:
        print("KB:", index_cards_into_kb(cards, aggregate_names(cards)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

