#!/usr/bin/env python3
"""Ingest Buganda Kingdom clans (leader, totem, motto) and cultural reference pages.

    python -m corpus.ingest_clans --push-kb
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from .ingest_web import UA, crawl_delay, robots_for
from .pipeline import print_stats, process, write_segments
from .text_extract import Segment

DEFAULT_URL = "https://buganda.or.ug/clans/"
DEFAULT_CULTURAL_URLS = [
    "https://buganda.or.ug/history-of-buganda/",
    "https://www.achieveglobalsafaris.com/clans-of-buganda/",
]
_NAV_STOP = {"skip to content", "quick links", "book a safari", "home", "language", "to top"}
_CLAN_ALIASES = {
    "mutima muyanja": "mutima omuyanja",
    "nnamungoona": "namungoona",
    "nakinsige": "nnyonyi nakinsige",
}
_CSV_FIELDS = [
    "clan", "omuziro_en", "boys_list", "girls_list",
    "omutaka", "obutaka", "have_photo", "notes",
]


def _norm_clan(name: str) -> str:
    s = re.sub(r"\s+clan$", "", " ".join(name.lower().split()))
    return _CLAN_ALIASES.get(s, s)


def parse_clans_html(raw_html: str, base_url: str = DEFAULT_URL) -> tuple[str, list[dict]]:
    """Parse intro text and <a class="card-clan"> clan cards from Buganda clans HTML."""
    soup = BeautifulSoup(raw_html, "html.parser")
    intro = ""
    for p in soup.find_all("p"):
        txt = " ".join(p.get_text(" ", strip=True).split())
        if "Abataka" in txt or "more than 50 clans" in txt:
            intro = txt
            break

    clans: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for card in soup.select("a.card-clan"):
        h4 = card.find("h4")
        name = " ".join(h4.get_text(" ", strip=True).split()) if h4 else ""
        if not name:
            continue
        href = (card.get("href") or "").strip()
        url = urljoin(base_url, href) if href else ""
        if (name, url) in seen:
            continue
        seen.add((name, url))

        leader = ""
        totem = ""
        extras: list[tuple[str, str]] = []
        dl = card.find("dl")
        if dl:
            for dt in dl.find_all("dt"):
                dd = dt.find_next_sibling("dd")
                label = " ".join(dt.get_text(" ", strip=True).split())
                val = " ".join(dd.get_text(" ", strip=True).split()) if dd else ""
                if not val:
                    continue
                low = label.lower()
                if low == "clan leader":
                    leader = val
                elif low == "totem":
                    totem = val
                else:
                    extras.append((label, val))

        motto_el = card.select_one("p.card-clan-motto")
        motto = " ".join(motto_el.get_text(" ", strip=True).split()) if motto_el else ""

        lines = [name]
        if leader:
            lines.append(f"Clan leader: {leader}")
        if totem:
            lines.append(f"Totem: {totem}")
        for label, val in extras:
            lines.append(f"{label}: {val}")
        if motto:
            lines.append(f"Clan motto: {motto}")
        if url:
            lines.append(f"Source: {url}")

        clans.append({
            "name": name,
            "leader": leader,
            "totem": totem,
            "motto": motto,
            "url": url,
            "text": "\n".join(lines),
            "verified": False,
        })
    return intro, clans


def parse_cultural_article_html(raw_html: str, url: str = "") -> dict:
    """Extract clean article prose/headings from a Buganda history or clans reference page."""
    soup = BeautifulSoup(raw_html, "html.parser")
    h1 = soup.find("h1")
    title = " ".join(h1.get_text(" ", strip=True).split()) if h1 else ""
    if not title and soup.title:
        title = " ".join(soup.title.get_text(" ", strip=True).split())
    title = title or url

    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg", "button"]):
        tag.decompose()

    container = soup.select_one(".entry-content") or soup.find("article") or soup.find("main") or soup.body or soup
    blocks: list[str] = []
    seen: set[str] = set()
    for el in container.find_all(["h2", "h3", "h4", "p", "li"]):
        txt = " ".join(el.get_text(" ", strip=True).split())
        if not txt:
            continue
        if txt.startswith("Bulange House") or txt == "Office of the Kabaka":
            break
        if txt.lower() in _NAV_STOP:
            continue
        word_count = len(txt.split())
        is_heading = el.name in {"h2", "h3", "h4"}
        if (is_heading and word_count < 2) or (not is_heading and word_count < 3):
            continue
        if txt in seen:
            continue
        seen.add(txt)
        blocks.append(txt)

    return {
        "title": title,
        "url": url,
        "text": "\n\n".join(blocks),
        "verified": False,
    }


def fetch_clans(url: str = DEFAULT_URL) -> tuple[str, list[dict]]:
    """Obey robots.txt and fetch Buganda Kingdom clans page."""
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        parser = robots_for(client, url, {})
        if not parser.can_fetch(UA, url):
            raise PermissionError(f"robots.txt disallows {url}")
        resp = client.get(url, headers={"User-Agent": UA})
        resp.raise_for_status()
        return parse_clans_html(resp.text, base_url=url)


def fetch_cultural_pages(urls: list[str]) -> list[dict]:
    """Obey robots.txt + Crawl-delay and fetch cultural reference pages."""
    cache: dict = {}
    last_host_fetch: dict[str, float] = {}
    pages: list[dict] = []
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        for url in urls:
            parser = robots_for(client, url, cache)
            if not parser.can_fetch(UA, url):
                raise PermissionError(f"robots.txt disallows {url}")
            host = urlparse(url).netloc
            delay = crawl_delay(parser, 2.0)
            if host in last_host_fetch:
                wait = delay - (time.monotonic() - last_host_fetch[host])
                if wait > 0:
                    time.sleep(wait)
            resp = client.get(url, headers={"User-Agent": UA})
            resp.raise_for_status()
            last_host_fetch[host] = time.monotonic()
            parsed = parse_cultural_article_html(resp.text, url=url)
            if parsed["text"]:
                pages.append(parsed)
    return pages


def save_and_ingest_clans(
    intro: str,
    clans: list[dict],
    *,
    url: str = DEFAULT_URL,
    raw_out: Path = Path("clans/buganda_clans.jsonl"),
    seg_name: str = "clans",
) -> dict:
    """Write raw clans JSONL and run corpus.pipeline.process into segments/clans.jsonl."""
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    with raw_out.open("w", encoding="utf-8") as fh:
        for clan in clans:
            fh.write(json.dumps(clan, ensure_ascii=False) + "\n")

    segments: list[Segment] = []
    if intro:
        segments.append(Segment(intro, "web:buganda.or.ug", "handbook", url))
    for clan in clans:
        segments.append(Segment(clan["text"], "web:buganda.or.ug", "handbook", clan["url"] or url))

    kept, stats = process(segments, min_words=8, keep_mixed=True)
    seg_path = write_segments(seg_name, kept)
    print_stats("Buganda clans ingest", stats, seg_path)
    return {
        "clans_parsed": len(clans),
        "raw_path": str(raw_out),
        "segment_path": str(seg_path),
        "process_stats": stats,
    }


def index_clans_into_kb(intro: str, clans: list[dict], url: str = DEFAULT_URL) -> dict:
    """Idempotently add the clans overview and per-clan cards to the FTS5 KB."""
    from app.knowledge import _conn, add_document  # noqa: PLC0415

    with _conn() as conn:
        existing = {
            r["source"] for r in conn.execute("SELECT DISTINCT source FROM documents").fetchall()
        }

    added = 0
    ov_src = f"web:{url}"
    if clans and ov_src not in existing:
        lines = []
        if intro:
            lines.append(intro)
        for c in clans:
            item = f"- {c['name']}: Clan leader {c['leader']}; Totem {c['totem']}"
            if c.get("motto"):
                item += f"; Motto: {c['motto']}"
            lines.append(item)
        add_document(
            title="Buganda Kingdom Clans Overview (Ebika bya Buganda)",
            text="\n".join(lines),
            source=ov_src,
        )
        existing.add(ov_src)
        added += 1

    for c in clans:
        src = f"web:{c['url']}" if c.get("url") else f"web:{url}#{c['name']}"
        if src in existing:
            continue
        add_document(
            title=f"{c['name']} — Buganda Kingdom",
            text=c["text"],
            source=src,
        )
        existing.add(src)
        added += 1

    return {"kb_documents_added": added}


def save_and_index_cultural_pages(
    pages: list[dict],
    *,
    raw_out: Path = Path("clans/buganda_cultural_pages.jsonl"),
    push_kb: bool = True,
) -> dict:
    """Save cultural pages JSONL and idempotently index them into the FTS5 KB."""
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    with raw_out.open("w", encoding="utf-8") as fh:
        for page in pages:
            fh.write(json.dumps(page, ensure_ascii=False) + "\n")

    added = 0
    if push_kb and pages:
        from app.knowledge import _conn, add_document  # noqa: PLC0415

        with _conn() as conn:
            existing = {
                r["source"] for r in conn.execute("SELECT DISTINCT source FROM documents").fetchall()
            }
        for page in pages:
            src = f"web:{page['url']}"
            if src in existing:
                continue
            host = urlparse(page["url"]).netloc
            add_document(
                title=f"{page['title']} ({host})" if host else page["title"],
                text=page["text"],
                source=src,
            )
            existing.add(src)
            added += 1

    return {
        "pages_saved": len(pages),
        "words": sum(len(p["text"].split()) for p in pages),
        "kb_pages_added": added,
    }


def merge_clan_csv(
    csv_path: Path,
    clans_jsonl: Path,
    master_out: Path,
) -> tuple[list[dict], dict]:
    """Enrich master 52-clan CSV with attested Omutaka leaders and mottos."""
    by_key: dict[str, dict] = {}
    if clans_jsonl.exists():
        with clans_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    by_key[_norm_clan(rec.get("name", ""))] = rec

    enriched: list[dict] = []
    filled_omutaka = 0
    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        for raw in csv.DictReader(fh):
            row = {k: (raw.get(k) or "").strip() for k in _CSV_FIELDS}
            if not row["clan"]:
                continue
            match = by_key.get(_norm_clan(row["clan"]))
            if match:
                if not row["omutaka"] and match.get("leader"):
                    row["omutaka"] = match["leader"]
                    filled_omutaka += 1
                if not row["notes"] and match.get("motto"):
                    row["notes"] = f"Omubala: {match['motto']}"
            enriched.append(row)

    master_out.parent.mkdir(parents=True, exist_ok=True)
    with master_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(enriched)

    return enriched, {
        "rows": len(enriched),
        "filled_omutaka": filled_omutaka,
        "master_csv": str(master_out),
    }


def index_clan_csv_into_kb(rows: list[dict], source_tag: str = "clans/needed.csv") -> dict:
    """Idempotently add the 52-clan master table and per-clan totem cards to FTS5 KB."""
    from app.knowledge import _conn, add_document  # noqa: PLC0415

    with _conn() as conn:
        existing = {
            r["source"] for r in conn.execute("SELECT DISTINCT source FROM documents").fetchall()
        }

    added = 0
    master_src = f"csv:{source_tag}#master"
    if rows and master_src not in existing:
        master_lines = []
        for r in rows:
            line = f"- {r['clan']} Clan — Totem (Omuziro): {r['omuziro_en']}"
            if r.get("omutaka"):
                line += f" | Clan leader (Omutaka): {r['omutaka']}"
            master_lines.append(line)
        add_document(
            title="Buganda 52 Clans and English Totems Master Table (Ebika n'Emiziro)",
            text="\n".join(master_lines),
            source=master_src,
        )
        existing.add(master_src)
        added += 1

    for r in rows:
        slug = re.sub(r"[^a-z0-9]+", "-", r["clan"].lower()).strip("-")
        src = f"csv:{source_tag}#{slug}"
        if src in existing:
            continue
        lines = [
            f"{r['clan']} Clan",
            f"Totem (Omuziro): {r['omuziro_en']}",
        ]
        if r.get("omutaka"):
            lines.append(f"Clan leader (Omutaka): {r['omutaka']}")
        if r.get("obutaka"):
            lines.append(f"Ancestral seat (Obutaka): {r['obutaka']}")
        if r.get("notes"):
            lines.append(r["notes"])
        add_document(
            title=f"{r['clan']} Clan — Totem: {r['omuziro_en']}",
            text="\n".join(lines),
            source=src,
        )
        existing.add(src)
        added += 1

    return {"kb_csv_docs_added": added}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--raw-out", default="clans/buganda_clans.jsonl")
    ap.add_argument("--out", default="clans")
    ap.add_argument("--extra-urls", nargs="*", default=DEFAULT_CULTURAL_URLS)
    ap.add_argument("--no-extra-urls", action="store_true")
    ap.add_argument("--cultural-out", default="clans/buganda_cultural_pages.jsonl")
    ap.add_argument("--clan-csv", default="clans/needed.csv")
    ap.add_argument("--master-csv-out", default="clans/clans_master.csv")
    ap.add_argument("--csv-only", action="store_true")
    ap.add_argument("--push-kb", action="store_true")
    args = ap.parse_args()

    if not args.csv_only:
        intro, clans = fetch_clans(args.url)
        if not clans:
            print("No clans parsed from page.", file=sys.stderr)
            return 1

        res = save_and_ingest_clans(
            intro,
            clans,
            url=args.url,
            raw_out=Path(args.raw_out),
            seg_name=args.out,
        )
        print(f"Parsed {res['clans_parsed']} clan(s) -> {res['raw_path']}")
        if args.push_kb:
            kb_res = index_clans_into_kb(intro, clans, url=args.url)
            print(f"KB indexed: {kb_res}")

        if not args.no_extra_urls and args.extra_urls:
            pages = fetch_cultural_pages(args.extra_urls)
            cult_res = save_and_index_cultural_pages(
                pages,
                raw_out=Path(args.cultural_out),
                push_kb=args.push_kb,
            )
            print(f"Cultural pages: {cult_res} -> {args.cultural_out}")

    clan_csv = Path(args.clan_csv)
    if clan_csv.exists():
        rows, csv_stats = merge_clan_csv(clan_csv, Path(args.raw_out), Path(args.master_csv_out))
        print(f"Clan CSV merged: {csv_stats}")
        if args.push_kb:
            kb_csv_res = index_clan_csv_into_kb(rows, source_tag=str(clan_csv).replace("\\", "/"))
            print(f"KB CSV indexed: {kb_csv_res}")
    elif args.csv_only:
        print(f"--csv-only set but {clan_csv} does not exist.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
