"""Render docs/report/report.html to docs/PriceLab-report.pdf with headless Chrome (or Edge).

Run from the repository root:

    .venv/Scripts/python.exe scripts/build_report.py                  # build the PDF
    .venv/Scripts/python.exe scripts/build_report.py --preview DIR    # also write page-N.png

The report is a set of fixed A4 page boxes, so the screen layout equals the print layout. Before
printing, the script loads the page with --dump-dom: a small script inside report.html records
the free space on every page and marks pages whose content overflows. The script prints that
check and the PDF's page count, and exits with status 1 if a page overflows (the PDF is still
written, so it can be inspected).

The browser is found in this order: --browser, the PRICELAB_BROWSER environment variable, the
usual Chrome and Edge install paths, then chrome / chromium / msedge on the PATH.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "docs" / "report" / "report.html"
OUTPUT = REPO / "docs" / "PriceLab-report.pdf"

PAGE_PX = (794, 1123)
"""An A4 page at 96 px per inch (210 x 297 mm), for the PNG previews."""

TIMEOUT_S = 120


def browser_candidates() -> list[Path]:
    """Usual install locations of Chrome and Edge on Windows, macOS and Linux."""
    paths: list[Path] = []
    for root in (
        os.environ.get("PROGRAMFILES"),
        os.environ.get("PROGRAMFILES(X86)"),
        os.environ.get("LOCALAPPDATA"),
    ):
        if root:
            paths.append(Path(root) / "Google" / "Chrome" / "Application" / "chrome.exe")
            paths.append(Path(root) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
    paths += [
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
    ]
    for name in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "chrome",
        "msedge",
        "microsoft-edge",
    ):
        found = shutil.which(name)
        if found:
            paths.append(Path(found))
    return paths


def find_browser(explicit: str | None) -> Path:
    for value in (explicit, os.environ.get("PRICELAB_BROWSER")):
        if value:
            path = Path(value)
            if path.is_file():
                return path
            sys.exit(f"Browser not found: {value}")
    for path in browser_candidates():
        if path.is_file():
            return path
    sys.exit(
        "Could not find Chrome or Edge. Install one, or pass --browser PATH "
        "(or set PRICELAB_BROWSER)."
    )


def run_browser(browser: Path, profile: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the browser headless with a throwaway profile (so a running browser is not touched)."""
    command = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--allow-file-access-from-files",
        f"--user-data-dir={profile}",
        *args,
    ]
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT_S,
        check=False,
    )


def layout_check(browser: Path, profile: Path, url: str) -> tuple[list[str], list[int]]:
    """Free space per page (mm, as text) and the overflowing page numbers, from the live DOM."""
    result = run_browser(browser, profile, "--virtual-time-budget=3000", "--dump-dom", url)
    dom = result.stdout
    if "data-pages=" not in dom:
        detail = result.stderr.strip()[:400]
        sys.exit(f"Could not read the rendered report (browser said: {detail})")
    free = re.findall(r'<section[^>]*data-free-mm="(-?[\d.]+)"', dom)
    match = re.search(r'data-overflow="([\d,]*)"', dom)
    overflow = [int(x) for x in match.group(1).split(",") if x] if match else []
    return free, overflow


def print_pdf(browser: Path, profile: Path, url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp.pdf")
    tmp.unlink(missing_ok=True)
    result = run_browser(
        browser,
        profile,
        "--no-pdf-header-footer",
        "--print-to-pdf-no-header",
        "--virtual-time-budget=3000",
        f"--print-to-pdf={tmp}",
        url,
    )
    for _ in range(50):  # the file can appear a moment after the process exits
        if tmp.is_file() and tmp.stat().st_size > 0:
            break
        time.sleep(0.1)
    if not tmp.is_file() or tmp.stat().st_size == 0:
        sys.exit(f"Printing to PDF failed (browser said: {result.stderr.strip()[:400]})")
    tmp.replace(output)


def pdf_page_count(path: Path) -> int:
    """Pages of a PDF written by Chrome (its page objects are not compressed)."""
    data = path.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", data))
    if pages:
        return pages
    counts = [int(c) for c in re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", data)]
    return max(counts, default=0)


def write_previews(browser: Path, profile: Path, url: str, pages: int, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for n in range(1, pages + 1):
        target = folder / f"page-{n}.png"
        target.unlink(missing_ok=True)
        run_browser(
            browser,
            profile,
            "--hide-scrollbars",
            f"--window-size={PAGE_PX[0]},{PAGE_PX[1]}",
            "--force-device-scale-factor=2",
            "--virtual-time-budget=3000",
            f"--screenshot={target}",
            f"{url}?page={n}",
        )
        print(f"  preview: {target}" if target.is_file() else f"  preview of page {n} failed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--browser", help="path to Chrome or Edge")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="PDF to write")
    parser.add_argument("--preview", type=Path, help="also write page-N.png previews into DIR")
    args = parser.parse_args()

    if not SOURCE.is_file():
        sys.exit(f"Missing {SOURCE}")
    browser = find_browser(args.browser)
    url = SOURCE.resolve().as_uri()
    print(f"Browser: {browser}")

    with tempfile.TemporaryDirectory(prefix="pricelab-report-") as profile_dir:
        profile = Path(profile_dir)
        free, overflow = layout_check(browser, profile, url)
        for n, mm in enumerate(free, start=1):
            print(f"  page {n}: {mm} mm free" + ("  <-- OVERFLOWS" if n in overflow else ""))
        print_pdf(browser, profile, url, args.output)
        pages = pdf_page_count(args.output)
        if args.preview:
            write_previews(browser, profile, url, len(free), args.preview)

    size_kb = args.output.stat().st_size / 1024
    shown = args.output.relative_to(REPO) if args.output.is_relative_to(REPO) else args.output
    print(f"Wrote {shown} ({pages} pages, {size_kb:.0f} KB)")
    if overflow:
        print(
            f"Content overflows on page(s) {', '.join(map(str, overflow))}: shorten the text "
            "or move content to another page in docs/report/report.html."
        )
        return 1
    if pages != len(free):
        print(f"Warning: the HTML has {len(free)} pages but the PDF has {pages}.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
