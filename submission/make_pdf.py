"""Render the submission HTML to PDF directly, with no browser headers or footers.

Chrome's print dialog stamps a date on every page and the file path in the
footer. Those come from the dialog, not the document, so they cannot be removed
with CSS. Rendering through headless Chromium instead gives exact control:
displayHeaderFooter is off, backgrounds print, and margins come from the page's
own @page rule.

    python make_pdf.py
"""

import pathlib
import re
import sys

from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent

DOCS = [
    ("01_pitch.html", "Pitch.pdf", 1),
    ("02_technical_report.html", "Technical Report.pdf", 3),
    ("03_code_and_data_availability.html", "Code and Data Availability.pdf", None),
    ("04_results_and_validation.html", "Results and Validation.pdf", 5),
]


def page_count(pdf: pathlib.Path) -> int:
    """Count pages without a PDF library: /Type /Page objects in the raw file."""
    raw = pdf.read_bytes()
    n = len(re.findall(rb"/Type\s*/Page[^s]", raw))
    if n:
        return n
    m = re.search(rb"/Count\s+(\d+)", raw)
    return int(m.group(1)) if m else -1


def main():
    out_dir = HERE / "pdf"
    out_dir.mkdir(exist_ok=True)
    failures = []

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        for src, dest, limit in DOCS:
            path = HERE / src
            if not path.exists():
                print(f"  missing {src}")
                continue
            page.goto(path.as_uri(), wait_until="networkidle")
            target = out_dir / dest
            page.pdf(
                path=str(target),
                print_background=True,
                display_header_footer=False,   # no date, no file path
                prefer_css_page_size=True,     # honour the document's @page rule
            )
            n = page_count(target)
            kb = target.stat().st_size / 1024
            flag = ""
            if limit and n > limit:
                flag = f"   OVER LIMIT ({limit})"
                failures.append((dest, n, limit))
            print(f"  {dest:<34s} {n} page(s)  {kb:6.0f} KB{flag}")
        browser.close()

    print(f"\n  written to {out_dir}")
    if failures:
        print("\n  PAGE LIMITS EXCEEDED:")
        for d, n, lim in failures:
            print(f"    {d}: {n} pages, limit {lim}")
        sys.exit(1)


if __name__ == "__main__":
    main()
