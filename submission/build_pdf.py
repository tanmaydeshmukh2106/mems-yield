"""
Build print-ready HTML from the submission Markdown.

Open each .html in Chrome and press Ctrl+P -> "Save as PDF".
Set margins to "Default" and enable "Background graphics".

A4, professional typography, tables ruled rather than boxed, page-break control
so headings do not strand at the foot of a page.
"""

import base64
import pathlib
import re
import markdown

HERE = pathlib.Path(__file__).parent

CSS = """
@page { size: A4; margin: 17mm 16mm 16mm 16mm; }

/* Force a light rendering regardless of the viewer's OS or browser theme.
   Without this, a dark-mode Chrome can invert the page at print time. */
:root { color-scheme: light only; }
html {
  -webkit-print-color-adjust: exact; print-color-adjust: exact;
  forced-color-adjust: none;
  background: #ffffff;
}
body { background: #ffffff !important; color: #16191d !important; }
@media print { html, body { background: #ffffff !important; } }

body {
  font-family: "Charter", "Georgia", "Times New Roman", serif;
  font-size: 9.4pt;
  line-height: 1.44;
  color: #16191d;
  max-width: 178mm;
  margin: 0 auto;
  padding: 0 2mm;
  hyphens: auto;
}

h1 {
  font-family: "Helvetica Neue", Arial, sans-serif;
  font-size: 17pt; line-height: 1.22;
  margin: 0 0 4.5mm 0; letter-spacing: -0.25px;
  color: #0b0d10;
}

/* the credential block sitting directly under the title */
h1 + p {
  font-size: 8.4pt; line-height: 1.65; color: #4a5158;
  text-align: left; margin: 0 0 7mm 0;
}
h2 {
  font-family: "Helvetica Neue", Arial, sans-serif;
  font-size: 11pt; margin: 6mm 0 2mm 0;
  padding-bottom: 1.1mm;
  border-bottom: 0.5pt solid #c3c9d2;
  color: #0b0d10;
  page-break-after: avoid; break-after: avoid;
}
h3 {
  font-family: "Helvetica Neue", Arial, sans-serif;
  font-size: 9.8pt; margin: 4mm 0 1.5mm 0; color: #23282f;
  page-break-after: avoid; break-after: avoid;
}
p { margin: 0 0 2.2mm 0; text-align: justify; }

strong { color: #000; font-weight: 700; }
em { color: #2a2f36; }

table {
  border-collapse: collapse;
  width: 100%;
  margin: 2.5mm 0 3.5mm 0;
  font-size: 8.5pt;
  page-break-inside: avoid; break-inside: avoid;
}
th {
  font-family: "Helvetica Neue", Arial, sans-serif;
  font-size: 7.9pt; font-weight: 600;
  text-align: left; padding: 1.5mm 2mm;
  border-bottom: 0.9pt solid #2b3038;
  border-top: 0.9pt solid #2b3038;
  background: #f4f6f8;
  letter-spacing: 0.2px;
}
td { padding: 1.35mm 2mm; border-bottom: 0.4pt solid #dde1e6; vertical-align: top; }
tr:last-child td { border-bottom: 0.9pt solid #2b3038; }
td:nth-child(n+2), th:nth-child(n+2) { text-align: right; }
td:first-child, th:first-child { text-align: left; }

code {
  font-family: "Consolas", "SF Mono", "Menlo", monospace;
  font-size: 8.2pt; background: #f2f4f6;
  padding: 0.3mm 0.9mm; border-radius: 2px; color: #1d2228;
}
pre {
  background: #f7f8fa; border: 0.4pt solid #d9dde3; border-left: 2pt solid #6b7785;
  padding: 2.5mm 3mm; margin: 3mm 0; border-radius: 2px;
  font-family: "Consolas", "SF Mono", "Menlo", monospace;
  font-size: 7.3pt; line-height: 1.34; overflow-x: auto;
  page-break-inside: avoid; break-inside: avoid;
}
pre code { background: none; padding: 0; font-size: inherit; }

blockquote {
  margin: 3mm 0; padding: 2.2mm 4mm;
  border-left: 2.2pt solid #2b3038; background: #f5f7f9;
  font-style: normal; page-break-inside: avoid; break-inside: avoid;
}
blockquote p { margin: 0; text-align: left; }
blockquote strong { color: #000; }

hr { border: none; border-top: 0.5pt solid #c3c9d2; margin: 5mm 0; }

ul, ol { margin: 0 0 2.5mm 0; padding-left: 5.5mm; }
li { margin-bottom: 1.1mm; text-align: justify; }

a { color: #1a4f7a; text-decoration: none; }

img {
  display: block; max-width: 100%; height: auto;
  margin: 2.5mm auto 1mm auto;
  border: 0.4pt solid #d9dde3; border-radius: 2px;
  page-break-inside: avoid; break-inside: avoid;
}
/* an italic line immediately after a figure is its caption */
img + em, p > img + em { display: block; }
.caption, p em:only-child {
  display: block; font-size: 7.6pt; color: #454b53;
  text-align: center; margin: 0 0 3.5mm 0; font-style: italic;
}
figure { margin: 0 0 3mm 0; page-break-inside: avoid; break-inside: avoid; }

/* the header identity block: team / mentor / repository */
.meta { font-size: 8.6pt; line-height: 1.5; color: #333a42; margin-bottom: 3mm; }
"""

HTML_SHELL = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>{css}</style></head><body>
{body}
</body></html>"""


# One-page documents are legitimately set tighter than multi-page ones.
COMPACT = """
@page { size: A4; margin: 8mm 10mm 7mm 10mm; }
table, tr, tbody { page-break-inside: auto; break-inside: auto; }
body { font-size: 7.00pt; line-height: 1.17; max-width: 196mm; }
h1 { font-size: 13pt; line-height: 1.15; margin: 0 0 2.8mm 0; }
h1 + p { font-size: 7.6pt; line-height: 1.52; margin: 0 0 4.2mm 0; }
h2 { font-size: 9pt; margin: 3.9mm 0 1.3mm 0; padding-bottom: 0.7mm; }
p { margin: 0 0 2.20mm 0; }
table { margin: 2.0mm 0 2.5mm 0; font-size: 7.3pt; }
th { font-size: 6.8pt; padding: 0.9mm 1.4mm; }
td { padding: 0.75mm 1.4mm; }
pre { font-size: 5.7pt; line-height: 1.18; padding: 1.4mm 2mm; margin: 2mm 0; }
blockquote { margin: 2mm 0; padding: 1.4mm 2.8mm; }
li { margin-bottom: 0.6mm; }
"""


REPORT = """
@page { size: A4; margin: 10mm 11mm 9mm 11mm; }
/* long tables may flow across a page break rather than jumping whole */
table, tr, tbody { page-break-inside: auto; break-inside: auto; }
body { font-size: 7.35pt; line-height: 1.23; max-width: 190mm; }
h1 { font-size: 14pt; line-height: 1.18; margin: 0 0 3mm 0; }
h1 + p { font-size: 8pt; line-height: 1.5; margin: 0 0 4.5mm 0; }
h2 { font-size: 9.6pt; margin: 5.4mm 0 1.6mm 0; padding-bottom: 0.8mm; }
h3 { font-size: 8.6pt; margin: 2.6mm 0 1.1mm 0; }
p { margin: 0 0 3.60mm 0; }
table { margin: 3.3mm 0 3.9mm 0; font-size: 7.6pt; }
th { font-size: 7pt; padding: 1.05mm 1.5mm; }
td { padding: 0.9mm 1.5mm; }
pre { font-size: 6.1pt; line-height: 1.22; padding: 1.8mm 2.4mm; margin: 2.4mm 0; }
blockquote { margin: 2.4mm 0; padding: 1.6mm 3.2mm; }
li { margin-bottom: 0.8mm; }
"""


def embed_images(html: str, base: pathlib.Path) -> str:
    """Inline every local image as a base64 data URI.

    A submitted PDF must be self-contained: if the reviewer receives an HTML or
    prints from a different directory, relative image paths break silently and
    the figures vanish. Inlining makes that impossible.
    """
    def repl(m):
        src = m.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return m.group(0)
        path = (base / src).resolve()
        if not path.exists():
            print(f"  ! missing image: {src}")
            return m.group(0)
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return m.group(0).replace(src, f"data:{mime};base64,{b64}")

    return re.sub(r'<img[^>]*src="([^"]+)"', repl, html)


RESULTS = """
@page { size: A4; margin: 11mm 12mm 10mm 12mm; }
table, tr, tbody, pre { page-break-inside: auto; break-inside: auto; }
body { font-size: 7.50pt; line-height: 1.27; max-width: 186mm; }
h1 { font-size: 14pt; line-height: 1.18; margin: 0 0 3.2mm 0; }
h1 + p { font-size: 8.2pt; line-height: 1.55; margin: 0 0 5mm 0; }
h2 { font-size: 9.8pt; margin: 4.2mm 0 1.8mm 0; padding-bottom: 0.9mm; }
p { margin: 0 0 2.00mm 0; }
table { margin: 2.8mm 0 3.4mm 0; font-size: 7.7pt; }
th { font-size: 7.1pt; padding: 1.05mm 1.5mm; }
td { padding: 0.95mm 1.5mm; }
pre { font-size: 7.0pt; line-height: 1.26; padding: 2mm 2.6mm; margin: 2.6mm 0; }
img { max-height: 46mm; width: auto; margin: 3.2mm auto 1.2mm auto; }
p em:only-child { font-size: 7.3pt; margin-bottom: 3.4mm; }
blockquote { margin: 2.4mm 0; padding: 1.7mm 3.2mm; }
li { margin-bottom: 0.9mm; }
"""


def convert(md_path: pathlib.Path) -> pathlib.Path:
    text = md_path.read_text(encoding="utf-8")
    if "pitch" in md_path.name:
        css = CSS + COMPACT
    elif "technical_report" in md_path.name:
        css = CSS + REPORT
    elif "results_and_validation" in md_path.name:
        css = CSS + RESULTS
    else:
        css = CSS
    html = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list"],
    )
    html = embed_images(html, md_path.parent)
    title = re.sub(r"[#*]", "", text.splitlines()[0]).strip()
    out = md_path.with_suffix(".html")
    out.write_text(HTML_SHELL.format(title=title, css=css, body=html),
                   encoding="utf-8")
    return out


if __name__ == "__main__":
    for md in sorted(HERE.glob("*.md")):
        out = convert(md)
        kb = out.stat().st_size / 1024
        print(f"  {md.name:<42s} -> {out.name}  ({kb:.0f} KB)")
    print("\nOpen each .html in Chrome, Ctrl+P, 'Save as PDF'.")
    print("Margins: Default.  Enable 'Background graphics'.")
