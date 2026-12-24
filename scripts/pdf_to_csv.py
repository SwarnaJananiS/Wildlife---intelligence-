"""
pdf_to_csv.py — turns the Ooty grid PDF (a spreadsheet printed to PDF) back into a CSV.

The PDF splits the 14 columns over two halves (pages 1-90: first 7 columns, pages 91-180:
last 7). Long numbers overlap on the page, but each cell is stored as its own run of
characters, so we split runs where the x position jumps back or skips ahead.
Usage: python3 scripts/pdf_to_csv.py input.pdf data/raw/ooty_grid.csv
"""
import sys
import pdfplumber
import pandas as pd

def rows_from_pages(pages):
    rows = []
    for p in pages:
        lines = {}
        for c in p.chars:
            lines.setdefault(round(c["top"]), []).append(c)
        for top in sorted(lines):
            cs = lines[top]
            runs, cur, prev = [], "", None
            for c in cs:
                if prev is not None and (c["x0"] < prev["x1"] - 0.5 or c["x0"] - prev["x1"] > 3):
                    runs.append(cur); cur = ""
                cur += c["text"]; prev = c
            runs.append(cur)
            rows.append(runs)
    return rows

pdf = pdfplumber.open(sys.argv[1])
# a new column block starts on each page whose first line is a header (not a number)
starts = [k for k, p in enumerate(pdf.pages) if k == 0 or not ((p.extract_text() or "0")[:1].isdigit())]
starts = [k for k in starts if (pdf.pages[k].extract_text() or "").strip() and not (pdf.pages[k].extract_text() or "").strip().replace("_", "").isalpha() or k == 0 or len((pdf.pages[k].extract_text() or "").split("\n")) > 2]
NAMES = [["row", "col", "elevation_m", "slope_deg", "vegetation_fraction", "moisture_fraction", "wind_speed_m_s"],
         ["wind_to_deg", "latitude", "longitude", "dominant_worldcover_code", "temperature_c", "relative_humidity_pct", "precipitation_mm_day"],
         ["relative_risk_score", "risk_band"]]

def fix(r, n):
    """A row with too few cells has two touching numbers glued together: split the glued one so that
    the right part is a valid 0-1 fraction (longest left part first, like Excel's 17 digits)."""
    if len(r) != n - 1:
        return r
    for i, cell in enumerate(r):
        if cell.count(".") >= 1 and len(cell) > 12:
            for cut in range(len(cell) - 1, 3, -1):
                left, right = cell[:cut], cell[cut:]
                try:
                    if 0 <= float(right) <= 1 and float(left) >= 0 and not right.startswith(".") and len(left.replace(".", "").lstrip("0")) <= 17:
                        print(f"  fixed glued cell {cell} -> {left} | {right}")
                        return r[:i] + [left, right] + r[i + 1:]
                except ValueError:
                    pass
    return r

blocks = []
bounds = starts + [len(pdf.pages)]
for b in range(len(starts)):
    rows = rows_from_pages(pdf.pages[bounds[b]:bounds[b + 1]])
    names = NAMES[b] if b < len(NAMES) else [f"extra_{b}_{i}" for i in range(len(rows[1]))]
    body = [fix(r, len(names)) for r in rows[1:] if any(x.strip() for x in r)]
    bad = [r for r in body if len(r) != len(names)]
    print(f"block {b + 1}: pages {bounds[b] + 1}-{bounds[b + 1]}, header {rows[0]}, {len(body)} rows, {len(bad)} bad")
    if bad: print("  examples:", bad[:3])
    assert not bad, "some rows could not be split"
    blocks.append(pd.DataFrame(body, columns=names))
df = pd.concat([b.reset_index(drop=True) for b in blocks], axis=1)
for c in df.columns:
    num = pd.to_numeric(df[c], errors="coerce")
    if num.notna().mean() > 0.9:
        df[c] = num
df.to_csv(sys.argv[2], index=False)
print(df.shape)
print(df.describe(include="all").T[["count", "min", "max", "mean"]] if False else df.describe().T[["count", "min", "max", "mean"]])
for c in df.columns:
    if df[c].dtype == object: print(c, df[c].value_counts().to_dict())
