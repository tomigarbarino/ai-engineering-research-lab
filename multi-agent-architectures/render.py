"""Render exact matches from the captured local run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = json.loads((ROOT / "local.json").read_text(encoding="utf-8"))["summary"]
n = rows[0]["n"]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 270" role="img" aria-labelledby="title desc">',
       '<title id="title">Exact matches on eight paired local model tasks</title>',
       '<desc id="desc">Number of synthetic packets receiving both expected labels by architecture.</desc>',
       '<rect width="680" height="270" fill="#16212b"/><g font-family="sans-serif" fill="#ffffff">',
       f'<text x="22" y="32" font-size="20">Both labels correct · {n} paired packets</text>']
for i, row in enumerate(rows):
    y = 68 + i * 47
    bar = 360 * row["exact"] / n
    svg.extend([f'<text x="22" y="{y+15}" font-size="17">{row["mode"]}</text>',
                f'<rect x="160" y="{y}" width="360" height="20" fill="#324758"/>',
                f'<rect x="160" y="{y}" width="{bar}" height="20" fill="#9de0ca"/>',
                f'<text x="540" y="{y+15}" font-size="16">{row["exact"]} / {n}</text>'])
svg.append('<text x="22" y="250" font-size="14">Qwen3.5 4B · synthetic telemetry · one evaluation per packet and pattern</text></g></svg>')
(ROOT / "figure.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
