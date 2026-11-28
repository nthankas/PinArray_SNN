"""Output of the evaluation: aligned tables, and files in outputs/report/ that name the experiments
they came from and the code commit ("+" = uncommitted changes), figures in a footer, tables as fields."""
from __future__ import annotations

import csv
import json

from models.train import code_version
from sim.config import resolve
from sim.plotstyle import MUTED, plt

REPORT = resolve("outputs/report")
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#8e5bd0", "#b8860b")


def table(header, rows) -> str:
    """Cells as aligned text, the first column left-aligned."""
    cells = [[str(c) for c in row] for row in [header, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    return "\n".join("  ".join(c.rjust(w) if i else c.ljust(w) for i, (c, w) in enumerate(zip(row, widths))) for row in cells)


def save(name: str, content, experiments) -> None:
    """Write a figure, a dict (JSON) or a list of dicts (CSV) to outputs/report/name."""
    code = code_version()
    src = {"source_experiments": " ".join(experiments),
           "source_commit": f"{code['commit']}{'+' if code['uncommitted_changes'] else ''}"}
    path = REPORT / name
    REPORT.mkdir(parents=True, exist_ok=True)
    if isinstance(content, dict):
        path.write_text(json.dumps({**src, **content}, indent=2), encoding="utf-8")
    elif isinstance(content, list):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in content for k in row)) + list(src))
            writer.writeheader()
            writer.writerows({**row, **src} for row in content)
    else:
        content.text(0.995, 0.002, f"{src['source_experiments']} | commit {src['source_commit']}", ha="right",
                     va="bottom", fontsize=6.5, color=MUTED)
        content.savefig(path)
        plt.close(content)
    print(f"-> {path}")
