## Report builder: runs every step in report_steps.py in order and writes report.md, showing each step's code
## next to the output it really produced (printed text, tables, graphs). The code on the page is the code that ran.
import contextlib
import inspect
import io
import re
import warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from health_claim_denials import real_tic as T

ROOT = T.ROOT
STEPS = Path(__file__).with_name("report_steps.py")
OUT_MD = ROOT / "report.md"
FIGS = ROOT / "reports" / "figures"


## Collects everything a step shows (text, tables, notes, graphs, function source) in the order it was produced.
class Recorder:
    ## Start with no items and an empty text buffer.
    def __init__(self):
        self.items, self.buf = [], io.StringIO()

    ## Move any printed text into the item list so later items keep their order.
    def flush(self):
        text = self.buf.getvalue()
        self.buf.seek(0)
        self.buf.truncate()
        if text.strip():
            self.items.append(("text", text.rstrip()))

    ## Show a table as a Markdown table. fmt maps a column name to a format string such as "{:.1%}".
    def show(self, df: pd.DataFrame, fmt=None):
        self.flush()
        fmt = fmt or {}
        if not isinstance(df.index, pd.RangeIndex):
            df = df.reset_index()
        cols = list(df.columns)
        lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        for row in df.astype(object).itertuples(index=False):
            cells = []
            for c, v in zip(cols, row):
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    cells.append("")
                elif c in fmt:
                    cells.append(fmt[c].format(v))
                elif isinstance(v, (int, np.integer)):
                    cells.append(str(v) if "year" in str(c) or str(c) in ("fold", "group") else f"{v:,}")
                elif isinstance(v, (float, np.floating)):
                    cells.append(f"{v:,.3f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        self.items.append(("table", "\n".join(lines)))

    ## A short plain-language finding, written from numbers computed in the step so it can never drift from the output.
    def note(self, text: str):
        self.flush()
        self.items.append(("note", text))

    ## Save the current graph as a PNG with alt text for screen readers, then close it.
    def fig_alt(self, alt: str, name: str):
        self.flush()
        FIGS.mkdir(parents=True, exist_ok=True)
        plt.gcf().savefig(FIGS / f"{name}.png", dpi=120, bbox_inches="tight", facecolor="white")
        plt.close("all")
        self.items.append(("img", f"reports/figures/{name}.png", alt))

    ## Show the real source code of project functions (so the report never shows a stale copy).
    def source(self, *objs):
        self.flush()
        for o in objs:
            path = Path(inspect.getsourcefile(o)).resolve().relative_to(ROOT).as_posix()
            self.items.append(("source", path, inspect.getsource(o).rstrip()))


## Split report_steps.py into (kind, body) cells; kind is "md" or "code".
def split_cells(text: str):
    parts = re.split(r"^# %% (md|code)[ \t]*$", text, flags=re.M)
    return [(parts[i], parts[i + 1].strip("\n")) for i in range(1, len(parts), 2)]


## Turn commented markdown lines ("# text") back into plain markdown.
def md_body(body: str) -> str:
    return "\n".join(l[2:] if l.startswith("# ") else ("" if l.strip() == "#" else l) for l in body.splitlines())


## Render one finished code cell: the code, then each output in order.
def render_cell(code: str, items) -> str:
    out = ["```python", code, "```", ""]
    for it in items:
        if it[0] == "text":
            out += ["Output:", "", "```text", it[1], "```", ""]
        elif it[0] == "table":
            out += [it[1], ""]
        elif it[0] == "note":
            out += ["> **Finding:** " + it[1], ""]
        elif it[0] == "img":
            out += [f"![{it[2]}]({it[1]})", ""]
        elif it[0] == "source":
            out += [f"Source, `{it[1]}`:", "", "```python", it[2], "```", ""]
    return "\n".join(out)


## Run every cell in one shared namespace and write the Markdown report.
def build():
    rec = Recorder()
    ns = {"show": rec.show, "note": rec.note, "fig_alt": rec.fig_alt, "source": rec.source}
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", 30)
    pieces = []
    for n, (kind, body) in enumerate(split_cells(STEPS.read_text(encoding="utf-8")), 1):
        if kind == "md":
            pieces.append(md_body(body) + "\n")
            continue
        rec.items = []
        with contextlib.redirect_stdout(rec.buf), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                exec(compile(body, f"report_steps cell {n}", "exec"), ns)
            except Exception:
                rec.flush()
                print(f"Cell {n} failed. Its code was:\n{body}")
                raise
        rec.flush()
        plt.close("all")
        pieces.append(render_cell(body, rec.items))
    ## The summary at the top is written before the numbers exist, so its key results are filled in from the finished run.
    text = "\n".join(pieces).replace("<!--KEY_RESULTS-->", ns.get("key_results_md", "(key results were not produced)"))
    OUT_MD.write_text(text, encoding="utf-8")
    print("wrote", OUT_MD, "and", len(list(FIGS.glob("*.png"))), "figures")


if __name__ == "__main__":
    build()
