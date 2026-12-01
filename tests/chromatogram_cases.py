"""The real chromatograms of ``data/chromatograms`` and what the fit should return on them (``cases.toml``).

    python tests/chromatogram_cases.py               # the expectations, one row per expected peak
    python tests/chromatogram_cases.py --report      # fit each: expected / found, R2, pass / fail
    python tests/chromatogram_cases.py --plot DIR    # one figure per expectation (requires matplotlib)
    python tests/chromatogram_cases.py --html FILE   # a self-contained html report with all the plots
    python tests/chromatogram_cases.py -k sloped ... # only the expectations whose id contains "sloped"

``data/chromatograms/<file>.npz``: a unit mass chromatogram (``t``, ``y``), +- 60 s around a group of peaks
(``source["group_window"]``), the peaks the detection found in it (``rt``, ``start``, ``stop``, ``prominence``)
and ``source`` (json: run, mass, where the data come from). ``cases.toml`` documents its fields.
"""

from __future__ import annotations

import json
import sys
import textwrap
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import peaxart as px
from peaxart.shapes import peak_shape

DATA = Path(__file__).parent / "data" / "chromatograms"
CASES = DATA / "cases.toml"

PRESETS = {
    "default": {},
    "old": {
        "add_seeds": False,
        "sigma_bounds": (0.2, 2.0),
        "valley_split": None,
        "baseline_max_factor": None,
        "peak_shape": "pap_papai",
        "background": "constant",
    },
}
"""Named configs of ``cases.toml``. ``old``: the fit before the fixes (no added seeds, the sigma bounds of the HR
extraction, groups not split, the baseline bound rising with the refits, Pap-Papai peaks, a constant baseline)."""
OLD = PRESETS["old"]


def load(name: str) -> dict:
    """The chromatogram ``<name>.npz``: its arrays, and ``source`` decoded."""
    with np.load(DATA / f"{name}.npz") as d:
        case = {k: d[k] for k in d.files}
    case["source"] = json.loads(str(case["source"]))
    case["name"] = name
    return case


def fit(case: dict, y=None, **config) -> pd.DataFrame:
    return px.fit_chromatogram(
        case["t"],
        case["y"] if y is None else y,
        case["rt"],
        case["start"],
        case["stop"],
        px.ChromatogramFitConfig(**config),
    )


_FITS: dict[str, pd.DataFrame] = {}


def fit_file(name: str, **config) -> pd.DataFrame:
    """:func:`fit` of the chromatogram ``name``, cached by name and config (the tests share the fits; a copy)."""
    key = json.dumps([name, config], sort_keys=True, default=str)
    if key not in _FITS:
        _FITS[key] = fit(load(name), **config)
    return _FITS[key].copy()


def in_window(fitted: pd.DataFrame, window) -> pd.DataFrame:
    lo, hi = window
    return fitted[(fitted["rt"] >= lo) & (fitted["rt"] <= hi)]


def model(t, fitted: pd.DataFrame) -> np.ndarray:
    """Background (:func:`peaxart.peak_background`) + the fitted peaks, with the peak function of the fit."""
    shape = peak_shape(fitted.attrs.get("peak_shape", "pap_papai"))
    return px.peak_background(t, fitted) + sum(
        (shape.value(t, p.shape_height, p.shape_rt, p.rt_sigma, p.rt_tailing) for p in fitted.itertuples()),
        np.zeros(len(t)),
    )


def window_r2(case: dict, fitted: pd.DataFrame, window) -> float:
    """R2 of :func:`model` of the fitted peaks in ``window`` over ``window`` (NaN if none)."""
    lo, hi = window
    w = (case["t"] >= lo) & (case["t"] <= hi)
    t, y = case["t"][w], case["y"][w]
    mine = in_window(fitted, window)
    if mine.empty:
        return float("nan")
    return float(1 - np.sum((y - model(t, mine)) ** 2) / np.sum((y - y.mean()) ** 2))


# --- the expectations ----------------------------------------------------------------------------------------------


@dataclass
class Peak:
    rt: float
    tol: float
    area: float | None = None
    area_rtol: float = 0.05


@dataclass
class Expectation:
    file: str
    config: dict
    config_label: str
    window: tuple[float, float] | None = None
    n: int | None = None
    r2_min: float | None = None
    r2_max: float | None = None
    peaks: list[Peak] = field(default_factory=list)
    absent: list[Peak] = field(default_factory=list)
    main: Peak | None = None
    status: str = "pass"
    reason: str = ""
    note: str = ""

    @property
    def id(self) -> str:
        return f"{self.file}[{self.config_label}]" + ("-xfail" if self.status == "xfail" else "")


def _config(spec) -> tuple[dict, str]:
    if isinstance(spec, str):
        return dict(PRESETS[spec]), spec
    spec = dict(spec)
    preset = spec.pop("preset", "default")
    label = ",".join(f"{k}={v}" for k, v in spec.items())
    if preset != "default":
        label = f"{preset}+{label}" if label else preset
    return {**PRESETS[preset], **spec}, label or "default"


def _peaks(items, tol: float) -> list[Peak]:
    return [Peak(float(p), tol) if isinstance(p, int | float) else Peak(**{"tol": tol, **p}) for p in items]


def expectations(path: Path = CASES) -> list[Expectation]:
    """The expectations of ``cases.toml``, a list of configs expanded (one expectation each)."""
    out = []
    for entry in tomllib.loads(path.read_text())["expect"]:
        entry = dict(entry)
        configs = entry.pop("config", "default")
        tol = entry.pop("tol", 0.5)
        peaks, absent = _peaks(entry.pop("peaks", []), tol), _peaks(entry.pop("absent", []), tol)
        main = _peaks([entry.pop("main")], tol)[0] if "main" in entry else None
        if "window" in entry:
            entry["window"] = tuple(entry["window"])
        for spec in configs if isinstance(configs, list) else [configs]:
            config, label = _config(spec)
            out.append(Expectation(config=config, config_label=label, peaks=peaks, absent=absent, main=main, **entry))
    return out


def table(exps: list[Expectation] | None = None) -> pd.DataFrame:
    """The expectations, one row per expected peak (``kind``: peak, absent, main; one row ``-`` if none)."""
    rows = []
    for e in exps or expectations():
        common = {
            "file": e.file,
            "config": e.config_label,
            "status": e.status,
            "n": e.n,
            "r2_min": e.r2_min,
            "r2_max": e.r2_max,
        }
        peaks = (
            [("peak", p) for p in e.peaks] + [("absent", p) for p in e.absent] + ([("main", e.main)] if e.main else [])
        )
        for kind, p in peaks or [("-", None)]:
            rows.append(
                {
                    **common,
                    "kind": kind,
                    "rt": p and p.rt,
                    "tol": p and p.tol,
                    "area": p and p.area,
                    "note": e.reason or e.note,
                }
            )
    return pd.DataFrame(rows).astype({"n": "Int64"})


# --- the check -----------------------------------------------------------------------------------------------------


@dataclass
class Result:
    expectation: Expectation
    case: dict
    fitted: pd.DataFrame  # all the fitted peaks of the chromatogram
    window: tuple[float, float]
    r2: float
    checks: pd.DataFrame  # one row per check: what, expected, found, ok
    failures: list[str]

    @property
    def mine(self) -> pd.DataFrame:
        return in_window(self.fitted, self.window)

    @property
    def outcome(self) -> str:
        """ok, FAIL (a pass expectation not met), xfail (a known problem, still there), XPASS (fixed)."""
        if self.expectation.status == "xfail":
            return "XPASS" if not self.failures else "xfail"
        return "FAIL" if self.failures else "ok"


def _nearest(fitted: pd.DataFrame, rt: float):
    if fitted.empty:
        return None
    return fitted.iloc[int(np.argmin(np.abs(fitted["rt"].to_numpy() - rt)))]


def evaluate(e: Expectation) -> Result:
    """Fit the chromatogram of ``e`` and check it against ``e``."""
    case = load(e.file)
    window = e.window or tuple(case["source"]["group_window"])
    fitted = fit_file(e.file, **e.config)
    mine = in_window(fitted, window)
    r2 = window_r2(case, fitted, window)
    rows = []

    def check(what, expected, found, ok):
        rows.append({"check": what, "expected": expected, "found": found, "ok": bool(ok)})

    if e.n is not None:
        check("n", e.n, len(mine), len(mine) == e.n)
    for p in e.peaks:
        near = _nearest(mine, p.rt)
        found = None if near is None else round(float(near["rt"]), 2)
        check(f"peak {p.rt}", f"±{p.tol}", found, near is not None and abs(near["rt"] - p.rt) <= p.tol)
        if p.area is not None:
            area = None if near is None else float(near["area"])
            check(
                f"area {p.rt}",
                f"{p.area:.4g} ±{p.area_rtol:.0%}",
                area and f"{area:.4g}",
                area is not None and abs(area / p.area - 1) <= p.area_rtol,
            )
    for p in e.absent:
        near = _nearest(mine, p.rt)
        found = None if near is None else round(float(near["rt"]), 2)
        check(f"absent {p.rt}", f"none ±{p.tol}", found, near is None or abs(near["rt"] - p.rt) > p.tol)
    if e.main is not None:
        top = None if mine.empty else mine.loc[mine["height"].idxmax()]
        found = None if top is None else round(float(top["rt"]), 2)
        check(
            f"main {e.main.rt}", f"±{e.main.tol}", found, top is not None and abs(top["rt"] - e.main.rt) <= e.main.tol
        )
    if e.r2_min is not None:
        check("r2 >", e.r2_min, round(r2, 4), r2 > e.r2_min)
    if e.r2_max is not None:
        check("r2 <", e.r2_max, round(r2, 4), r2 < e.r2_max)
    checks = pd.DataFrame(rows, columns=["check", "expected", "found", "ok"])
    failures = [f"{r.check}: expected {r.expected}, found {r.found}" for r in checks.itertuples() if not r.ok]
    if failures:
        failures.append(f"fitted in {window}: {np.round(mine['rt'].to_numpy(), 2).tolist()}")
    return Result(e, case, fitted, window, r2, checks, failures)


# --- report and plots ----------------------------------------------------------------------------------------------


def report(exps: list[Expectation]) -> pd.DataFrame:
    rows = []
    for e in exps:
        r = evaluate(e)
        outcome = r.outcome
        print(f"\n{outcome:5s} {e.id}  n={len(r.mine)}  R2={r.r2:.4f}  {e.reason or e.note}")
        print(r.checks.to_string(index=False))
        rows.append({"id": e.id, "outcome": outcome, "n": len(r.mine), "r2": round(r.r2, 4)})
    return pd.DataFrame(rows)


def plot(r: Result, ax=None, margin: float = 10.0, title: bool = True):
    """The chromatogram around the window, the fit (total, peaks, background), the expected rts (green: found, red:
    not; grey hatched: should be absent) and the window (dotted)."""
    import matplotlib.pyplot as plt

    e, case = r.expectation, r.case
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    lo, hi = r.window
    span = [lo - margin, hi + margin]
    for p in [*e.peaks, *e.absent, *([e.main] if e.main else [])]:
        span = [min(span[0], p.rt - p.tol - 2), max(span[1], p.rt + p.tol + 2)]
    w = (case["t"] >= span[0]) & (case["t"] <= span[1])
    t, y = case["t"][w], case["y"][w]
    ax.plot(t, y, ".", ms=2.5, color="#333333", label="data")
    mine = r.mine
    if not mine.empty:
        shape = peak_shape(mine.attrs.get("peak_shape", "pap_papai"))
        background = px.peak_background(t, mine)
        ax.plot(t, background, color="#8a8a8a", lw=1, label="background")
        for p in mine.itertuples():
            ax.plot(
                t,
                background + shape.value(t, p.shape_height, p.shape_rt, p.rt_sigma, p.rt_tailing),
                color="#1f77b4",
                lw=0.8,
                alpha=0.6,
            )
        ax.plot(t, model(t, mine), color="#d95f02", lw=1.4, label="fit")
        ax.plot(mine["rt"], mine["height"] + mine["baseline"], "v", color="#d95f02", ms=5)
    ok = dict(zip(r.checks["check"], r.checks["ok"], strict=True))
    for p in e.peaks:
        ax.axvspan(p.rt - p.tol, p.rt + p.tol, color="#2e7d32" if ok[f"peak {p.rt}"] else "#c62828", alpha=0.2, lw=0)
    for p in e.absent:
        ax.axvspan(p.rt - p.tol, p.rt + p.tol, facecolor="none", edgecolor="#8a8a8a", hatch="//", lw=0)
    if e.main is not None:
        ax.axvspan(
            e.main.rt - e.main.tol,
            e.main.rt + e.main.tol,
            color="#2e7d32" if ok[f"main {e.main.rt}"] else "#c62828",
            alpha=0.2,
            lw=0,
        )
    for x in r.window:
        ax.axvline(x, color="#8a8a8a", ls=":", lw=1)
    if title:
        note = textwrap.fill(e.reason or e.note, 130)
        ax.set_title(f"{r.outcome}  {e.id}   n={len(mine)}  R2={r.r2:.4f}\n{note}", loc="left", fontsize=9)
    inside = (t >= lo) & (t <= hi)
    if inside.any():  # scaled on the window: a large peak just outside it would flatten it
        top = max(y[inside].max(), model(t[inside], mine).max() if not mine.empty else 0)
        ax.set_ylim(min(0, y[inside].min()) - 0.03 * top, 1.1 * top)
    ax.set_xlabel("rt (s)")
    ax.set_xlim(*span)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    return ax


def sections(path: Path = CASES) -> dict[str, tuple[str, list[str]]]:
    """The ``# --- title ---`` comment block of ``cases.toml`` above each file: {file: (title, paragraphs)}."""
    out, title, text, header = {}, None, [], False
    for line in path.read_text().splitlines():
        if line.startswith("# ---"):
            title, text, header = line.strip("# -"), [], True
        elif line.startswith("#") and header:
            text.append(line[1:].strip())
        elif line.startswith("[[expect]]"):
            header = False
        elif line.startswith("file = ") and title:
            paragraphs = [" ".join(p.split("\n")) for p in "\n".join(text).split("\n\n") if p.strip()]
            out.setdefault(tomllib.loads(line)["file"], (title, paragraphs))
    return out


_CSS = """
/* VOICE work: a test report read by the people who fit chromatograms
   IDEA a lab run sheet: one tally of every expectation, then each chromatogram with its plot and checks
   PICTURE the tally: one cell per expectation, grouped by case, coloured by outcome, each a link to its plot
   COLOUR land #fbfbf2 ground, ink #13242e; ok sea #1f7a99, known problem brown #a8551b, failure magenta #d6127e
   TYPE Overpass 800 + Overpass
   LAYOUT laptop: title and counts left, tally right; then full-width cards, plot beside its checks. phone: stacked */
:root{color-scheme:light dark;--bg:light-dark(#fbfbf2,#0d1c24);--ink:light-dark(#13242e,#e6eef0);
--muted:light-dark(#5b6b73,#9fb1b8);--rule:light-dark(#dcdccf,#24404d);--panel:light-dark(#ffffff,#132a35);
--ok:light-dark(#1f7a99,#5cb8d6);--xfail:light-dark(#a8551b,#e08a4c);--fail:light-dark(#d6127e,#ff5cae)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{background:var(--bg);color:var(--ink);font:16px/1.55 Overpass,system-ui,sans-serif;margin:0;overflow-x:clip}
.band{padding-block:clamp(24px,3.5vw,48px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));
padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1240px;margin:0 auto}
h1{font-weight:800;font-size:clamp(32px,4.4vw,48px);line-height:1.05;letter-spacing:-.02em;margin:0 0 12px}
h2{font-weight:800;font-size:26px;line-height:1.15;letter-spacing:-.01em;margin:0 0 10px}
.top{display:grid;gap:32px;grid-template-columns:minmax(0,1fr)}
@media(min-width:960px){.top{grid-template-columns:minmax(0,5fr) minmax(0,7fr);align-items:start}}
.lede{font-size:18px;max-width:60ch;margin:0 0 18px}
.counts{display:flex;flex-wrap:wrap;gap:10px 28px;margin:0 0 18px}
.counts div{display:flex;flex-direction:column}
.counts b{font-size:40px;font-weight:800;line-height:1;font-variant-numeric:tabular-nums}
.counts span{color:var(--muted);font-size:14px}
.meta{color:var(--muted);font-size:14px;margin:0}
code{font-size:14px;overflow-wrap:anywhere}
.tally{background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:16px 18px}
.trow{display:grid;grid-template-columns:minmax(0,15em) minmax(0,1fr);gap:4px 14px;align-items:center;
padding-block:6px;border-bottom:1px solid var(--rule)}
.trow:last-of-type{border-bottom:0}
.trow a.name{color:var(--ink);text-decoration:none;font-size:14px;line-height:1.3}
.trow a.name:hover{text-decoration:underline}
.cells{display:flex;flex-wrap:wrap;gap:4px}
.cell{display:block;width:30px;height:30px;border-radius:3px;background:var(--c);color:var(--bg);
font:800 12px/30px Overpass,sans-serif;text-align:center;text-decoration:none}
.cell:hover,.cell:focus-visible{outline:2px solid var(--ink);outline-offset:1px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:12px;font-size:14px;color:var(--muted)}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;background:var(--c);margin-right:6px;
vertical-align:-1px}
.ok{--c:var(--ok)}.xfail{--c:var(--xfail)}.FAIL,.XPASS{--c:var(--fail)}
section.case{border-top:1px solid var(--rule)}
.prose{max-width:75ch;color:var(--ink);margin:0 0 10px}
.card{background:var(--panel);border:1px solid var(--rule);border-left:4px solid var(--c);border-radius:6px;
margin-top:18px;padding:14px 16px;scroll-margin-top:16px}
.head{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 14px;margin-bottom:4px}
.badge{background:var(--c);color:var(--bg);font-weight:800;font-size:13px;padding:1px 8px;border-radius:3px}
.head strong{font-size:17px;overflow-wrap:anywhere}
.head .num{color:var(--muted);font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
.note{color:var(--muted);font-size:15px;margin:0 0 10px}
.body{display:grid;gap:14px;grid-template-columns:minmax(0,1fr)}
@media(min-width:960px){.body{grid-template-columns:minmax(0,1fr) 300px;align-items:start}}
.body img{display:block;width:100%;height:auto;background:#fff;border-radius:3px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th{text-align:left;font-weight:600;color:var(--muted);border-bottom:1px solid var(--rule);padding:4px 6px}
td{border-bottom:1px solid var(--rule);padding:4px 6px;white-space:nowrap}
td.bad{color:var(--fail);font-weight:700}
td.good{color:var(--ok)}
"""


def html_report(results: list[Result], path: Path) -> None:
    """A self-contained html page: the tally of the outcomes, then each case with its explanation (the comment
    block of ``cases.toml``), and each expectation with its plot and checks."""
    import base64
    import datetime
    import html
    import io
    import re
    import subprocess

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    esc = html.escape
    about = sections()
    anchor = {id(r): re.sub(r"[^a-z0-9]+", "-", r.expectation.id.lower()).strip("-") for r in results}
    groups: dict[str, list[Result]] = {}
    for r in results:  # by section of cases.toml (the file when it has none), in the order of the file
        groups.setdefault(about.get(r.expectation.file, (r.expectation.file, []))[0], []).append(r)
    outcomes = [r.outcome for r in results]
    n_ok, n_xfail = outcomes.count("ok"), outcomes.count("xfail")
    n_fail, n_xpass = outcomes.count("FAIL"), outcomes.count("XPASS")
    if n_fail:
        lede = f"{n_fail} expectation{'s' * (n_fail > 1)} not met."
    elif n_xpass:
        lede = f"{n_xpass} known problem{'s' * (n_xpass > 1)} now fixed: make {'them' if n_xpass > 1 else 'it'} pass."
    else:
        lede = f"All {n_ok} expectations met; the {n_xfail} known problems still fail, as recorded."
    try:
        commit = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "?"
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    tally = []
    for title, rs in groups.items():
        cells = "".join(
            f'<a class="cell {r.outcome}" href="#{anchor[id(r)]}" title="{esc(r.expectation.id)}: '
            f'{r.outcome}">{"✓" if r.outcome == "ok" else "×" if r.outcome == "xfail" else "!"}</a>'
            for r in rs
        )
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        tally.append(
            f'<div class="trow"><a class="name" href="#{slug}">{esc(title.split(":")[0])}</a>'
            f'<div class="cells">{cells}</div></div>'
        )

    body = []
    for title, rs in groups.items():
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        prose = "".join(f'<p class="prose">{esc(p)}</p>' for p in about.get(rs[0].expectation.file, ("", []))[1])
        cards = []
        for r in rs:
            e = r.expectation
            ax = plot(r, title=False)
            buffer = io.BytesIO()
            ax.figure.savefig(buffer, format="png", dpi=110)
            plt.close(ax.figure)
            png = base64.b64encode(buffer.getvalue()).decode()
            rows = "".join(
                f"<tr><td>{esc(str(c.check))}</td><td>{esc(str(c.expected))}</td>"
                f'<td class="{"good" if c.ok else "bad"}">{esc("—" if c.found is None else str(c.found))}</td></tr>'
                for c in r.checks.itertuples()
            )
            note = f'<p class="note">{esc(e.reason or e.note)}</p>' if e.reason or e.note else ""
            cards.append(
                f'<article class="card {r.outcome}" id="{anchor[id(r)]}"><div class="head">'
                f'<span class="badge">{r.outcome}</span><strong>{esc(e.file)}</strong>'
                f'<span class="num">config {esc(e.config_label)}</span><span class="num">n = {len(r.mine)}</span>'
                f'<span class="num">R² = {r.r2:.4f}</span></div>{note}<div class="body">'
                f'<img src="data:image/png;base64,{png}" alt="{esc(e.id)}: data, fit and expected peaks">'
                f'<div class="scroll"><table><thead><tr><th>check</th><th>expected</th><th>found</th></tr></thead>'
                f"<tbody>{rows}</tbody></table></div></div></article>"
            )
        body.append(
            f'<section class="case band" id="{slug}"><div class="wrap"><h2>{esc(title)}</h2>{prose}'
            f"{''.join(cards)}</div></section>"
        )

    page = f"""<title>Chromatogram fit cases</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Overpass:wght@400;600;800&display=swap">
<style>{_CSS}</style>
<header class="band"><div class="wrap top"><div>
<h1>Chromatogram fit cases</h1>
<p class="lede">{esc(lede)}</p>
<div class="counts"><div><b>{n_ok}</b><span>ok</span></div><div><b>{n_xfail}</b><span>known problems</span></div>
<div><b>{n_fail}</b><span>failed</span></div><div><b>{n_xpass}</b><span>fixed, still xfail</span></div></div>
<p class="meta">peaxart {esc(px.__version__)}, commit {esc(commit)}, {stamp}. Each case is a real unit mass
chromatogram fitted with <code>peaxart.fit_chromatogram</code>; the expectations are
<code>tests/data/chromatograms/cases.toml</code>. In the plots: green band, an expected peak found; red, missed;
hatched, a peak that must be absent; dotted lines, the window checked. Regenerate with
<code>python tests/chromatogram_cases.py --html FILE</code>.</p>
</div><div class="tally">{"".join(tally)}
<div class="legend"><span><i class="ok"></i>ok</span><span><i class="xfail"></i>known problem (xfail)</span>
<span><i class="FAIL"></i>failed, or fixed while marked xfail</span></div></div></div></header>
{"".join(body)}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-k", help="only the expectations whose id contains this")
    parser.add_argument("--report", action="store_true", help="fit each expectation and print its checks")
    parser.add_argument("--plot", metavar="DIR", type=Path, help="one png per expectation in DIR")
    parser.add_argument("--html", metavar="FILE", type=Path, help="a self-contained html report with all the plots")
    args = parser.parse_args(argv)
    exps = [e for e in expectations() if not args.k or args.k in e.id]
    if not (args.report or args.plot or args.html):
        with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 60):
            print(table(exps).fillna("").to_string(index=False))
        return
    if args.report:
        print("\n" + report(exps).to_string(index=False))
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        args.plot.mkdir(parents=True, exist_ok=True)
        for i, e in enumerate(exps):
            ax = plot(evaluate(e))
            label = e.config_label.replace("=", "-").replace(",", "_").replace("+", "_")
            name = f"{i:02d}_{e.file}_{label}" + ("_xfail" if e.status == "xfail" else "")
            ax.figure.savefig(args.plot / f"{name}.png", dpi=120)
            plt.close(ax.figure)
        print(f"{len(exps)} figures in {args.plot}")
    if args.html:
        html_report([evaluate(e) for e in exps], args.html)
        print(f"report: {args.html}")


if __name__ == "__main__":
    sys.exit(main())
