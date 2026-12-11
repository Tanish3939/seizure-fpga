"""The final report (SPEC.md, Task 10.5): ``make report`` writes ``reports/final_report.md``.

Every number in the report is read from a JSON file in a results folder by this module;
none is typed. Each passes through :class:`Values`, which keeps its source: a file and the
key path to the value, or a count, sum or ratio of such values, or a text field of a
results file that the number is part of. ``reports/final_report.trace.json`` lists every
number with its source, and ``tests/test_final_report.py`` re-reads each source and checks
that the report holds no other number.

**Two results folders** (decisions D94). The *run's* is the chosen run's ``paths.results``
(``results/ch8``, passed as ``--config``): data, filter, models, profiles, vectors, board,
energy and Siena. The *project's* is ``paths.results`` of ``configs/default.yaml``
(``results``): the Phase 2 baseline, the Phase 4 variant choice and the hardware runs,
which use the default config (``hw/host.json``, ``hw/csim.json``, ``hw/cosim.json`` and
``hw/impl.json``).

**Before it writes,** the command copies the run's ``<processed>/cases.json`` (Phase 1's
inclusion table, outside ``results/``) to ``<results>/data/cases.json`` and works out
``<results>/energy.json`` from the hardware and board files (:mod:`seizure.energy`).
Either file is rewritten only when more than its timestamp and commit would change. A
missing results file leaves its part of the report saying what is missing and which step
makes it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from seizure.config import Config, config_hash
from seizure.data.build import provenance
from seizure.energy import BOARD_LABEL, VIVADO_LABEL, compute_energy
from seizure.eval.report import NOT_A_DEVICE, json_safe, write_report, write_results
from seizure.personalize.report import write_curve_figure

__all__ = [
    "DEFAULT_REPORT",
    "PROJECT_CONFIG",
    "ReportError",
    "Values",
    "fmt_value",
    "numbers_in",
    "regenerate_phase_reports",
    "resolve",
    "run_final_report",
    "trace_path",
]

DEFAULT_REPORT = Path("reports/final_report.md")
FIGURE = Path("figures") / "final_personalization_curve.png"
PROJECT_CONFIG = "configs/default.yaml"
STAGES = ("base", "calibA", "ftB1", "ftB2", "ps")
VOLATILE = ("generated_utc", "git_commit")
DASH = "–"


class ReportError(Exception):
    """The results cannot make a report."""


def trace_path(report: Path) -> Path:
    return Path(report).with_suffix(".trace.json")


# ------------------------------------------------------------------- numbers and sources

_CODE_BLOCK = re.compile(r"```.*?```", re.S)
_CODE_SPAN = re.compile(r"`[^`\n]*`")
_LINK_TARGET = re.compile(r"\]\([^)\s]*\)")
_NAMES = re.compile(
    r"\b(?:Phases?|Tasks?)\s+\d+(?:\.\d+)?(?:(?:,\s*|\s+and\s+|\s*[–-]\s*)\d+(?:\.\d+)?)*"
)
_TOKEN = re.compile(
    r"(?<![\w.\-/:^])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[-+]?\d+)?)(?![\w\-/:^]|\.\d)"
)


def numbers_in(text: str) -> list[str]:
    """The numbers a reader sees: not in code, link targets, or names like Phase 5;
    not part of a word (chb01, w8a8), a date, a time or a version."""
    for pattern in (_CODE_BLOCK, _CODE_SPAN, _LINK_TARGET, _NAMES):
        text = pattern.sub(" ", text)
    return _TOKEN.findall(text)


def fmt_value(value: Any, fmt: str) -> str:
    """``int``, ``thou`` (thousands separated), ``f0``–``f4``, ``pct0``–``pct2`` (×100) or
    ``g3`` (three significant digits)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ReportError(f"{value!r} is not a number")
    if fmt in ("int", "thou"):
        if float(value) != round(float(value)):
            raise ReportError(f"{value} is not a whole number")
        return f"{round(value):,}" if fmt == "thou" else str(round(value))
    if m := re.fullmatch(r"(f|pct)([0-4])", fmt):
        return f"{float(value) * (100 if m[1] == 'pct' else 1):.{int(m[2])}f}"
    if fmt == "g3":
        return f"{float(value):.3g}"
    raise ReportError(f"unknown number format {fmt!r}")


def _step(data: Any, key: Any) -> Any:
    if isinstance(data, list):
        return data[int(key)]
    if isinstance(data, dict):
        return data[key]
    raise KeyError(key)


def _expand(data: Any, path: Sequence[Any]) -> list[Any]:
    """Every value at ``path``; ``*`` stands for each item of a list or mapping."""
    if not path:
        return [data]
    head, rest = path[0], path[1:]
    if head == "*":
        items = data if isinstance(data, list) else list(data.values())
        return [v for item in items for v in _expand(item, rest)]
    return _expand(_step(data, head), rest)


def resolve(source: Mapping[str, Any], load: Callable[[str], Any]) -> Any:
    """The value a source names. ``load`` gives a results file's JSON by its key."""
    op = source["op"]
    if op == "ratio":
        num, den = resolve(source["num"], load), resolve(source["den"], load)
        return None if num is None or den in (None, 0) else num / den
    found = _expand(load(source["file"]), source["path"])
    if op in ("value", "text"):
        (value,) = found
        return value
    if op == "len":
        (value,) = found
        return len(value)
    if op == "sum":
        return sum(found)
    if op == "count":
        return sum(1 for v in found if v == source["equals"])
    raise ReportError(f"unknown source {op!r}")


class Values:
    """Results files by key (``run:fp32/v1/results.json``) and every number taken from them."""

    def __init__(self, roots: Mapping[str, Path]) -> None:
        self.roots = {name: Path(p) for name, p in roots.items()}
        self.trace: list[dict[str, Any]] = []
        self._data: dict[str, Any] = {}

    def load(self, key: str) -> Any:
        if key not in self._data:
            root, rel = key.split(":", 1)
            path = self.roots[root] / rel
            try:
                self._data[key] = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                self._data[key] = None
            except (OSError, ValueError) as exc:
                raise ReportError(f"cannot read {path}: {exc}") from exc
        return self._data[key]

    def doc(self, root: str, rel: str) -> Doc | None:
        key = f"{root}:{rel}"
        data = self.load(key)
        return None if data is None else Doc(self, key, data)

    def emit(self, source: dict[str, Any], fmt: str) -> str:
        value = resolve(source, self.load)
        if value is None:
            return DASH
        text = fmt_value(value, fmt)
        self.trace.append({"text": text, "fmt": fmt, "source": source})
        return text

    def ratio(self, num: dict[str, Any], den: dict[str, Any], fmt: str) -> str:
        return self.emit({"op": "ratio", "num": num, "den": den}, fmt)


class Doc:
    """One results file; ``get`` reads without tracing (for choices), the rest trace."""

    def __init__(self, values: Values, key: str, data: Any) -> None:
        self.values, self.key, self.data = values, key, data

    def get(self, *path: Any, default: Any = None) -> Any:
        try:
            (value,) = _expand(self.data, path)
        except (KeyError, IndexError, ValueError, TypeError):
            return default
        return default if value is None else value

    def src(self, *path: Any, op: str = "value") -> dict[str, Any]:
        return {"op": op, "file": self.key, "path": list(path)}

    def num(self, fmt: str, *path: Any) -> str:
        if self.get(*path) is None:
            return DASH
        return self.values.emit(self.src(*path), fmt)

    def len(self, *path: Any) -> str:
        return self.values.emit(self.src(*path, op="len"), "int")

    def sum(self, fmt: str, *path: Any) -> str:
        return self.values.emit(self.src(*path, op="sum"), fmt)

    def count(self, equals: Any, *path: Any) -> str:
        return self.values.emit({**self.src(*path, op="count"), "equals": equals}, "int")

    def text(self, *path: Any) -> str:
        """A text field, its numbers traced to it; ``|`` escaped for tables."""
        value = self.get(*path)
        if value is None:
            return DASH
        value = str(value)
        for token in numbers_in(value):
            self.values.trace.append(
                {"text": token, "fmt": "text", "source": self.src(*path, op="text")}
            )
        return value.replace("|", "\\|")

    def texts(self, *path: Any, sep: str = "; ") -> str:
        items = self.get(*path, default=[])
        return sep.join(self.text(*path, i) for i in range(len(items))) or DASH


# ------------------------------------------------------------------------ small helpers


def _yes(value: Any) -> str:
    return DASH if value is None else ("yes" if value else "no")


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
    ]


def _missing(what: str, how: str) -> list[str]:
    return [f"*Not yet available:* {what}. {how}", ""]


RESULT_HEADER = (
    "Patient",
    "Seizures",
    "Predicted",
    "Sensitivity",
    "False alarms/h",
    "Time in warning",
    "IoC",
    "p",
    "Above chance",
    "Window AUC",
)


def _result_cells(doc: Doc, *prefix: Any) -> list[str]:
    """One patient's event-level result (R4) at ``prefix``."""
    return [
        doc.num("int", *prefix, "n_seizures"),
        doc.num("int", *prefix, "n_predicted"),
        doc.num("f2", *prefix, "sensitivity"),
        doc.num("f2", *prefix, "fpr_per_h"),
        doc.num("f2", *prefix, "tiw"),
        doc.num("f2", *prefix, "ioc"),
        doc.num("g3", *prefix, "p_value"),
        _yes(doc.get(*prefix, "significant")),
        doc.num("f2", *prefix, "window_auc"),
    ]


SUMMARY_HEADER = (
    "Model or stage",
    "Patients",
    "Above chance",
    "Median sensitivity",
    "Median false alarms/h",
    "Median time in warning",
    "Median window AUC",
)


def _summary_row(label: str, doc: Doc | None, *path: Any) -> list[str] | None:
    if doc is None or doc.get(*path) is None:
        return None
    return [
        label,
        doc.num("int", *path, "n_patients"),
        doc.num("int", *path, "n_significant"),
        doc.num("f2", *path, "median_sensitivity"),
        doc.num("f2", *path, "median_fpr_per_h"),
        doc.num("f2", *path, "median_tiw"),
        doc.num("f2", *path, "median_window_auc"),
    ]


def _row_index(bench: Doc, metric: str, n: int, statistic: str) -> int | None:
    for i, row in enumerate(bench.get("rows", default=[])):
        if (row.get("metric"), row.get("n_channels"), row.get("statistic")) == (
            metric,
            n,
            statistic,
        ):
            return i
    return None


# ------------------------------------------------------------------------------ inputs


class Inputs:
    """The results files the report reads, by name."""

    def __init__(self, values: Values, variant: str) -> None:
        run = lambda rel: values.doc("run", rel)  # noqa: E731
        project = lambda rel: values.doc("project", rel)  # noqa: E731
        self.values = values
        self.cases = run("data/cases.json")
        self.filter = run("filter/results.json")
        self.fp32 = run(f"fp32/{variant}/results.json")
        self.int8 = run(f"qat/{variant}/w8a8/results.json")
        self.int4 = run(f"qat/{variant}/w4a4/results.json")
        self.personal = run("personalize/results.json")
        self.vectors = run("vectors.json")
        self.compare = run("board/board_compare.json")
        self.bench = run("board/board_bench.json")
        self.c_board = run("board/cpu_baseline.json")
        self.energy = run("energy.json")
        self.host_fp32 = run("bench_host.json")
        self.siena = run("external/siena/results.json")
        self.baseline = project("baseline/results.json")
        self.selection = project("fp32/selection.json")
        self.sims = {step: project(f"hw/{step}.json") for step in ("host", "csim", "cosim")}
        self.impl = project("hw/impl.json")

    def used(self) -> list[Doc]:
        docs = [
            self.cases,
            self.filter,
            self.fp32,
            self.int8,
            self.int4,
            self.personal,
            self.vectors,
            self.compare,
            self.bench,
            self.c_board,
            self.energy,
            self.host_fp32,
            self.siena,
            self.baseline,
            self.selection,
            *self.sims.values(),
            self.impl,
        ]
        return [d for d in docs if d is not None]


# ------------------------------------------------------------------------------ sections


def _summary(i: Inputs) -> list[str]:
    parts = []
    if i.cases is not None:
        parts.append(
            f"On CHB-MIT, {i.cases.len('included')} of {i.cases.len('cases')} cases met the "
            "inclusion rules."
        )
    if i.fp32 is not None:
        s = ("summary", "loso")
        parts.append(
            f"With leave-one-seizure-out evaluation, the FP32 network beat chance (p < "
            f"{i.fp32.num('f2', *s, 'alpha')}) for {i.fp32.num('int', *s, 'n_significant')} of "
            f"{i.fp32.num('int', *s, 'n_patients')} patients, with a median sensitivity of "
            f"{i.fp32.num('f2', *s, 'median_sensitivity')} at a median of "
            f"{i.fp32.num('f2', *s, 'median_fpr_per_h')} false alarms per hour."
        )
    if i.int8 is not None:
        s = ("summary", "loso")
        parts.append(
            f"The INT8 integer model, which the accelerator runs, did so for "
            f"{i.int8.num('int', *s, 'n_significant')} of {i.int8.num('int', *s, 'n_patients')}."
        )
    if i.personal is not None:
        stages = [st for st in STAGES if i.personal.get("summary", st) is not None]
        found = ", ".join(
            f"{st} {i.personal.num('int', 'summary', st, 'n_significant')}" for st in stages
        )
        parts.append(f"Patients above chance by personalisation stage: {found}.")
    if i.siena is not None:
        parts.append(
            "On the external Siena data, tested once with nothing tuned on it, patients above "
            "chance by stage: "
            + ", ".join(
                f"{st} {i.siena.num('int', 'summary', st, 'n_significant')} of "
                f"{i.siena.num('int', 'summary', st, 'n_patients')}"
                for st in ("base", "calibA", "ftB1")
                if i.siena.get("summary", st) is not None
            )
            + "."
        )
    else:
        parts.append("The external Siena test has not been run yet.")
    if i.bench is not None and (n := _largest_bench_n(i.bench)) is not None:
        k = _row_index(i.bench, "ip_total", n, "median")
        parts.append(
            "On the PYNQ-Z2 the accelerator takes a median "
            f"{i.bench.num('f1', 'rows', k, 'value')} "
            f"µs per window at {n_text(i.bench, k)} channels."
        )
    else:
        parts.append("The board and hardware measurements are still to come.")
    parts.append(f"{NOT_A_DEVICE} Nothing here shows that the system works for patients.")
    return ["## Summary", "", " ".join(parts), ""]


def n_text(bench: Doc, k: int | None) -> str:
    return bench.num("int", "rows", k, "n_channels") if k is not None else DASH


def _largest_bench_n(bench: Doc) -> int | None:
    trained = [
        r["n_channels"]
        for r in bench.get("rows", default=[])
        if r.get("metric") == "ip_total" and r.get("profile") == "trained"
    ]
    return max(trained) if trained else None


def _data(i: Inputs) -> list[str]:
    out = ["## Data and inclusion", ""]
    c = i.cases
    if c is None:
        out += _missing(
            "the Phase 1 case table", "Run `make data` with this config, then `make report`."
        )
    else:
        out += [
            f"CHB-MIT: {c.len('cases')} cases read, {c.len('included')} included. "
            "Phase 1's rules decide; the reasons are those its build recorded.",
            "",
        ]
        rows = []
        for k, case in enumerate(c.get("cases", default=[])):
            rows.append(
                [
                    case["case"],
                    c.num("f1", "cases", k, "recorded_h"),
                    c.num("int", "cases", k, "n_seizures"),
                    c.num("int", "cases", k, "n_leading"),
                    c.num("int", "cases", k, "n_scorable"),
                    c.num("f1", "cases", k, "interictal_h"),
                    _yes(case.get("included")),
                    c.texts("cases", k, "reasons"),
                ]
            )
        out += _table(
            (
                "Case",
                "Recorded h",
                "Seizures",
                "Leading",
                "Scorable",
                "Interictal h",
                "Included",
                "Reasons",
            ),
            rows,
        )
    s = i.siena
    if s is None:
        out += _missing(
            "the Siena patients",
            "`make external-test` runs once, from the commit tagged `frozen-v1` on a clean tree "
            "(R7).",
        )
        return out
    dropped = ""
    if s.get("dropped"):
        dropped = f" Dropped before the check: {s.len('dropped')} (the last rows)."
    out += [
        f"Siena: of {s.len('patients')} patients checked against the inclusion rules, "
        f"{s.len('included')} were included (at least "
        f"{s.num('int', 'protocol', 'min_scorable_leading_seizures')} "
        f"scorable leading seizure; decision D91).{dropped}",
        "",
    ]
    rows = [
        [
            p["patient"],
            s.num("f1", "patients", k, "recorded_h"),
            s.num("int", "patients", k, "n_seizures"),
            s.num("int", "patients", k, "n_leading"),
            s.num("int", "patients", k, "n_scorable"),
            s.num("f1", "patients", k, "interictal_h"),
            _yes(p.get("included")),
            s.texts("patients", k, "reasons"),
        ]
        for k, p in enumerate(s.get("patients", default=[]))
    ]
    rows += [
        [d["patient"], DASH, DASH, DASH, DASH, DASH, "no", s.text("dropped", k, "reason")]
        for k, d in enumerate(s.get("dropped", default=[]))
    ]
    out += _table(
        (
            "Patient",
            "Recorded h",
            "Seizures",
            "Leading",
            "Scorable",
            "Interictal h",
            "Included",
            "Reasons",
        ),
        rows,
    )
    return out


def _methods(i: Inputs) -> list[str]:
    out = ["## Methods", ""]
    f = i.filter
    if f is not None:
        band = ("filter", "bandpass_hz")
        out += [
            f"**Preprocessing.** Bipolar channels at {f.num('int', 'filter', 'fs')} Hz, a "
            f"{f.num('int', 'filter', 'notch_hz')} Hz notch (Q {f.num('f1', 'filter', 'notch_q')}) "
            f"and a {f.num('f1', *band, 0)}–{f.num('f1', *band, 1)} Hz band-pass of order "
            f"{f.num('int', 'filter', 'bandpass_order')}, in fixed point with "
            f"{f.num('int', 'filter', 'coef_frac_bits')} fractional coefficient bits and "
            f"{f.num('int', 'filter', 'state_bits')}-bit state; the first "
            f"{f.num('int', 'filter', 'settle_s')} s after a reset are not scored.",
            "",
        ]
    if i.vectors is not None and f is not None and i.fp32 is not None:
        seconds = i.values.ratio(
            i.vectors.src("sets", 0, "window_samples"), f.src("filter", "fs"), "f0"
        )
        out += [
            f"**Windows.** {i.vectors.num('int', 'sets', 0, 'window_samples')} samples "
            f"({seconds} s), "
            f"every {i.fp32.num('f0', 'protocol', 'eval_hop_s')} s for evaluation and every "
            f"{i.fp32.num('f0', 'protocol', 'train_hop_s')} s for training.",
            "",
        ]
    sel = i.selection
    if sel is not None:
        rows = [
            [
                sel.text("runs", k, "run"),
                sel.num("thou", "runs", k, "parameters"),
                sel.num("thou", "runs", k, "macs"),
                sel.num("int", "runs", k, "receptive_field"),
                sel.num("int", "runs", k, "n_folds"),
                sel.num("f3", "runs", k, "mean_val_auc"),
            ]
            for k in range(len(sel.get("runs", default=[])))
        ]
        out += [
            f"**Model.** A 1-D CNN; the variant and channel count were chosen on validation data "
            f"only, by the rule fixed before training (decisions D48, D49): "
            f"{sel.text('rule')}. Chosen: {sel.text('chosen')}.",
            "",
            *_table(
                ("Run", "Parameters", "MACs", "Receptive field", "Folds", "Mean validation AUC"),
                rows,
            ),
        ]
    q = i.int8
    if q is not None:
        out += [
            "**Quantisation.** Quantisation-aware training to "
            f"{q.num('int', 'run', 'weight_bits')}-bit "
            f"weights and {q.num('int', 'run', 'act_bits')}-bit activations, then export to the "
            "integer golden model; every INT8 number in this report comes from that model, "
            "which the accelerator reproduces bit for bit. An INT4 run is kept for comparison.",
            "",
        ]
    p = i.personal
    if p is not None:
        pp = ("protocol",)
        after = " and ".join(
            p.num("int", *pp, "ft_after_seizures", k)
            for k in range(len(p.get(*pp, "ft_after_seizures", default=[])))
        )
        out += [
            "**Personalisation** (decisions D64–D67). base: the population model. calibA: AdaBN "
            "on "
            f"the first {p.num('int', *pp, 'adabn_minutes')} minutes and a threshold from the "
            "first "
            f"{p.num('int', *pp, 'calib_minutes')} minutes of unlabelled recording. ftB1, ftB2: "
            "the "
            f"{', '.join(p.get(*pp, 'finetune_layers', default=[]))} layer fine-tuned after "
            f"{after} "
            f"seizures ({p.num('int', *pp, 'ft_epochs')} epochs, learning rate "
            f"{p.num('g3', *pp, 'ft_lr')}, then {p.num('int', *pp, 'ft_qat_epochs')} QAT epochs). "
            "ps: patient-specific training. Testing starts at block "
            f"{p.num('int', *pp, 'test_blocks_from')} "
            "for every stage.",
            "",
        ]
    e = i.fp32
    if e is not None:
        pr = ("protocol",)
        out += [
            f"**Evaluation** (R4). Alarms from the score smoothed over "
            f"{e.num('int', *pr, 'smooth_windows')} windows, a threshold set on validation data "
            f"for {e.num('f2', *pr, 'target_fpr_per_h')} false alarms per hour, and a "
            f"{e.num('int', *pr, 'refractory_s')} s refractory period. A seizure counts as "
            f"predicted if an alarm falls in its window: SPH {e.num('int', *pr, 'sph_min')} min, "
            f"SOP {e.num('int', *pr, 'sop_min')} min. Chance: the "
            f"{e.text(*pr, 'chance_test').capitalize()} "
            f"test, per patient, at p < {e.num('f2', *pr, 'alpha')}. Folds without a trainable "
            f"set are skipped (D28): {e.len('skipped')} in this run.",
            "",
        ]
    if len(out) == 2:
        out += _missing("the method's settings", "They come from the Phase 3–6 results.")
    return out


def _results(i: Inputs, figure: str | None) -> list[str]:
    out = ["## Results", "", "### Above chance, by model and stage", ""]
    rows = [
        _summary_row(
            "Baseline: band power, default config's channels", i.baseline, "summary", "loso"
        ),
        _summary_row("FP32, leave-one-seizure-out", i.fp32, "summary", "loso"),
        _summary_row("FP32, chronological", i.fp32, "summary", "chronological"),
        _summary_row("INT8, leave-one-seizure-out", i.int8, "summary", "loso"),
        _summary_row("INT8, chronological", i.int8, "summary", "chronological"),
        _summary_row("INT4, leave-one-seizure-out", i.int4, "summary", "loso"),
        *(_summary_row(f"Personalised: {st}", i.personal, "summary", st) for st in STAGES),
        *(
            _summary_row(f"Siena: {st}", i.siena, "summary", st)
            for st in ("base", "calibA", "ftB1")
        ),
    ]
    rows = [r for r in rows if r is not None]
    out += _table(SUMMARY_HEADER, rows) if rows else _missing("results", "Run Phases 2–6.")
    for title, doc, scheme in (
        ("FP32, leave-one-seizure-out", i.fp32, "loso"),
        ("FP32, chronological", i.fp32, "chronological"),
        ("INT8, leave-one-seizure-out", i.int8, "loso"),
        ("INT8, chronological", i.int8, "chronological"),
    ):
        if doc is None:
            continue
        patients = doc.get("patients", scheme, default=[])
        out += [f"### Per patient: {title}", ""]
        out += _table(
            RESULT_HEADER,
            [
                [row["case"], *_result_cells(doc, "patients", scheme, k)]
                for k, row in enumerate(patients)
            ],
        )
    p = i.personal
    if p is not None:
        for st in STAGES:
            rows = [
                [case, *_result_cells(p, "patients", case, st, "result")]
                for case, row in p.get("patients", default={}).items()
                if isinstance(row.get(st), dict) and "result" in row[st]
            ]
            out += [
                f"### Per patient: personalisation stage {st}",
                "",
                *_table(RESULT_HEADER, rows),
            ]
        out += ["### The personalisation curve", ""]
        if figure:
            out += [f"![Median improvement over chance by stage]({figure})", ""]
    s = i.siena
    out += ["### Siena (external test)", ""]
    if s is None:
        out += _missing("the Siena results", "`make external-test` (R7: once, from `frozen-v1`).")
    else:
        for st in ("base", "calibA", "ftB1"):
            rows = [
                [patient, *_result_cells(s, "results", patient, "results", st)]
                for patient, found in s.get("results", default={}).items()
                if st in found.get("results", {})
            ]
            if rows:
                out += [f"Stage {st}:", "", *_table(RESULT_HEADER, rows)]
        if s.get("not_evaluated"):
            out += [
                "Not evaluated: "
                + "; ".join(
                    f"{x['patient']} ({s.text('not_evaluated', k, 'reason')})"
                    for k, x in enumerate(s.get("not_evaluated", default=[]))
                ),
                "",
            ]
    return out


def _hardware(i: Inputs) -> list[str]:
    out = ["## Hardware", ""]
    m = i.impl
    if m is None:
        out += _missing(
            "resources, timing and Vivado's power estimate",
            "`make bitstream` in the cloud session writes `hw/impl.json` (D81).",
        )
    else:
        rows = [
            [
                name,
                m.num("thou", "utilization", name, "used"),
                m.num("thou", "utilization", name, "available"),
                m.num("f1", "utilization", name, "pct"),
            ]
            for name in m.get("utilization", default={})
        ]
        out += [
            "Resources (Vivado, after implementation):",
            "",
            *_table(("Resource", "Used", "Available", "%"), rows),
        ]
        out += [
            f"Timing: clock {m.num('f1', 'clock_mhz')} MHz (PL clock as built "
            f"{m.num('f1', 'fclk0_actual_mhz')} MHz), estimated maximum "
            f"{m.num('f1', 'fmax_estimate_mhz')} MHz.",
            "",
        ]
    b = i.bench
    if b is None:
        out += _missing(
            "latency, throughput and the CPU comparison",
            "`python -m board.benchmark` on the board, then `make board-compare` pulls the "
            "results.",
        )
    else:
        counts = sorted(
            {r["n_channels"] for r in b.get("rows", default=[]) if r.get("metric") == "ip_total"}
        )
        rows = []
        for n in counts:
            idx = {
                key: _row_index(b, *key[:1], n, key[1])
                for key in (
                    ("ip_compute", "median"),
                    ("ip_total", "median"),
                    ("infer_end_to_end", "median"),
                    ("infer_end_to_end", "p99"),
                    ("c_cpu", "median"),
                    ("numpy_cpu", "median"),
                    ("throughput", "value"),
                    ("realtime_margin", "value"),
                )
            }

            def cell(key: tuple[str, str], fmt: str, idx: dict = idx) -> str:
                return DASH if idx[key] is None else b.num(fmt, "rows", idx[key], "value")

            speed = DASH
            if idx[("c_cpu", "median")] is not None and idx[("ip_total", "median")] is not None:
                speed = i.values.ratio(
                    b.src("rows", idx[("c_cpu", "median")], "value"),
                    b.src("rows", idx[("ip_total", "median")], "value"),
                    "f1",
                )
            k = idx[("ip_total", "median")]
            rows.append(
                [
                    b.num("int", "rows", k, "n_channels"),
                    b.text("rows", k, "profile"),
                    cell(("ip_compute", "median"), "f1"),
                    cell(("ip_total", "median"), "f1"),
                    cell(("infer_end_to_end", "median"), "f1"),
                    cell(("infer_end_to_end", "p99"), "f1"),
                    cell(("c_cpu", "median"), "f1"),
                    cell(("numpy_cpu", "median"), "f1"),
                    speed,
                    cell(("throughput", "value"), "f1"),
                    cell(("realtime_margin", "value"), "f1"),
                ]
            )
        out += [
            "Board timing, medians in µs unless marked (PYNQ-Z2, PL at "
            f"{b.num('f1', 'clock', 'pl_mhz')} MHz; "
            "the CPU baselines on one Cortex-A9 core):",
            "",
            *_table(
                (
                    "Channels",
                    "Profile",
                    "IP compute",
                    "IP total",
                    "infer() end to end",
                    "end to end p99",
                    "C baseline",
                    "NumPy golden",
                    "C / IP total",
                    "Windows/s",
                    "Real-time margin ×",
                ),
                rows,
            ),
        ]
    h = i.host_fp32
    if h is not None:
        rows = [
            [
                h.num("int", "runs", k, "n_channels"),
                h.num("f1", "runs", k, "cpu_us", "median"),
                h.num("f1", "runs", k, "wall_us", "median"),
            ]
            for k in range(len(h.get("runs", default=[])))
        ]
        out += [
            f"FP32 PyTorch on the {h.text('machine', 'label')} ({h.text('machine', 'cpu')}), one "
            "thread, the CNN "
            "only, medians in µs:",
            "",
            *_table(("Channels", "CPU time", "Wall time"), rows),
        ]
    out += _energy(i)
    return out


def _energy(i: Inputs) -> list[str]:
    out = ["### Energy per inference: two sources, kept apart", ""]
    e = i.energy
    if e is None:
        return out + _missing(
            "energy", "`make report` works it out once `hw/impl.json` or the board files exist."
        )
    v = e.get("vivado_estimate")
    if v is None:
        out += [f"- **{VIVADO_LABEL}:** not yet available ({_why(e, 'impl', 'board_bench')}).", ""]
    else:
        out += [
            f"- **{e.text('vivado_estimate', 'label')}:** "
            f"{e.num('f3', 'vivado_estimate', 'pl_dynamic_w')} W × "
            f"{e.num('f1', 'vivado_estimate', 'ip_time_us')} µs = "
            f"{e.num('f2', 'vivado_estimate', 'energy_per_inference_uj')} µJ per window "
            f"({e.num('int', 'vivado_estimate', 'n_channels')} channels).",
        ]
    board = e.get("board_measurement")
    if board is None:
        out += [f"- **{BOARD_LABEL}:** not yet measured ({_why(e, 'power_manual', 'soak')}).", ""]
    else:
        out += [
            f"- **{e.text('board_measurement', 'label')}** (meter "
            f"{e.text('board_measurement', 'meter', 'model')}, "
            f"idle {e.num('f3', 'board_measurement', 'idle_w', 'mean')} W):",
            "",
        ]
        rows = [
            [
                target,
                e.num("f3", "board_measurement", "targets", target, "delta_w"),
                e.num("f1", "board_measurement", "targets", target, "time_per_window_us"),
                e.num("f2", "board_measurement", "targets", target, "energy_per_inference_uj"),
                f"{e.num('f2', 'board_measurement', 'targets', target, 'energy_range_uj', 0)}–"
                f"{e.num('f2', 'board_measurement', 'targets', target, 'energy_range_uj', 1)}",
            ]
            for target in board.get("targets", {})
        ]
        out += _table(
            ("Target", "Active − idle W", "µs per window", "µJ per window", "Range µJ"), rows
        )
    return out


def _why(e: Doc, *words: str) -> str:
    """The first of energy.json's "missing" reasons that mentions one of ``words``."""
    for k, reason in enumerate(e.get("missing", default=[])):
        if any(w in reason for w in words):
            return e.text("missing", k)
    return DASH


def _chain(i: Inputs) -> list[str]:
    out = [
        "## Bit-exactness: golden → C simulation → co-simulation → board",
        "",
        "Each link compares against the golden integer model's vectors; a link that has not "
        "run yet says which step runs it.",
        "",
    ]
    rows = []
    q = i.int8
    if q is not None and q.get("agreement") is not None:
        a = ("agreement",)
        rows.append(
            [
                "Brevitas QAT model vs golden integer model, scores",
                q.num("thou", *a, "scored_windows"),
                q.num("thou", *a, "equal_scores"),
                _yes(q.get(*a, "scored_windows") == q.get(*a, "equal_scores")),
            ]
        )
    v = i.vectors
    if v is not None:
        rows.append(
            [
                "Golden vectors written (the reference below)",
                v.sum("thou", "sets", "*", "windows"),
                DASH,
                DASH,
            ]
        )
    names = {
        "host": "C simulation, host compiler (no Vitis)",
        "csim": "C simulation, Vitis HLS",
        "cosim": "RTL co-simulation, Vitis HLS",
    }
    for step, doc in i.sims.items():
        if doc is None:
            how = "`make hls-host`" if step == "host" else f"`make hls-{step}` in the cloud session"
            rows.append([names[step], DASH, DASH, f"not yet run ({how})"])
        else:
            rows.append(
                [
                    f"{names[step]}: {doc.len('sets')} vector sets",
                    doc.num("thou", "windows"),
                    f"{doc.num('thou', 'checks')} checks, {doc.num('thou', 'mismatches')} "
                    "mismatches",
                    _yes(doc.get("passed")),
                ]
            )
    c = i.compare
    if c is None:
        rows.append(
            [
                "Board accelerator vs vectors and streams",
                DASH,
                DASH,
                "not yet run (`make board-compare`)",
            ]
        )
    else:
        rows.append(
            [
                f"Board accelerator vs vectors: {c.len('vector_sets')} sets",
                c.sum("thou", "vector_sets", "*", "compared"),
                c.sum("thou", "vector_sets", "*", "exact"),
                _yes(c.get("passed")),
            ]
        )
        rows.append(
            [
                "Board alarm times vs host replay, per patient",
                c.len("included_patients"),
                c.len("patients_with_exact_stream"),
                _yes(not c.get("patients_missing")),
            ]
        )
    cb = i.c_board
    if cb is None:
        rows.append(
            [
                "C baseline on the board's ARM vs vectors",
                DASH,
                DASH,
                "not yet run (`python -m board.benchmark`)",
            ]
        )
    else:
        rows.append(
            [
                f"C baseline on the board's ARM vs vectors: {cb.len('sets')} sets",
                cb.sum("thou", "sets", "*", "windows"),
                cb.sum("thou", "sets", "*", "exact", "score"),
                _yes(cb.get("passed")),
            ]
        )
    out += _table(("Link", "Windows", "Exact", "Passed"), rows)
    return out


def _limitations(i: Inputs) -> list[str]:
    """The spec's four, then what docs/decisions.md logs that affects the results."""
    cohort = f": {i.cases.len('included')} CHB-MIT patients" if i.cases is not None else ""
    channels = ""
    if i.fp32 is not None:
        channels = (
            f" ({i.fp32.num('int', 'run', 'n_channels')} bipolar channels, more than the default "
            "config's; D49, D50)"
        )
    carried = ""
    if i.personal is not None and i.personal.get("summary", "ftB2", "n_carried") is not None:
        carried = (
            f"; {i.personal.num('int', 'summary', 'ftB2', 'n_carried')} patients keep an earlier "
            "profile at ftB2"
        )
    skipped = f": {i.fp32.len('skipped')} in this run" if i.fp32 is not None else ""
    notch = "; its recordings get the notch for their own mains frequency"
    if i.siena is not None and i.filter is not None:
        notch = (
            f"; its recordings get a {i.siena.num('int', 'protocol', 'notch_hz')} Hz notch for "
            "their mains, while the models were trained on "
            f"{i.filter.num('int', 'filter', 'notch_hz')} "
            "Hz-notched CHB-MIT data"
        )
    external = ""
    if i.siena is not None and i.siena.get("patients") is not None:
        s = i.siena
        short = [p for p in s.get("patients") if not p.get("included")]
        floor = s.get("protocol", "min_interictal_h")
        why = ""
        if (
            short
            and floor is not None
            and all(p.get("interictal_h") is not None and p["interictal_h"] < floor for p in short)
        ):
            why = (
                f", each with fewer than {s.num('int', 'protocol', 'min_interictal_h')} "
                "interictal hours"
            )
        tested = (
            s.num("int", "summary", "base", "n_patients")
            if s.get("summary", "base", "n_patients") is not None
            else s.len("included")
        )
        external = (
            f"the external test rests on {tested} patients; "
            f"{s.count(False, 'patients', '*', 'included')} of the {s.len('patients')} checked "
            f"missed Phase 1's rules{why}. "
        )
    items = [
        "Scalp EEG only, from a few bipolar channels.",
        f"A small cohort{cohort}, mostly children, from one hospital.",
        "Retrospective replay of recordings: no prospective use and no clinical validation. "
        "Not a medical device (R15).",
        "Thresholds come from validation data or from unlabelled calibration data (D26, D66); "
        "set differently, every event-level number changes.",
        f"The variant and channel count were chosen on validation data{channels}.",
        f"Folds that cannot train are skipped (D28{skipped}); stages that cannot train keep the "
        f"previous stage's profile (D62){carried}.",
        "INT8 numbers are the golden integer model's; Brevitas only trained the weights (D57).",
        f"Siena (D91, D93): {external}One scorable leading seizure suffices there; the gaps "
        f"between its files are lower bounds placed from header times of day{notch}; amplitudes "
        "are rescaled to CHB-MIT's units.",
        "Power is either Vivado's vectorless estimate or a whole-board meter reading; neither "
        "isolates the accelerator's own energy.",
        "The board and hardware sections stay empty until the cloud session and the board steps "
        "have run (D81, D89).",
    ]
    return ["## Limitations", "", *(f"- {x}" for x in items), ""]


def _reproduction(i: Inputs, cfg_name: str) -> list[str]:
    out = [
        "## Reproduction",
        "",
        "```",
        "make setup",
        "make data baseline filter-golden                      # 4-channel default config",
        f"make data filter-golden train quant vectors personalize CONFIG={cfg_name}",
        'make train-report TRAIN_RUNS="..."                     # the four runs of D47',
        "make hls-host                                          # C simulation on the Mac",
        "make -k hls-csim hls-cosim hls-ip bitstream            # cloud session (D81)",
        f"make deploy board-golden export-stream CONFIG={cfg_name}",
        "python -m board.benchmark                              # on the board",
        f"make board-compare bench-host CONFIG={cfg_name}",
        "git tag frozen-v1 && make siena-data external-test CONFIG=" + cfg_name,
        f"make report CONFIG={cfg_name}",
        "```",
        "",
        "Results files used, with their provenance (R12):",
        "",
    ]
    rows = []
    for d in i.used():
        data = d.data if isinstance(d.data, dict) else {}
        rows.append(
            [
                f"`{d.key}`",
                f"`{str(data.get('config_sha256', DASH))[:12]}`",
                f"`{data.get('git_commit', DASH)}`",
                f"`{data.get('generated_utc', DASH)}`",
            ]
        )
    out += _table(("File", "Config SHA-256", "Commit", "Generated (UTC)"), rows)
    sums = []
    if i.cases is not None:
        sums.append(
            f"CHB-MIT `SHA256SUMS.txt` SHA-256 `{i.cases.get('sha256sums_sha256', default=DASH)}`"
        )
    if i.siena is not None:
        sums.append(
            "Siena `SHA256SUMS.txt` SHA-256 "
            f"`{i.siena.get('dataset', 'sha256sums_sha256', default=DASH)}`"
        )
    if i.vectors is not None:
        sums.append(f"golden vectors digest `{i.vectors.get('digest_sha256', default=DASH)}`")
    if i.selection is not None:
        sums.append(f"variant selection SHA-256 `{i.selection.get('sha256', default=DASH)}`")
    tools = []
    if i.fp32 is not None:
        tools.append(f"torch `{i.fp32.get('protocol', 'training', 'torch', default=DASH)}`")
    if i.bench is not None:
        tools.append(
            f"board Python `{i.bench.get('machine', 'python', default=DASH)}`, NumPy "
            f"`{i.bench.get('machine', 'numpy', default=DASH)}`"
        )
    out += [
        f"Data checksums: {'; '.join(sums) or DASH}.",
        "",
        f"Tool versions: {'; '.join(tools) or DASH}.",
        "",
    ]
    return out


# --------------------------------------------------------------------------- the command

#: Phase reports that are pure renderings of results files, so ``make report`` rewrites
#: them too (decisions D94); the others need raw data, Vitis or Vivado outputs, or the
#: Phase 4 run configs, and are rewritten by their own targets.
PHASE_REPORTS = ("phase2_baseline.md", "phase5_quant.md", "phase6_personalization.md")


def regenerate_phase_reports(cfg: Config, project_cfg: Config, folder: Path) -> dict[str, str]:
    """Phases 2, 5 and 6's reports from their results: name -> "written" or why not."""
    from seizure.eval.report import render_baseline_report
    from seizure.personalize.pipeline import PersonalizeError
    from seizure.personalize.report import run_personalize_report
    from seizure.train.quant_report import QuantError, run_quant_report

    folder = Path(folder)
    done: dict[str, str] = {}
    base = Path(project_cfg.paths.results) / "baseline" / "results.json"
    try:
        results = json.loads(base.read_text(encoding="utf-8"))
        write_report(folder / PHASE_REPORTS[0], render_baseline_report(results, base.as_posix()))
        done[PHASE_REPORTS[0]] = "written"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        done[PHASE_REPORTS[0]] = f"not written ({type(exc).__name__}: {exc})"
    for name, render, errors in (
        (PHASE_REPORTS[1], run_quant_report, (QuantError,)),
        (PHASE_REPORTS[2], run_personalize_report, (PersonalizeError,)),
    ):
        try:
            render(cfg, folder / name)
            done[name] = "written"
        except (*errors, OSError, ValueError, KeyError, TypeError) as exc:
            done[name] = f"not written ({type(exc).__name__}: {exc})"
    return done


def _same(a: Any, b: Any) -> bool:
    def strip(x: Any) -> Any:
        return {k: v for k, v in x.items() if k not in VOLATILE} if isinstance(x, dict) else x

    return strip(json_safe(a)) == strip(json_safe(b))


def snapshot_cases(cfg: Config) -> Path | None:
    """Copy ``<processed>/cases.json`` to ``<results>/data/cases.json`` if it changed."""
    src = Path(cfg.paths.processed) / "cases.json"
    dst = Path(cfg.paths.results) / "data" / "cases.json"
    if not src.is_file():
        return dst if dst.is_file() else None
    data = src.read_bytes()
    if not dst.is_file() or dst.read_bytes() != data:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    return dst


def refresh_energy(cfg: Config, project: Path) -> Path:
    """``<results>/energy.json`` from the hardware and board files, if it changed."""
    path = Path(cfg.paths.results) / "energy.json"
    record = compute_energy(cfg, project / "hw" / "impl.json")
    old = None
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            old = None
    if old is None or not _same(old, record):
        write_results(path, record)
    return path


def check_run(cfg: Config, values: Values) -> None:
    """Refuse a config that is not the run Phase 4 chose."""
    sel = values.doc("project", "fp32/selection.json")
    if sel is None:
        return
    chosen = sel.get("chosen")
    run = next((r for r in sel.get("runs", default=[]) if r.get("run") == chosen), None)
    if run is None:
        return
    mine = (cfg.model.variant, len(cfg.data.channels))
    if (run.get("variant"), run.get("n_channels")) != mine:
        raise ReportError(
            f"Phase 4 chose {chosen} (fp32/selection.json), but this config is {mine[0]} with "
            f"{mine[1]} channels: run make report with the chosen run's config "
            "(decisions D49, D50), e.g. CONFIG=configs/experiments/external_ch8.yaml"
        )


def run_final_report(
    cfg: Config,
    project_cfg: Config,
    report_path: Path = DEFAULT_REPORT,
    config_name: str = "configs/experiments/external_ch8.yaml",
    refresh: bool = True,
) -> dict[str, Any]:
    """Write the report, its trace and its figure; return a short summary. With
    ``refresh`` off, nothing under the results folders is written."""
    run, project = Path(cfg.paths.results), Path(project_cfg.paths.results)
    values = Values({"run": run, "project": project})
    check_run(cfg, values)
    if refresh:
        snapshot_cases(cfg)
        refresh_energy(cfg, project)
    values = Values({"run": run, "project": project})
    inputs = Inputs(values, cfg.model.variant)
    report_path = Path(report_path)
    figure = None
    if inputs.personal is not None:
        write_curve_figure(report_path.parent / FIGURE, inputs.personal.data)
        figure = FIGURE.as_posix()
    prov = provenance(cfg)
    lines = [
        "# Final report: seizure-onset forecasting on an FPGA",
        "",
        f"*{NOT_A_DEVICE}*",
        "",
        f"Generated by `seizure report` (`make report CONFIG={config_name}`) from commit "
        f"`{prov['git_commit']}` at `{prov['generated_utc']}`; run results `{run.as_posix()}` "
        f"(config SHA-256 `{config_hash(cfg)[:12]}`), project results `{project.as_posix()}`. "
        f"Every number is read from a results file; `{trace_path(report_path).name}` gives "
        "each one's file and key.",
        "",
    ]
    lines += _summary(inputs)
    lines += _data(inputs)
    lines += _methods(inputs)
    lines += _results(inputs, figure)
    lines += _hardware(inputs)
    lines += _chain(inputs)
    lines += _limitations(inputs)
    lines += _reproduction(inputs, config_name)
    text = "\n".join(lines).rstrip() + "\n"
    write_report(report_path, text)
    trace = {
        "report": report_path.name,
        "roots": {name: p.as_posix() for name, p in values.roots.items()},
        "generated_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "numbers": values.trace,
    }
    trace_path(report_path).write_text(json.dumps(trace, indent=1) + "\n", encoding="utf-8")
    return {
        "report": report_path,
        "numbers": len(values.trace),
        "files": [d.key for d in inputs.used()],
    }
