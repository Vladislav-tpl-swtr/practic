"""Standalone SVG and HTML reports for practice runs."""

from collections import defaultdict
import csv, json
import numpy as np
from dataset import TASKS, csvout

TITLES = {**TASKS, "cascade": "Каскад"}
COLORS = [
    "#455469",
    "#d26915",
    "#8c4196",
    "#2974ca",
    "#27814b",
    "#c63251",
    "#008486",
    "#917044",
    "#c0008b",
    "#507eb0",
]


def summarize(rows):
    groups = defaultdict(list)
    curves = defaultdict(list)
    full = {}
    for row in rows:
        task, model, method = [row[k] for k in ("task", "model", "strategy")]
        b = int(row["budget"])
        v = float(row["macro_f1"])
        groups[task, model, method, b].append(row)
        if method == "Full":
            full[task, model] = v
        else:
            curves[task, model, method, int(row["seed"])].append((b, v))
    summary = []
    for (task, model, method, b), g in groups.items():
        values = [float(r["macro_f1"]) for r in g]
        summary.append(
            dict(
                task=task,
                model=model,
                strategy=method,
                budget=b,
                n=len(g),
                **{
                    m: np.mean([float(r[m]) for r in g])
                    for m in ["accuracy", "precision", "recall", "macro_f1"]
                },
                sd=np.std(values, ddof=1) if len(values) > 1 else "",
            )
        )

    def first(k, threshold):
        return min((b for b, v in curves[k] if v >= threshold), default=None)

    scores = []
    for k, points in curves.items():
        task, model, method, seed = k
        b, v = zip(*sorted(points))
        target = 0.9 * full[task, model]
        hit = first(k, target)
        random = first((task, model, "Random", seed), target)
        scores.append(
            dict(
                task=task,
                model=model,
                strategy=method,
                seed=seed,
                aulc=np.trapezoid(v, b) / (max(b) - min(b)),
                target=target,
                labels=hit or "",
                random_labels=random or "",
                saving_pct=100 * (1 - hit / random) if hit and random else "",
            )
        )
    return summary, scores


def chart(curves):
    budgets = sorted(set(r["budget"] for r in curves))
    x = lambda b: 60 + 770 * np.log(b / budgets[0]) / np.log(budgets[-1] / budgets[0])
    y = lambda v: 290 - 260 * v
    body = '<svg viewBox="0 0 890 345" role="img" aria-label="Macro-F1 по числу меток">'
    for v in np.arange(0, 1.1, 0.2):
        body += f'<path d="M60 {y(v)}h770" stroke="#dee6ec"/><text x="15" y="{y(v)+5}">{v:.1f}</text>'
    for b in budgets:
        body += f'<text text-anchor="middle" x="{x(b)}" y="316">{b}</text>'
    legend = ""
    for color, name in zip(COLORS, dict.fromkeys(r["strategy"] for r in curves)):
        pts = " ".join(
            f"{x(r['budget'])},{y(r['macro_f1'])}"
            for r in sorted(curves, key=lambda r: r["budget"])
            if r["strategy"] == name
        )
        body += f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.8"/>'
        legend += f'<span style="color:{color}">● {name} &nbsp;</span>'
    return body + "</svg>" + legend


def table(headers, rows):
    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v) or "—"

    return (
        "<div><table><tr>"
        + "".join("<th>" + v for v in headers)
        + "</tr>"
        + "".join(
            "<tr>" + "".join("<td>" + fmt(v) for v in row) + "</tr>" for row in rows
        )
        + "</table></div>"
    )


def report(out):
    audit = json.loads((out / "audit.json").read_text(encoding="utf8"))
    mode = json.loads((out / "config.json").read_text(encoding="utf8"))["mode"]
    body = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AirlineLab · Практика</title>
 <style>body{font:16px/1.5 system-ui;color:#20364b;max-width:1000px;margin:4% auto;padding:0 16px}h2{border-top:3px solid #008486;padding-top:20px}div{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:8px;border-bottom:1px solid #dfe6ed}th:first-child,td:first-child{text-align:left}th{background:#edf5f5}svg{width:100%;font-size:14px}span{font-weight:bold}small{color:#007067}</style>"""
    body += f"<small>AIRLINELAB · MAIN3 · {mode.upper()}</small><h1>Активное обучение на обращениях авиапассажиров</h1>"
    body += f"<p>Исходных записей {audit['rows']}, точных повторов текста {audit['exact_repeats']}. Групп с противоречивой тональностью {audit['conflicts']['airline_sentiment']}. Близкие пары между выборками сохранены и могут повышать оценку качества.</p>"
    body += table(
        ["Задача", "Train", "Validation", "Test", "Близкие пары между частями"],
        [
            [
                title,
                *[sum(audit[t][k].values()) for k in ("train", "validation", "test")],
                audit[t]["cross_split_near"],
            ]
            for t, title in TASKS.items()
        ],
    )
    for t, title in TASKS.items():
        body += (
            "<details><summary>"
            + title
            + " · распределение классов</summary>"
            + table(
                ["Класс", "Train", "Validation", "Test"],
                [
                    [
                        c,
                        *[
                            audit[t][k].get(c, 0)
                            for k in ("train", "validation", "test")
                        ],
                    ]
                    for c in audit[t]["train"]
                ],
            )
            + "</details>"
        )
    if (out / "metrics.csv").exists():
        with (out / "metrics.csv").open(encoding="utf-8-sig") as f:
            summary, scores = summarize(list(csv.DictReader(f)))
        csvout(out / "summary.csv", summary)
        csvout(out / "efficiency.csv", scores)
        body += "<p>Графики показывают средний Macro-F1. По горизонтали число меток в логарифмической шкале. AULC вычислена на линейной шкале и нормирована на диапазон бюджетов. Цель равна 90% Macro-F1 модели на полном train. Экономия относительно Random усреднена только по парам, где обе стратегии достигли цели. Прочерк означает отсутствие оценки.</p>"
        for t, title in TITLES.items():
            body += "<h2>" + title + "</h2>"
            if t == "cascade":
                body += "<p>Десять причин и класс «нет жалобы». Бюджет указан на каждую из двух задач.</p>"
            data = [r for r in summary if r["task"] == t]
            body += table(
                ["Весь train", "Accuracy", "Precision", "Recall", "Macro-F1"],
                [
                    [
                        r[k]
                        for k in [
                            "model",
                            "accuracy",
                            "precision",
                            "recall",
                            "macro_f1",
                        ]
                    ]
                    for r in data
                    if r["strategy"] == "Full"
                ],
            )
            random = [
                dict(r, strategy=r["model"]) for r in data if r["strategy"] == "Random"
            ]
            if len(set(r["strategy"] for r in random)) > 2:
                body += "<h3>Модели при случайном отборе</h3>" + chart(random)
            for model in ["LR", "LinearSVC"]:
                curves = [
                    r for r in data if r["model"] == model and r["strategy"] != "Full"
                ]
                if not curves:
                    continue
                body += "<h3>" + model + "</h3>"
                if len(set(r["strategy"] for r in curves)) > 1:
                    body += chart(curves)
                lines = []
                for r in curves:
                    if r["budget"] != max(a["budget"] for a in curves):
                        continue
                    g = [
                        s
                        for s in scores
                        if s["model"] == model
                        and s["task"] == t
                        and s["strategy"] == r["strategy"]
                    ]
                    savings = [s["saving_pct"] for s in g if s["saving_pct"] != ""]
                    hits = [s["labels"] for s in g if s["labels"]]
                    lines.append(
                        [
                            r["strategy"],
                            r["macro_f1"],
                            r["sd"],
                            np.mean([s["aulc"] for s in g]),
                            f"{len(hits)}/{len(g)}",
                            np.median(hits) if hits else "",
                            len(savings),
                            round(np.mean(savings), 1) if savings else "",
                        ]
                    )
                body += table(
                    [
                        "Метод",
                        "F1 при " + str(max(r["budget"] for r in curves)),
                        "SD",
                        "AULC",
                        "Цель",
                        "Медиана меток",
                        "Пар",
                        "Экономия %",
                    ],
                    sorted(lines, key=lambda a: -a[3]),
                )
    (out / "report.html").write_text(body + "</html>", encoding="utf8")
