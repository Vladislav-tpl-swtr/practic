"""Offline summaries. All thresholds are descriptive, never used for selection."""

import csv, json
from collections import defaultdict
import numpy as np
from reporting import summarize, table, chart
from dataset import csvout


def threshold_rows(rows):
    answer = []
    groups = defaultdict(list)
    for r in rows:
        if r["strategy"] != "Full":
            groups[r["task"], r["model"], int(r["seed"]), r["strategy"]].append(r)
    for (task, kind, seed, name), items in groups.items():
        if task != "BANKING77":
            continue

        def hit(points):
            return min(
                (int(r["budget"]) for r in points if float(r["macro_f1"]) >= 0.85),
                default=None,
            )

        a = hit(items)
        b = hit(groups[task, kind, seed, "Random"])
        answer.append(
            dict(
                task=task,
                model=kind,
                seed=seed,
                strategy=name,
                target=0.85,
                labels=a or "",
                random_labels=b or "",
                saving_pct=100 * (1 - a / b) if a and b else "",
            )
        )
    return answer


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def hits(group):
    values = [s["labels"] for s in group if s["labels"] != ""]
    saving = [s["saving_pct"] for s in group if s["saving_pct"] != ""]
    return [
        f"{len(values)}/{len(group)}",
        int(np.median(values)) if values else "",
        len(saving),
        f"{np.mean(saving):.1f}%" if saving else "",
    ]


def paired_results(eff):
    reference = {
        (r["task"], r["model"], r["seed"]): r["aulc"]
        for r in eff
        if r["strategy"] == "Random"
    }
    paired = []
    for r in eff:
        random = reference[r["task"], r["model"], r["seed"]]
        paired.append(dict(r, random_aulc=random, delta_aulc=r["aulc"] - random))
    return paired


def build(out):
    cfg = json.loads((out / "settings.json").read_text(encoding="utf8"))
    body = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AirlineLab · Активное обучение</title><style>
 body{font:16px/1.5 system-ui;color:#172f47;max-width:1120px;padding:0 20px;margin:4% auto}
 h1,h2{line-height:1.2}small,strong{color:#00685e}small{font-weight:bold;letter-spacing:1px}
 h2{border-top:2px solid #097e74;padding-top:24px;margin-top:45px}
 table{width:100%;border-collapse:collapse;font:15px system-ui;font-variant-numeric:tabular-nums}div{overflow:auto}
 th,td{border-bottom:1px solid #dde4ea;padding:9px;text-align:right;white-space:nowrap}th{background:#edf5f5}th:first-child,td:first-child{text-align:left}
 svg{width:100%;font-size:14px}span{font-weight:600}p{max-width:87ch}aside{background:#edf5f5;border-left:4px solid #008477;padding:16px}summary{cursor:pointer}
 @media print{body{margin:0}table{font-size:10px}div{overflow:visible}svg{max-height:300px}}</style>"""
    body += f"<small>AIRLINELAB 1.0 · {cfg['mode'].upper()}</small><h1>Сколько обращений нужно разметить?</h1>"
    if cfg["mode"] == "quick":
        body += "<aside>Проверочный запуск. Сокращённые бюджеты и один старт.</aside>"
    body += "<p>В BANKING77 определяем одно из 77 намерений клиента. В Airline определяем тональность по трём классам. Эксперт открывает эталонную метку каждого выбранного текста. Учитываем стартовую разметку.</p>"
    if (out / "baselines.csv").exists():
        data = read(out / "baselines.csv")
        body += "<h2>Классификаторы и признаки на всём train</h2><p>Macro-F1 на тесте. Все пять моделей сравниваются на словесном TF-IDF. Для LR и LinearSVC дополнительно меняется представление текста. Прочерк означает, что сочетание не запускалось. Сравнение LR включает смену схемы обучения с «один против остальных» на мультиномиальную для MiniLM. Для сопоставления признаков с одним типом классификатора используйте LinearSVC.</p>"
        for t in cfg["tasks"]:
            models = ["LR", "LinearSVC", "MNB", "XGBoost", "LightGBM"]
            matrix = {
                (r["representation"], r["model"]): float(r["macro_f1"])
                for r in data
                if r["task"] == t
            }
            body += f"<h3>{t}</h3>" + table(
                ["Признаки", *models],
                [
                    [kind, *[matrix.get((kind, m), "") for m in models]]
                    for kind in ["BoW", "Word", "Char", "Word+Char", "MiniLM"]
                ],
            )
    rows = [r for f in sorted(out.glob("*_metrics.csv")) for r in read(f)]
    if rows:
        summary, eff = summarize(rows)
        fixed = threshold_rows(rows)
        for file, items in [
            ("metrics", rows),
            ("summary", summary),
            ("efficiency", paired_results(eff)),
            ("target85", fixed),
        ]:
            if items:
                csvout(out / (file + ".csv"), items)
        body += "<h2>Стратегии отбора</h2><p>По горизонтали число меток в логарифмической шкале, по вертикали средний Macro-F1 логистической регрессии. AULC — площадь под кривой на линейной шкале, делённая на ширину диапазона. Δ — разница AULC со случайным отбором. «Побед» — число стартов с AULC выше Random на том же старте. SD отражает разброс финального Macro-F1 по стартам.</p>"
        body += "<aside>«Достигли» показывает число запусков, в которых достигнут порог. Медиана рассчитана только по успешным запускам. Экономия относительно Random вычисляется только при достижении цели обеими стратегиями с одним seed. Отрицательная экономия означает перерасход. При отсутствии пар оценка не выводится.</aside>"
        for task, kind in sorted({(r["task"], r["model"]) for r in summary}):
            subset = lambda seq: [
                s for s in seq if s["task"] == task and s["model"] == kind
            ]
            group = subset(summary)
            full = next(r["macro_f1"] for r in group if r["strategy"] == "Full")
            curves = [r for r in group if r["strategy"] != "Full"]
            last = max(r["budget"] for r in curves)
            body += f"<h2>{task} · {kind}</h2><p>Macro-F1 на всём train <strong>{full:.4f}</strong>. Относительный порог <strong>{.9*full:.4f}</strong>.</p>"
            for title, ab in [
                ("Основные стратегии", False),
                ("Вклад компонентов гибрида", True),
            ]:
                points = [
                    r
                    for r in curves
                    if r["strategy"].startswith("No ") == ab
                    or r["strategy"] in ("Hybrid", "Random")
                ]
                if len(set(r["strategy"] for r in points)) > 2:
                    body += "<h3>" + title + "</h3>" + chart(points)
            control = np.mean(
                [r["aulc"] for r in subset(eff) if r["strategy"] == "Random"]
            )
            lines = []
            for r in curves:
                if r["budget"] != last:
                    continue
                name = r["strategy"]
                runs = [v for v in subset(eff) if v["strategy"] == name]
                avg = np.mean([v["aulc"] for v in runs])
                wins = sum(
                    v["delta_aulc"] > 1e-10
                    for v in paired_results(subset(eff))
                    if v["strategy"] == name
                )
                lines.append(
                    [
                        name,
                        r["macro_f1"],
                        r["sd"],
                        avg,
                        avg - control,
                        str(wins) + "/" + str(len(runs)) if name != "Random" else "",
                        *hits(runs),
                    ]
                )
            head = ["Достигли", "Медиана меток", "Пар", "Экономия"]
            body += "<h3>Цель — 90% качества на всём train</h3>" + table(
                ["Метод", f"F1 при {last}", "SD", "AULC", "Δ", "Побед", *head],
                sorted(lines, key=lambda a: -a[3]),
            )
            if task == "BANKING77":
                body += "<h3>Фиксированная цель Macro-F1 ≥ 0,85</h3>" + table(
                    ["Метод", *head],
                    [
                        [
                            line[0],
                            *hits(
                                [v for v in subset(fixed) if v["strategy"] == line[0]]
                            ),
                        ]
                        for line in lines
                    ],
                )
            body += (
                "<details><summary>Числа для всех точек кривой</summary>"
                + table(
                    [
                        "Метод",
                        "Бюджет",
                        "Стартов",
                        "Accuracy",
                        "Precision",
                        "Recall",
                        "Macro-F1",
                    ],
                    [
                        [
                            r[k]
                            for k in (
                                "strategy",
                                "budget",
                                "n",
                                "accuracy",
                                "precision",
                                "recall",
                                "macro_f1",
                            )
                        ]
                        for r in curves
                    ],
                )
                + "</details>"
            )
        body += "<p>Hybrid объединяет энтропию U, расстояние до размеченных D, баланс классов B и близость к пяти соседям R. Варианты No отключают по одному слагаемому. Близость к соседям не гарантирует корректности метки.</p>"
    (out / "report.html").write_text(body + "</html>", encoding="utf8")
