"""Full-data benchmark. Only text is passed to the classifiers."""

import practice as p
import csv, json, hashlib, tarfile, time, urllib.request, re, os, shutil
from collections import Counter, defaultdict
from datetime import datetime
import dataset as lab
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support

ROOT = lab.ROOT
CACHE = ROOT / "results" / "corpora"
BANK = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
SOURCES = {
    "train.csv": BANK + "train.csv",
    "test.csv": BANK + "test.csv",
    "clinc.json": "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json",
    "bitext.csv": "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
    "massive.tar.gz": "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz",
    "ru.csv": "https://raw.githubusercontent.com/sismetanin/rureviews/master/women-clothing-accessories.3-class.balanced.csv",
}
HASHES = json.loads((ROOT / "corpora_sha256.json").read_text(encoding="utf8"))


def fetch(name):
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / name
    if not dest.exists():
        print("Загрузка", name, flush=True)
        with urllib.request.urlopen(SOURCES[name], timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != HASHES[name]:
            raise ValueError("Изменился исходный файл " + name)
        dest.write_bytes(data)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError("Проверьте файл " + str(dest))
    return dest


def read_csv(name):
    with fetch(name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t" if name == "ru.csv" else ","))


def clean(raw, official):
    # Keep a duplicate in the held-out partition in preference to training.
    groups = defaultdict(list)
    for text, label, split in raw:
        if text and text.strip() and label:
            groups[p.key(text)].append((text, label, split))
    counts = Counter()
    tr = []
    te = []
    for group in groups.values():
        counts["duplicates"] += len(group) - 1
        if len({v[1] for v in group}) > 1:
            counts["conflicts"] += 1
            continue
        text, label, split = max(group, key=lambda v: v[2] == "test")
        (te if split == "test" else tr).append((text, label))
    if not official:
        tr, te = train_test_split(
            tr, test_size=0.2, stratify=[y for _, y in tr], random_state=42
        )
    return tr, te, counts


def load(name, out):
    if name == "Airline":
        for t, (tr, _, te) in p.prepare(out).items():
            yield "Airline · " + lab.TASKS[t], [(x, y) for _, x, y in tr], [
                (x, y) for _, x, y in te
            ], None
    elif name == "BANKING77":
        raw = [
            (r["text"], r["category"], s)
            for s in ["train", "test"]
            for r in read_csv(s + ".csv")
        ]
        yield name, *clean(raw, True)
    elif name == "CLINC150":
        data = json.loads(fetch("clinc.json").read_text(encoding="utf8"))
        yield name, *clean(
            [(x, y, s) for s in ["train", "test"] for x, y in data[s]], True
        )
    elif name == "Bitext":
        rows = read_csv("bitext.csv")
        for col in ["category", "intent"]:
            yield name + " · " + col, *clean(
                [(r["instruction"], r[col], "") for r in rows], False
            )
    elif name == "RuReviews":
        yield name, *clean(
            [
                (r["review"], r["sentiment"].replace("neautral", "neutral"), "")
                for r in read_csv("ru.csv")
            ],
            False,
        )
    elif name == "MASSIVE":
        with tarfile.open(fetch("massive.tar.gz"), "r|gz") as archive:
            for item in archive:
                if (
                    item.name not in ["1.1/data/ru-RU.jsonl", "1.1/data/en-US.jsonl"]
                    or not item.isfile()
                ):
                    continue
                rows = [json.loads(line) for line in archive.extractfile(item)]
                for col in ["intent", "scenario"]:
                    yield name + " " + rows[0]["locale"] + " · " + col, *clean(
                        [
                            (r["utt"], r[col], r["partition"])
                            for r in rows
                            if r["partition"] in ["train", "test"]
                        ],
                        True,
                    )


def fingerprint(x):
    return " ".join(
        re.findall(r"\w+", re.sub(r"\{\{.*?\}\}|\d+", " slot ", x.casefold()))
    )


def limited(name, x, y, truth, labels, out):
    path = out / "random1000.csv"
    for seed in p.SEEDS:
        idx = p.np.random.default_rng(seed).permutation(len(y))[:1000]
        pred = p.train("LR", x[idx], y[idx]).predict(x[len(y) :])
        row = dict(
            dataset=name,
            seed=seed,
            labels=len(idx),
            covered=len(set(y[idx])),
            **p.metrics(truth, pred, labels),
        )
        new = not path.exists()
        with path.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if new:
                writer.writeheader()
            writer.writerow(row)


def evaluate(name, tr, te, counts, out, results, stats, classes):
    print(name, len(tr), len(te), flush=True)
    if {p.key(x) for x, _ in tr} & {p.key(x) for x, _ in te}:
        raise ValueError("Пересечение выборок")
    templates = {fingerprint(x) for x, _ in tr}
    overlap = sum(fingerprint(x) in templates for x, _ in te)
    enc = LabelEncoder().fit([y for _, y in tr])
    y = enc.transform([y for _, y in tr])
    truth = enc.transform([y for _, y in te])
    labels = list(range(len(enc.classes_)))
    stats.append(
        dict(
            dataset=name,
            train=len(tr),
            test=len(te),
            classes=len(labels),
            min_train=min(Counter(y).values()),
            max_train=max(Counter(y).values()),
            duplicates=counts["duplicates"] if counts is not None else "",
            conflicts=counts["conflicts"] if counts is not None else "",
            template_overlap=overlap,
        )
    )
    lab.csvout(out / "datasets.csv", stats)
    x = p.features([(None, t, None) for t, _ in tr + te], len(tr))
    limited(name, x, y, truth, labels, out)
    for model in p.NAMES:
        t = time.monotonic()
        pred = p.train(model, x[: len(tr)], y).predict(x[len(tr) :])
        row = dict(
            dataset=name,
            model=model,
            seconds=time.monotonic() - t,
            **p.metrics(truth, pred, labels),
        )
        print(model, round(row["macro_f1"], 4), round(row["seconds"], 1), flush=True)
        results.append(row)
        for label, (a, b, c, n) in zip(
            enc.classes_,
            zip(
                *precision_recall_fscore_support(
                    truth, pred, labels=labels, zero_division=0
                )
            ),
        ):
            classes.append(
                dict(
                    dataset=name,
                    model=model,
                    label=label,
                    precision=a,
                    recall=b,
                    f1=c,
                    support=n,
                )
            )
        lab.csvout(out / "metrics.csv", results)
    lab.csvout(out / "classes.csv", classes)


def benchmark(out):
    results = []
    stats = []
    classes = []
    errors = {}
    start = time.monotonic()
    for name in ["CLINC150", "BANKING77", "Bitext", "MASSIVE", "RuReviews", "Airline"]:
        try:
            for item in load(name, out):
                evaluate(*item, out, results, stats, classes)
        except Exception as e:
            errors[name] = str(e)
            print(name, "Ошибка", e, flush=True)
    p.dump(
        out / "run.json",
        dict(
            seconds=time.monotonic() - start,
            errors=errors,
            sources=SOURCES,
            sha256=HASHES,
        ),
    )


def bitext_check(out):
    # Sensitivity analysis only. Preserve the original fitted model and exclude
    # templated test cases close to the training set.
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    records = []
    for name, tr, te, _ in load("Bitext", out):
        vec = TfidfVectorizer(ngram_range=(1, 2), dtype=np.float32)
        xt = vec.fit_transform([fingerprint(t) for t, _ in tr])
        xv = vec.transform([fingerprint(t) for t, _ in te])
        top = np.concatenate(
            [
                (xv[i : i + 128] @ xt.T).max(axis=1).toarray().ravel()
                for i in range(0, len(te), 128)
            ]
        )
        x = p.features([(None, t, None) for t, y in tr + te], len(tr))
        enc = LabelEncoder().fit([y for _, y in tr])
        y = enc.transform([y for _, y in tr])
        gold = enc.transform([y for _, y in te])
        pred = p.train("LR", x[: len(tr)], y).predict(x[len(tr) :])
        for threshold in [1.01, 0.90, 0.75]:
            mask = top < threshold
            if mask.any():
                records.append(
                    dict(
                        dataset=name,
                        threshold=threshold,
                        remaining=int(mask.sum()),
                        excluded=int((~mask).sum()),
                        **p.metrics(
                            gold[mask], pred[mask], list(range(len(enc.classes_)))
                        ),
                    )
                )
    lab.csvout(out / "bitext_sensitivity.csv", records)


def report(out):
    from html import escape

    def rows(name):
        path = out / name
        if not path.exists():
            return []
        with path.open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def table(head, body):
        return (
            "<div><table><thead><tr>"
            + "".join("<th>" + v + "</th>" for v in head)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>" + "".join("<td>" + str(c) + "</td>" for c in line) + "</tr>"
                for line in body
            )
            + "</tbody></table></div>"
        )

    def num(x):
        return f"{float(x):.4f}".replace(".", ",")

    run = json.loads((out / "run.json").read_text(encoding="utf8"))
    scores = rows("metrics.csv")
    datasets = rows("datasets.csv")
    html = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>AirlineLab · Корпуса для классификации</title>
 <style>body{margin:4% auto;max-width:1080px;padding:0 18px;font:16px/1.55 system-ui;color:#162d41}h1,h2{line-height:1.15}h1{font-size:clamp(28px,4vw,44px)}h2{margin-top:42px}small,strong,a{color:#006d65}small{font-weight:bold;letter-spacing:1px}p{max-width:86ch}div{overflow:auto}table{width:100%;font-size:15px;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #d5e0e6;padding:10px 8px;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#edf4f6}aside{background:#e5f6ef;border-left:4px solid #007865;padding:16px}li{margin-bottom:8px}details{margin-top:20px}summary{cursor:pointer} @media print{body{margin:0}table{font-size:10px}div{overflow:visible}}</style>
 <small>AIRLINELAB &nbsp; / &nbsp; MAIN3 &nbsp; / &nbsp; 08</small>
 <h1>Выбор данных для активного обучения</h1>
 <p>Классификаторы обучены на всей доступной обучающей части каждой задачи. В ячейках показан Macro-F1 на отложенных текстах. Лучшее значение в строке выделено цветом.</p>
 <aside>Сравнивайте модели внутри строки. Высокий балл на командах голосовому ассистенту или синтетических инструкциях не доказывает такое же качество на обращениях в поддержку. Экономия разметки требует отдельного эксперимента.</aside>"""
    if run["errors"]:
        html += "<h2>Неполный запуск</h2><p>" + escape(str(run["errors"])) + "</p>"
    for title, prefixes in [
        ("Поддержка и банковские запросы", ("Airline", "BANKING", "Bitext")),
        ("Интенты и сценарии ассистентов", ("CLINC", "MASSIVE")),
        ("Отзывы покупателей", ("RuReviews",)),
    ]:
        data = []
        for d in datasets:
            name = d["dataset"]
            if not name.startswith(prefixes):
                continue
            m = {
                s["model"]: float(s["macro_f1"]) for s in scores if s["dataset"] == name
            }
            cells = [
                (
                    "—"
                    if n not in m
                    else (
                        "<strong>" + num(m[n]) + "</strong>"
                        if m[n] == max(m.values())
                        else num(m[n])
                    )
                )
                for n in p.NAMES
            ]
            data.append([name, d["classes"], d["train"], d["test"], *cells])
        if data:
            html += (
                "<h2>"
                + title
                + "</h2>"
                + table(["Задача", "Классы", "Train", "Test", *p.NAMES], data)
            )
    html += "<h2>Что даёт увеличение разметки</h2><p>Логистическая регрессия, 1 000 случайных меток, три старта. SD показывает разброс Macro-F1. Разница с полным обучением характеризует чувствительность к объёму данных. Это не выигрыш от активного отбора.</p>"
    small = rows("random1000.csv")
    lines = []
    for score in scores:
        if score["model"] != "LR":
            continue
        samples = [
            float(a["macro_f1"]) for a in small if a["dataset"] == score["dataset"]
        ]
        if len(samples) == 3:
            avg = p.np.mean(samples)
            lines.append(
                [
                    score["dataset"],
                    num(avg),
                    num(p.np.std(samples, ddof=1)),
                    num(score["macro_f1"]),
                    num(float(score["macro_f1"]) - avg),
                ]
            )
    html += table(["Задача", "1 000 меток", "SD", "Весь train", "Разница"], lines)
    html += "<h2>Проверка шаблонов Bitext</h2>"
    checks = rows("bitext_sensitivity.csv")
    if checks:
        html += "<p>Тот же LR без переобучения. Для каждой тестовой инструкции найдена ближайшая обучающая по косинусу TF-IDF слов и биграмм после замены чисел и полей шаблонов. В двух дополнительных срезах исключены тексты с близостью не ниже порога. Состав и сложность теста при этом меняются.</p>"
        html += table(
            ["Задача", "Порог", "Осталось", "Исключено", "Macro-F1 LR"],
            [
                [
                    d["dataset"],
                    "Весь тест" if float(d["threshold"]) > 1 else d["threshold"],
                    d["remaining"],
                    d["excluded"],
                    num(d["macro_f1"]),
                ]
                for d in checks
            ],
        )
    else:
        html += "<p>Нет результатов проверки.</p>"
    html += "<h2>Контроль качества данных</h2><p>Удалены повторы после приведения регистра и пробелов. Группы с конфликтующими ответами исключены. Совпадения шаблонов в последнем столбце показывают, сколько тестовых текстов имеют аналог в train после дополнительной замены чисел, полей и удаления пунктуации. Для Airline отдельный аудит приведён в audit.json.</p>"
    html += table(
        [
            "Задача",
            "Мин. класс train",
            "Макс. класс train",
            "Повторы",
            "Конфликты",
            "Шаблоны",
        ],
        [
            [
                d[k] or "—"
                for k in [
                    "dataset",
                    "min_train",
                    "max_train",
                    "duplicates",
                    "conflicts",
                    "template_overlap",
                ]
            ]
            for d in datasets
        ],
    )
    html += "<h2>Что именно измерено</h2><ul><li>Airline — исходное разбиение main3. Причины оцениваются только на однозначно размеченных негативных сообщениях.</li><li>BANKING77 — банковские намерения. Bitext — синтетические инструкции на английском, отдельно категории и намерения. Ответы службы поддержки не использованы.</li><li>CLINC150 — только известные намерения. MASSIVE — английские и русские запросы голосовому ассистенту. Языковые версии связаны переводом.</li><li>RuReviews — русскоязычные отзывы об одежде и аксессуарах, три класса тональности.</li><li>Для BANKING77, CLINC150 и MASSIVE сохранены исходные train/test с очисткой. Для Bitext и RuReviews использовано стратифицированное разбиение 80/20 с seed 42. Признаки TF-IDF обучены только на train.</li></ul>"
    html += (
        "<p>Время основного сравнения — "
        + str(round(run["seconds"]))
        + " с. Параметры, источники и дополнительные метрики находятся в архиве запуска.</p></html>"
    )
    (out / "report.html").write_text(html, encoding="utf8")


def finish(out):
    report(out)
    shutil.make_archive(str(out), "zip", out)
    print("Отчёт", out / "report.html")
    if os.name == "nt":
        os.startfile(str(out / "report.html"))


if __name__ == "__main__":
    out = ROOT / "results" / "datasets" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    benchmark(out)
    run = json.loads((out / "run.json").read_text(encoding="utf8"))
    if "Bitext" not in run["errors"]:
        try:
            bitext_check(out)
        except Exception as exc:
            run["errors"]["Bitext sensitivity"] = str(exc)
            p.dump(out / "run.json", run)
    finish(out)
    if run["errors"]:
        raise SystemExit("Часть данных недоступна. Подробности в run.json.")
