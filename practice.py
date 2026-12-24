"""Reproducible active learning on Twitter US Airline Sentiment."""

import os

for var in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[var] = "1"
import argparse, json, time, shutil
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score

import dataset as lab

S, R = lab.TASKS
B = [12, 20, 40, 60, 100, 200, 500, 1000]


def key(t):
    return " ".join(t.lower().split())


def dump(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding="utf8")


def counts(rows):
    return dict(Counter(r[2] for r in rows))


def prepare(out):
    data = lab.read_input()
    groups = defaultdict(list)
    for r in data:
        groups[key(r["text"])].append((r[S], r[R]))
    audit = dict(
        rows=len(data),
        missing={k: sum(not r[k].strip() for r in data) for k in data[0]},
        exact_repeats=len(data) - len(set(r["text"] for r in data)),
        normalized_repeats=len(data) - len(groups),
        conflicts={
            t: sum(len(set(x[i] for x in g)) > 1 for g in groups.values())
            for i, t in enumerate([S, R])
        },
        joint={
            s: dict(Counter(r[R] or "∅" for r in data if r[S] == s))
            for s in lab.CATS[S]
        },
        chars_percentiles_0_25_50_75_100=np.percentile(
            [len(r["text"]) for r in data], [0, 25, 50, 75, 100]
        ).tolist(),
    )
    rows = {t: lab.prepare(data, t) for t in lab.TASKS}
    reason = {r[0]: r[2] for r in rows[R]}
    parts = {}
    manifest = []
    for t, rr in rows.items():
        if t == S:
            strata = [reason.get(i, y) for i, x, y in rr]
            pool, test = train_test_split(
                np.arange(len(rr)), test_size=0.2, stratify=strata, random_state=42
            )
            train, val = train_test_split(
                pool, test_size=0.125, stratify=np.array(strata)[pool], random_state=42
            )
            idx = [train, val, test]
            owner = {rr[i][0]: j for j, a in enumerate(idx) for i in a}
        else:
            idx = [[i for i, r in enumerate(rr) if owner[r[0]] == j] for j in range(3)]
        parts[t] = [[rr[i] for i in a] for a in idx]
        audit[t] = {}
        ids = set()
        texts = set()
        for name, block in zip(["train", "validation", "test"], parts[t]):
            audit[t][name] = counts(block)
            for i, x, y in block:
                assert i not in ids and key(x) not in texts
                ids.add(i)
                texts.add(key(x))
                manifest.append(dict(task=t, id=i, split=name))
        m = TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2)
        ).fit_transform([x for i, x, y in rr])
        which = np.empty(len(rr), int)
        for j, a in enumerate(idx):
            which[a] = j
        near = cross = 0
        for start in range(0, len(rr), 256):
            z = (m[start : start + 256] @ m.T).tocoo()
            mask = (z.data >= 0.9) & (z.row + start < z.col)
            near += int(mask.sum())
            cross += int((mask & (which[z.row + start] != which[z.col])).sum())
        audit[t].update(near_pairs=near, cross_split_near=cross)
    dump(out / "audit.json", audit)
    lab.csvout(out / "split.csv", manifest)
    return parts


def features(rows, n):
    v = TfidfVectorizer(
        token_pattern=r"(?u)\w+(?:['’]\w+)*|[^\w\s]",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )
    v.fit([r[1] for r in rows[:n]])
    return v.transform([r[1] for r in rows])


from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.preprocessing import LabelEncoder
from scipy.special import softmax

B += [2000]
SEEDS = [44, 45, 46]
METHODS = [
    "Random",
    "Least Confidence",
    "Margin",
    "Entropy",
    "Diversity",
    "Committee",
    "Hybrid",
]
ABLATIONS = ["No U", "No D", "No B"]
GRID = [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)]
NAMES = ["LR", "LinearSVC", "MNB", "XGBoost"]


def train(name, x, y):
    if len(set(y)) == 1:
        return DummyClassifier(strategy="most_frequent").fit(x, y)
    if name == "LR":
        model = OneVsRestClassifier(
            LogisticRegression(
                C=8, class_weight="balanced", solver="liblinear", random_state=42
            )
        )
    elif name == "LinearSVC":
        model = LinearSVC(C=2, class_weight="balanced", random_state=42)
    elif name == "MNB":
        model = MultinomialNB(alpha=0.1)
    else:
        from xgboost import XGBClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.feature_selection import SelectKBest, chi2

        # The feature ranking is fitted only on already labelled rows.
        model = make_pipeline(
            SelectKBest(chi2, k=min(1500, x.shape[1])),
            XGBClassifier(
                n_estimators=55,
                max_depth=5,
                learning_rate=0.2,
                tree_method="hist",
                n_jobs=2,
                random_state=42,
            ),
        )
    return model.fit(x, y)


def query(method, x, idx, y, k, weights):
    pool = np.setdiff1d(np.arange(x.shape[0]), idx)
    z = x[pool]
    lr = train("LR", x[idx], y)
    p = lr.predict_proba(z)
    entropy = -(p * np.log(p + 1e-15)).sum(1) / np.log(max(2, p.shape[1]))
    if method == "Least Confidence":
        score = 1 - p.max(1)
    elif method == "Margin":
        score = (
            1 - np.diff(np.sort(np.c_[p, np.zeros(len(pool))])[:, -2:], axis=1).ravel()
        )
    elif method == "Entropy":
        score = entropy
    elif method == "Committee":
        votes = [lr.predict(z)] + [
            train(m, x[idx], y).predict(z) for m in ["LinearSVC", "MNB"]
        ]
        score = (
            sum(
                (votes[i] != votes[j]).astype(float)
                for i, j in [(0, 1), (1, 2), (0, 2)]
            )
            / 3
        )
    else:
        # Score the whole batch against the previous round only.
        distance = 1 - (z @ x[idx].T).max(axis=1).toarray().ravel()
        freq = Counter(y)
        balance = p @ np.array(
            [min(freq.values()) / freq[label] for label in lr.classes_]
        )
        score = (
            distance
            if method == "Diversity"
            else sum(
                w * v
                for name, w, v in zip("UDB", weights, [entropy, distance, balance])
                if method != "No " + name
            )
        )
    return pool[np.argsort(-score, kind="stable")[:k]].tolist()


def trajectory(x, y, seed, method, budgets, w):
    order = np.random.default_rng(seed).permutation(len(y)).tolist()
    idx = order[: budgets[0]]
    for b in budgets:
        if b > len(idx):
            idx += (
                order[len(idx) : b]
                if method == "Random"
                else query(method, x, idx, y[idx], b - len(idx), w)
            )
        assert len(set(idx)) == b
        yield idx.copy()


def tune(x, y, task, out):
    # Simulate annotation on validation alone. No train labels spent on grid search.
    pool, hold = train_test_split(
        np.arange(len(y)), test_size=0.3, random_state=42, stratify=y
    )
    records = []
    for w in GRID:
        scores = []
        for idx in trajectory(x[pool], y[pool], 44, "Hybrid", [12, 40, 100, 200], w):
            pred = train("LR", x[pool[idx]], y[pool[idx]]).predict(x[hold])
            scores.append(f1_score(y[hold], pred, average="macro", zero_division=0))
        records.append(dict(weights=str(w), validation=float(np.mean(scores[1:]))))
    lab.csvout(out / (task + "_weights.csv"), records)
    return GRID[int(np.argmax([r["validation"] for r in records]))]


def metrics(truth, pred, labels):
    p, r, f, _ = precision_recall_fscore_support(
        truth, pred, labels=labels, average="macro", zero_division=0
    )
    return dict(accuracy=accuracy_score(truth, pred), precision=p, recall=r, macro_f1=f)


def plan(mode):
    if mode == "models":
        return ["Random"]
    if mode == "hybrid":
        return ["Random", "Hybrid"] + ABLATIONS
    if mode == "active":
        return METHODS
    return METHODS + ABLATIONS


def experiment(parts, out, mode):
    rows = []
    paths = []
    predictions = {}
    smoke = mode == "smoke"
    budgets = B[:3] if smoke else B
    seeds = SEEDS[:1] if smoke else SEEDS
    for task, (tr, val, test) in parts.items():
        testset = parts[S][2]
        enc = LabelEncoder().fit(lab.CATS[task])
        y = enc.transform([r[2] for r in tr])
        ids = {i: v for i, _, v in test}
        mask = [j for j, r in enumerate(testset) if r[0] in ids]
        expected = [ids[testset[j][0]] for j in mask]
        allx = features(tr + val + testset, len(tr))
        x = allx[: len(tr)]
        xt = allx[-len(testset) :]
        w = tune(
            allx[len(tr) : -len(testset)], enc.transform([r[2] for r in val]), task, out
        )

        def evaluate(idx, seed, method, name, selection):
            t = time.perf_counter()
            local = LabelEncoder().fit(y[idx])
            model = train(name, x[idx], local.transform(y[idx]))
            pred = enc.inverse_transform(local.inverse_transform(model.predict(xt)))
            common = dict(seed=seed, strategy=method, model=name, budget=len(idx))
            row = dict(
                **common,
                task=task,
                selection_s=selection,
                fit_predict_s=time.perf_counter() - t
            )
            rows.append(dict(row, **metrics(expected, pred[mask], lab.CATS[task])))
            key = seed, method, name
            if task == S:
                predictions[key, len(idx)] = pred
            else:
                first = predictions.pop(
                    (key, len(parts[S][0]) if method == "Full" else len(idx))
                )
                truth = [ids.get(i, "none") for i, _, _ in testset]
                cascade = [
                    v if s == "negative" else "none" for s, v in zip(first, pred)
                ]
                rows.append(
                    dict(
                        row,
                        task="cascade",
                        selection_s="",
                        fit_predict_s="",
                        **metrics(truth, cascade, ["none"] + lab.CATS[R])
                    )
                )

        for name in NAMES:
            print(task, "full", name, flush=True)
            evaluate(np.arange(len(y)), 0, "Full", name, 0)
        for seed in seeds:
            for method in plan(mode):
                print(task, seed, method, flush=True)
                t = time.perf_counter()
                for idx in trajectory(x, y, seed, method, budgets, w):
                    elapsed = time.perf_counter() - t
                    models = (
                        NAMES
                        if method == "Random" and mode in ("models", "all", "smoke")
                        else NAMES[:2]
                    )
                    for name in models:
                        evaluate(idx, seed, method, name, elapsed)
                    t = time.perf_counter()
                paths.append(
                    dict(
                        task=task,
                        seed=seed,
                        strategy=method,
                        ids=[tr[i][0] for i in idx],
                    )
                )
                lab.csvout(out / "metrics.csv", rows)
                dump(out / "queries.json", paths)
    return rows


def main():
    from reporting import report

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["data", "models", "active", "hybrid", "all", "report", "smoke"]
    )
    mode = parser.parse_args().mode
    root = lab.ROOT / "results" / "practice"
    if mode == "report":
        runs = sorted(root.glob("*/report.html"))
        if not runs:
            raise SystemExit("Сначала запустите эксперимент.")
        out = runs[-1].parent
        report(out)
    else:
        out = root / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + mode)
        out.mkdir(parents=True)
        started = time.perf_counter()
        print("Подготовка данных и проверка дубликатов…", flush=True)
        parts = prepare(out)
        if mode != "data":
            experiment(parts, out, mode)
        dump(
            out / "config.json",
            dict(
                mode=mode,
                seconds=time.perf_counter() - started,
                sha256=lab.SHA,
                split_seed=42,
                seeds=SEEDS[:1] if mode == "smoke" else SEEDS,
                budgets=B[:3] if mode == "smoke" else B,
            ),
        )
        report(out)
        shutil.make_archive(str(out), "zip", out)
    print("Отчёт", out / "report.html")
    if os.name == "nt":
        os.startfile(str(out / "report.html"))


if __name__ == "__main__":
    main()
