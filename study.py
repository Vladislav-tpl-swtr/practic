"""AirlineLab 1.0: gold-only experiments with cached text representations."""

import practice as p
from representations import load, features, REV
from compare_datasets import HASHES
import dataset as lab
import numpy as np
from sklearn.preprocessing import LabelEncoder, normalize
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from datetime import datetime
import time, os, json, shutil, argparse, csv, hashlib
from pathlib import Path
from scipy.sparse import issparse

BUDGETS = {
    "BANKING77": [100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000],
    "Airline": p.B,
}
SEEDS = [44, 45, 46, 47, 48]
ROOT = lab.ROOT / "results" / "study"


def fit(name, x, y):
    if len(set(y)) == 1:
        return DummyClassifier(strategy="most_frequent").fit(x, y)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier

        return make_pipeline(
            SelectKBest(chi2, k=min(1500, x.shape[1])),
            LGBMClassifier(
                n_estimators=55,
                max_depth=5,
                learning_rate=0.1,
                reg_lambda=1,
                min_child_samples=10,
                n_jobs=2,
                random_state=42,
                verbosity=-1,
            ),
        ).fit(x, y)
    if name == "LR" and not issparse(x):
        return LogisticRegression(
            C=8, class_weight="balanced", max_iter=300, tol=0.0002, random_state=42
        ).fit(x, y)
    if name == "LinearSVC":
        return LinearSVC(
            C=2,
            class_weight="balanced",
            dual="auto",
            max_iter=20000 if issparse(x) else 3000,
            random_state=42,
        ).fit(x, y)
    if name not in p.NAMES:
        raise ValueError(name)
    return p.train(name, x, y)


def save(out, name, rows):
    tmp = out / (name + ".tmp")
    lab.csvout(tmp, rows)
    tmp.replace(out / name)


def dataset(task, out):
    tr, te = load(task, out)
    enc = LabelEncoder().fit([y for _, y in tr])
    texts = [x for x, _ in tr + te]
    y, truth = [enc.transform([y for _, y in block]) for block in (tr, te)]
    p.dump(
        out / (task + "_data.json"),
        dict(
            classes=enc.classes_.tolist(),
            train=len(tr),
            test=len(te),
            text_hashes=[hashlib.sha256(t.encode()).hexdigest() for t in texts],
        ),
    )
    return texts, y, truth


def baseline(task, data, out, rows):
    texts, y, truth = data
    n = len(y)
    for kind in ["Word", "BoW", "Char", "Word+Char", "MiniLM"]:
        print(task, kind, flush=True)
        t = time.monotonic()
        x = features(kind, texts, n)
        elapsed = time.monotonic() - t
        names = p.NAMES + ["LightGBM"] if kind == "Word" else ["LR", "LinearSVC"]
        for name in names:
            if any(
                r["task"] == task and r["representation"] == kind and r["model"] == name
                for r in rows
            ):
                continue
            print("Обучение", name, flush=True)
            start = time.monotonic()
            model = fit(name, x[:n], y)
            metrics = p.metrics(truth, model.predict(x[n:]), np.unique(y))
            print(name, round(metrics["macro_f1"], 4), flush=True)
            rows.append(
                dict(
                    task=task,
                    representation=kind,
                    model=name,
                    feature_s=elapsed,
                    fit_predict_s=time.monotonic() - start,
                    **metrics,
                )
            )
            save(out, "baselines.csv", rows)


def density(x):
    # Similarity to the five closest other pool texts, never to the test set.
    n = x.shape[0]
    result = []
    for start in range(0, n, 256):
        sims = x[start : start + 256] @ x.T
        if issparse(sims):
            sims = sims.toarray()
        i = np.arange(len(sims))
        sims[i, i + start] = -np.inf
        k = min(5, n - 1)
        result.extend(np.partition(sims, -k, axis=1)[:, -k:].mean(axis=1))
    return np.clip(result, 0, 1)


def select(method, x, idx, known, lr, count, typical):
    pool = np.setdiff1d(np.arange(x.shape[0]), idx)
    z = x[pool]
    prob = lr.predict_proba(z)
    u = -(prob * np.log(prob + 1e-14)).sum(1) / np.log(max(2, prob.shape[1]))
    if method == "Entropy":
        score = u
    elif method == "Least Confidence":
        score = 1 - prob.max(1)
    elif method == "Margin":
        pair = np.sort(np.c_[prob, np.zeros(len(pool))], axis=1)[:, -2:]
        score = 1 - (pair[:, 1] - pair[:, 0])
    elif method == "Committee":
        svc = fit("LinearSVC", x[idx], known)
        centers = normalize(
            np.vstack(
                [
                    np.asarray(x[idx[known == label]].mean(axis=0)).ravel()
                    for label in lr.classes_
                ]
            )
        )
        votes = [
            lr.classes_[prob.argmax(1)],
            svc.predict(z),
            lr.classes_[(z @ centers.T).argmax(1)],
        ]
        score = (
            sum(
                (votes[i] != votes[j]).astype(float)
                for i, j in [(0, 1), (0, 2), (1, 2)]
            )
            / 3
        )
    else:
        distance = []
        for start in range(0, len(pool), 512):
            sim = z[start : start + 512] @ x[idx].T
            best = sim.max(axis=1)
            if issparse(best):
                best = best.toarray()
            distance.extend(1 - np.asarray(best).ravel())
        d = np.asarray(distance)
        freq = np.array([(known == label).sum() for label in lr.classes_])
        balance = prob @ (freq.min() / freq)
        score = (
            d
            if method == "Diversity"
            else sum(
                v
                for component, v in zip("UDBR", [u, d, balance, typical[pool]])
                if method != "No " + component
            )
        )
    return pool[np.argsort(-score, kind="stable")[:count]]


def trajectory(x, y, xt, truth, typical, method, seed, budgets, task, kind):
    order = np.random.default_rng(seed).permutation(len(y))
    idx = order[: budgets[0]]
    rows = []
    labels = np.arange(len(np.unique(y)))
    for b in budgets:
        t = time.monotonic()
        if len(idx) < b:
            new = (
                order[len(idx) : b]
                if method == "Random"
                else select(method, x, idx, y[idx], lr, b - len(idx), typical)
            )
            idx = np.r_[idx, new]
        if len(np.unique(idx)) != b:
            raise ValueError("Повторный запрос метки")
        select_s = time.monotonic() - t
        t = time.monotonic()
        lr = fit("LR", x[idx], y[idx])
        scores = p.metrics(truth, lr.predict(xt), labels)
        rows.append(
            dict(
                task=task,
                model=kind,
                strategy=method,
                seed=seed,
                budget=b,
                covered=len(lr.classes_),
                selection_s=select_s,
                fit_predict_s=time.monotonic() - t,
                **scores,
            )
        )
    return rows, idx.tolist()


def active(task, data, out, kind, seeds, budgets, methods):
    texts, y, truth = data
    n = len(y)
    x = features(kind, texts, n)
    xt = x[n:]
    x = x[:n]
    t = time.monotonic()
    lr = fit("LR", x, y)
    full = dict(
        task=task,
        model=kind,
        strategy="Full",
        seed=0,
        budget=n,
        covered=len(lr.classes_),
        selection_s=0,
        **p.metrics(truth, lr.predict(xt), lr.classes_),
    )
    full["fit_predict_s"] = time.monotonic() - t
    rows = [full]
    paths = []
    typical = density(x)
    for seed in seeds:
        for method in methods:
            print(task, kind, seed, method, flush=True)
            cache = out / "checkpoints"
            cache.mkdir(exist_ok=True)
            file = cache / f"{task}_{kind}_{seed}_{method}.json"
            if file.exists():
                print("Использован сохранённый результат", flush=True)
                records, ids = json.loads(file.read_text(encoding="utf8"))
            else:
                records, ids = trajectory(
                    x, y, xt, truth, typical, method, seed, budgets, task, kind
                )
                tmp = file.with_suffix(".tmp")
                p.dump(tmp, [records, ids])
                tmp.replace(file)
            if [r["budget"] for r in records] != budgets or len(set(ids)) != budgets[
                -1
            ]:
                raise ValueError("Некорректная контрольная точка")
            rows.extend(records)
            paths.append(dict(seed=seed, strategy=method, indices=ids))
            save(out, f"{task}_{kind}_metrics.csv", rows)
            p.dump(out / f"{task}_{kind}_queries.json", paths)
    return rows


def settings(mode, kind="MiniLM"):
    tasks = ["BANKING77"] if mode in ("bank", "hybrid") else list(BUDGETS)
    methods = (
        p.METHODS
        if mode == "bank"
        else (
            ["Random", "Hybrid"] + p.ABLATIONS + ["No R"]
            if mode == "hybrid"
            else p.METHODS + p.ABLATIONS + ["No R"]
        )
    )
    return dict(
        version=1,
        mode=mode,
        encoder=REV,
        tasks=tasks,
        seeds=SEEDS[:1] if mode == "quick" else SEEDS,
        budgets={t: BUDGETS[t][:2] if mode == "quick" else BUDGETS[t] for t in tasks},
        representation=kind,
        methods=methods,
        banking_hashes={
            k: v for k, v in HASHES.items() if k in ("train.csv", "test.csv")
        },
        airline_hash=lab.SHA,
    )


def export(out):
    from study_report import build

    build(out)
    shutil.make_archive(str(out), "zip", out)
    print("Готово", out / "report.html", flush=True)
    if os.name == "nt":
        os.startfile(str(out / "report.html"))


def main():
    import warnings

    warnings.filterwarnings(
        "ignore", message="The number of unique classes is greater than 50%.*"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["bank", "hybrid", "final", "report", "features", "quick", "resume"],
    )
    parser.add_argument(
        "--representation", choices=["MiniLM", "Word", "Word+Char"], default="MiniLM"
    )
    args = parser.parse_args()
    if args.mode in ("report", "resume"):
        entries = [
            v.parent
            for v in sorted(ROOT.glob("*/settings.json"))
            if (v.parent / "done.json").exists() == (args.mode == "report")
        ]
        if not entries:
            raise SystemExit("Нет подходящего запуска версии 1.0.")
        out = entries[-1]
        if args.mode == "report":
            export(out)
            return
        cfg = json.loads((out / "settings.json").read_text(encoding="utf8"))
        if cfg != settings(cfg["mode"], cfg["representation"]):
            raise SystemExit("Параметры изменились, начните новый расчёт.")
    else:
        cfg = settings(args.mode, args.representation)
        out = ROOT / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + args.mode)
        out.mkdir(parents=True)
        p.dump(out / "settings.json", cfg)
    print("Папка запуска", out, flush=True)
    begin = time.monotonic()
    from study_report import read, build

    rows = read(out / "baselines.csv") if (out / "baselines.csv").exists() else []
    for task in cfg["tasks"]:
        data = dataset(task, out)
        if cfg["mode"] in ("final", "features"):
            baseline(task, data, out, rows)
        if cfg["mode"] != "features":
            active(
                task,
                data,
                out,
                cfg["representation"],
                cfg["seeds"],
                cfg["budgets"][task],
                cfg["methods"],
            )
        build(out)
    p.dump(out / "done.json", dict(last_session_s=time.monotonic() - begin))
    export(out)


if __name__ == "__main__":
    main()
