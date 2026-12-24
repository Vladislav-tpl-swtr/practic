import csv, hashlib, io, urllib.request, zipfile
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Tweets.csv"
SOURCE = "https://www.kaggle.com/api/v1/datasets/download/crowdflower/twitter-airline-sentiment"
SHA = "ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e"
TASKS = {"airline_sentiment": "Тональность", "negativereason": "Причина негатива"}
CATS = {
    "airline_sentiment": ["positive", "neutral", "negative"],
    "negativereason": [
        "Customer Service Issue",
        "Late Flight",
        "Can't Tell",
        "Cancelled Flight",
        "Lost Luggage",
        "Bad Flight",
        "Flight Booking Problems",
        "Flight Attendant Complaints",
        "longlines",
        "Damaged Luggage",
    ],
}


def read_input():
    if not DATA.exists():
        print("Скачиваю архив Twitter US Airline Sentiment с Kaggle…")
        with urllib.request.urlopen(SOURCE, timeout=60) as r:
            raw = zipfile.ZipFile(io.BytesIO(r.read())).read("Tweets.csv")
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Версия файла на Kaggle изменилась. Проверьте Tweets.csv.")
        DATA.write_bytes(raw)
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA:
        raise ValueError(
            "Нужен оригинал Tweets.csv из архива Kaggle без пересохранения."
        )
    with DATA.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare(data, task):
    # Discard contradictory sentiment annotations before filtering negative tweets.
    groups = defaultdict(list)
    for r in data:
        groups[" ".join(r["text"].lower().split())].append(r)
    result = []
    for group in groups.values():
        a = group[0]
        if len({r["airline_sentiment"] for r in group}) > 1:
            continue
        if task == "negativereason" and a["airline_sentiment"] != "negative":
            continue
        if a[task] and len({r[task] for r in group}) == 1:
            result.append((a["tweet_id"], a["text"], a[task]))
    return result


def csvout(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
