"""Fixed feature extraction, without any text generation."""

import practice as p
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse import hstack
from pathlib import Path
import hashlib, json, urllib.request
import dataset as lab
import compare_datasets as corpora

REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ASSETS = {
    "onnx/model_quint8_avx2.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
CACHE = lab.ROOT / "results" / "encoders"


def load(task, out):
    if task == "BANKING77":
        _, tr, te, counts = next(corpora.load(task, out))
        p.dump(out / "banking_audit.json", counts)
    else:
        tr, _, te = p.prepare(out)[p.S]
        tr, te = [[(t, y) for _, t, y in block] for block in (tr, te)]
    if {p.key(t) for t, _ in tr} & {p.key(t) for t, _ in te}:
        raise ValueError("Пересечение текстов")
    return tr, te


def asset(name):
    path = CACHE / Path(name).name
    if not path.exists():
        print("Загрузка MiniLM", name, flush=True)
        url = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REV}/{name}"
        with urllib.request.urlopen(url, timeout=180) as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != ASSETS[name]:
            raise ValueError("Неверная версия " + name)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != ASSETS[name]:
        raise ValueError("Повреждён файл " + str(path))
    return str(path)


def vectors(texts):
    CACHE.mkdir(exist_ok=True, parents=True)
    key = hashlib.sha256(json.dumps([REV, "mean-128-v1", texts]).encode()).hexdigest()
    path = CACHE / (key + ".npy")
    if path.exists():
        x = np.load(path, allow_pickle=False)
        if x.shape == (len(texts), 384) and np.isfinite(x).all():
            return x
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(asset("tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.enable_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        asset("onnx/model_quint8_avx2.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    result = np.empty((len(texts), 384), np.float32)
    order = np.argsort([len(t) for t in texts], kind="stable")
    for i in range(0, len(order), 32):
        idx = order[i : i + 32]
        batch = tok.encode_batch([texts[j] for j in idx])
        inputs = {
            k: np.asarray([getattr(e, v) for e in batch], dtype=np.int64)
            for k, v in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        hidden = session.run(
            None, {k.name: inputs[k.name] for k in session.get_inputs()}
        )[0]
        mask = inputs["attention_mask"][:, :, None].astype(np.float32)
        result[idx] = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        if i % 1024 == 0:
            print("MiniLM", i, len(order), flush=True)
    result = normalize(result)
    np.save(path, result)
    return result


def features(name, texts, n):
    if name == "MiniLM":
        return np.vstack([vectors(texts[:n]), vectors(texts[n:])])
    if name == "BoW":
        vec = CountVectorizer(
            token_pattern=r"(?u)\w+(?:['’]\w+)*|[^\w\s]",
            ngram_range=(1, 2),
            min_df=2,
            dtype=np.float32,
        )
    elif name == "Word":
        return p.features([(None, t, None) for t in texts], n)
    elif name == "Char":
        vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=30000,
            dtype=np.float32,
            sublinear_tf=True,
        )
    elif name == "Word+Char":
        return normalize(
            hstack([features(f, texts, n) for f in ("Word", "Char")], format="csr")
        )
    else:
        raise ValueError(name)
    return vec.fit(texts[:n]).transform(texts)
