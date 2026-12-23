"""Direct classification with iteratively selected demonstrations."""
from collections import Counter
from contextlib import contextmanager, closing
from datetime import datetime
import hashlib
import html
import json
import math
import os
import sqlite3
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
import model_queue as mq

MODELS = mq.PREFERRED
EMBED = 'text-embedding-nomic-embed-text-v1.5'
POLICIES = ('random', 'committee', 'diversity', 'hybrid')
# Candidate pool size, evaluation sample size, cumulative label budgets.
PROFILES = {'quick': (8, 6, (3,)), 'pilot': (24, 30, (3, 6, 12)),
            'full': (60, 1000, (3, 6, 12))}
SEED = 44
ICL_CONTEXT = 4096


def partition(lab, rows, profile):
    n, size, _ = PROFILES[profile]
    pool, test = lab.split(rows)
    # Reserve the same candidate set and validation block across all profiles.
    order = np.random.default_rng(SEED).permutation(pool)
    candidates = order[:n].tolist()
    if profile == 'full':
        _, sample = train_test_split(test, test_size=size, random_state=SEED,
                                     stratify=[rows[i][2] for i in test])
    else:
        sample = order[60:60+size]
    return candidates, list(sample)


def entropy(votes):
    if '__invalid__' in votes:
        return 0.0  # Invalid output is not evidence of disagreement.
    p = [n / len(votes) for n in Counter(votes).values()]
    return -sum(x * math.log(x) for x in p) / math.log(len(votes))


def select(policy, chosen, count, votes, vectors):
    """Only indices, committee predictions and vectors are available here."""
    selected = list(chosen)
    while len(selected) < count:
        def score(i):
            if policy == 'random':
                return 0.0  # order is a seeded random permutation
            h = entropy(votes[i]) if policy in ('committee', 'hybrid') else 0
            if policy == 'committee':
                return h
            distance = (1 - max(float(vectors[i] @ vectors[j]) for j in selected))/2 if selected else 0
            return distance if policy == 'diversity' else (h + distance)/2
        remaining = (i for i in range(len(vectors)) if i not in selected)
        selected.append(max(remaining, key=score))
    return selected


def embeddings(lab, candidates):
    # Explicitly load Nomic, so that JIT loading need not be enabled.
    inventory = lab.api('/api/v1/models')['models']
    item = next((x for x in inventory if x.get('type') == 'embedding' and
                 x.get('key','').split('/')[-1] == EMBED), None)
    if not item:
        raise RuntimeError('Скачайте в LM Studio '+EMBED+' для семантического отбора.')
    for model in inventory:
        if model.get('key') in MODELS:
            for inst in mq.instances(model):
                mq.unload(lab.api, inst['id'])
    loaded = mq.instances(item)
    ident = loaded[0]['id'] if loaded else lab.api('/api/v1/models/load',
                                                   {'model':item['key']})['instance_id']
    try:
        vectors = []
        for i in range(0,len(candidates),16):
            texts = ['clustering: '+row[1] for row in candidates[i:i+16]]
            data = lab.api('/v1/embeddings',dict(model=ident,input=texts))['data']
            data.sort(key=lambda r:r['index'])
            if [r['index'] for r in data] != list(range(len(texts))):
                raise ValueError('Некорректные индексы эмбеддингов.')
            vectors.extend(r['embedding'] for r in data)
        x = np.asarray(vectors, dtype=float)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.isfinite(x).all() or np.any(norm == 0):
            raise ValueError('Некорректные векторы Nomic.')
        return x/norm
    finally:
        if not loaded:
            lab.api('/api/v1/models/unload', {'instance_id':ident})


@contextmanager
def session(lab, key, settings):
    model = mq.activate(lab.api, key, MODELS, context=ICL_CONTEXT)
    lab.observed.pop(model.ident, None)
    try:
        yield model
    finally:
        settings.append(dict(key=key, **model._asdict(), stats=lab.observed.get(model.ident)))
        mq.unload(lab.api, model.ident)


def query(lab, db, model, task, row, demos):
    # The cache excludes the target label. Only labels already acquired appear here.
    pairs = [(r[1], r[2]) for r in demos]
    payload = ['icl-v1', model, task, lab.PROMPTS[task], lab.CATS[task], row[1], pairs]
    key = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
    old = db.execute('SELECT label, seconds FROM calls WHERE id=?',(key,)).fetchone()
    if old:
        return (*old, True)
    started = time.perf_counter()
    try:
        label, seconds = lab.predict(model, task, row[1], retry=True, demos=pairs)
    except lab.InvalidAnswer:
        label, seconds = '__invalid__', time.perf_counter()-started
    with db:
        db.execute('INSERT OR REPLACE INTO calls VALUES (?,?,?)',(key,label,seconds))
    return label, seconds, False


def assess(lab, task, expected, predicted):
    labels = lab.CATS[task]
    p,r,f,_ = precision_recall_fscore_support(expected,predicted,labels=labels,
                                               average='macro',zero_division=0)
    wf = precision_recall_fscore_support(expected,predicted,labels=labels,
                                         average='weighted',zero_division=0)[2]
    return dict(accuracy=accuracy_score(expected,predicted),macro_precision=p,
                macro_recall=r,macro_f1=f,weighted_f1=wf)


def experiment(lab, db, data, profile, out, config):
    _, size, budgets = PROFILES[profile]
    mq.choose(lab.api, automatic=True)
    pools, samples, vectors, paths = {}, {}, {}, {}
    references = []
    for task in lab.TASKS:
        rows = lab.prepare(data, task)
        candidates, test = partition(lab, rows, profile)
        pools[task] = [rows[i] for i in candidates]
        samples[task] = [rows[i] for i in test]
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC
        # The fully supervised reference has a separate, much larger label budget.
        train, _ = lab.split(rows)
        holdout = set(test)
        train = [rows[i] for i in train if i not in holdout]
        vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=30000, sublinear_tf=True)
        x = vec.fit_transform([row[1] for row in train])
        xt = vec.transform([row[1] for row in samples[task]])
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            for clf in (LogisticRegression(C=5,class_weight='balanced',max_iter=400),
                        LinearSVC(class_weight='balanced')):
                clf.fit(x,[row[2] for row in train])
                score=assess(lab,task,[row[2] for row in samples[task]],clf.predict(xt))
                references.append(dict(task=task,model=type(clf).__name__,labels=len(train),n=size,**score))
        lab.csvout(out/'supervised.csv',references)
        vectors[task] = embeddings(lab, pools[task])
        paths[task] = {p:[] for p in POLICIES}
    selections, ballots = [], []
    for budget in budgets:
        print(f'Отбор до {budget} примеров на задачу',flush=True)
        votes = {}
        # Re-evaluate the remaining unlabeled pool under each active strategy.
        for key in MODELS:
            with session(lab,key,config['sessions']) as model:
                for task, pool in pools.items():
                    for policy in ('committee','hybrid'):
                        prev = paths[task][policy]
                        for i,row in enumerate(pool):
                            if i in prev:
                                continue
                            slot = votes.setdefault((task,tuple(prev),i),{})
                            if key not in slot:
                                slot[key] = query(lab,db,model,task,row,[pool[j] for j in prev])[0]
        for task,pool in pools.items():
            for policy in POLICIES:
                prev = paths[task][policy]
                predictions = {}
                if policy in ('committee','hybrid'):
                    for i,row in enumerate(pool):
                        if i in prev:
                            continue
                        group = votes[task,tuple(prev),i]
                        predictions[i] = list(group.values())
                        ballots.append(dict(task=task,policy=policy,budget=budget,id=row[0],
                                            entropy=entropy(predictions[i]),**group))
                chosen = select(policy,prev,budget,predictions,vectors[task])
                # Simulate the oracle only after selecting the new batch.
                for j in chosen[len(prev):]:
                    selections.append(dict(task=task,policy=policy,budget=budget,
                                           position=chosen.index(j)+1,id=pool[j][0],label=pool[j][2]))
                paths[task][policy] = chosen
        lab.csvout(out/'selected.csv', selections)
        lab.csvout(out/'votes.csv', ballots)

    metrics, matrices, areas = [], [], []
    with (out/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        import csv
        writer = csv.writer(stream)
        writer.writerow(['task','model','policy','shots','id','expected','answer','seconds','cached'])
        for key in MODELS:
            with session(lab,key,config['sessions']) as model:
                for task,pool in pools.items():
                    plans = [('zero',0)] + [(p,k) for k in budgets for p in POLICIES]
                    curves = {p:[] for p in POLICIES}
                    for policy,k in plans:
                        demos = [pool[j] for j in paths[task][policy][:k]] if k else []
                        truth, answers, elapsed = [], [], []
                        for n,row in enumerate(samples[task],1):
                            y,seconds,cached = query(lab,db,model,task,row,demos)
                            truth.append(row[2])
                            answers.append(y)
                            elapsed.append(seconds)
                            writer.writerow([task,key,policy,k,row[0],row[2],y,seconds,cached])
                            if n%25 == 0 or n == size:
                                stream.flush()
                                print(f'{key} {task} {policy} {k} • {n}/{size}',flush=True)
                        score = assess(lab,task,truth,answers)
                        metrics.append(dict(task=task,model=key,policy=policy,shots=k,n=size,
                                            **score,invalid=answers.count('__invalid__'),mean_seconds=np.mean(elapsed)))
                        for p in (POLICIES if not k else [policy]):
                            curves[p].append(score['macro_f1'])
                        labels = lab.CATS[task] + ["__invalid__"]
                        cm = confusion_matrix(truth,answers,labels=labels)
                        for label,counts in zip(labels,cm):
                            matrices.append(dict(task=task,model=key,policy=policy,shots=k,
                                                 expected=label,**dict(zip(labels,counts))))
                        lab.csvout(out/'metrics.csv',metrics)
                    for policy,scores in curves.items():
                        areas.append(dict(task=task,model=key,policy=policy,
                                          normalized_aulc=np.trapezoid(scores,[0,*budgets])/budgets[-1]))
    lab.csvout(out/'aulc.csv',areas)
    for task in lab.TASKS:
        lab.csvout(out/f'confusion_{task}.csv',[r for r in matrices if r['task']==task])
    report(lab,out,metrics,areas,profile,budgets)


def report(lab,out,metrics,areas,profile,budgets):
    parts = ['''<!doctype html><html lang="ru"><meta charset="utf-8">
<title>AirlineLab · Active In-Context Learning</title>
<style>body{font:16px/1.5 system-ui;color:#18324a;background:#f1f5f8;max-width:980px;margin:40px auto;padding:0 12px}
section{background:white;padding:18px;border-radius:12px;margin:16px 0;overflow:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:8px;text-align:right;border-bottom:1px solid #e8eff5}td:first-child,th:first-child{text-align:left}
h2{margin-top:42px}h3{margin:0;color:#156876}small{color:#536678}</style>
<h1>Как выбор примеров влияет на Macro-F1</h1>''']
    sample = 'тестовая' if profile=='full' else 'проверочная'
    parts.append(f'<p>Режим {profile} · {sample} выборка · {metrics[0]["n"]} сообщений на задачу. '
                 'Нулевой столбец показывает общий результат без демонстраций. AULC нормирована на максимальное число примеров.</p>')
    names = dict(random='Случайный',committee='Разногласие',diversity='Разнообразие',hybrid='Гибридный')
    for task,title in lab.TASKS.items():
        parts.append(f'<h2>{title}</h2>')
        if task=='negativereason':
            parts.append('<p>Только сообщения с исходной негативной тональностью.</p>')
        for key in MODELS:
            scores={(r['policy'],r['shots']):r['macro_f1'] for r in metrics if r['task']==task and r['model']==key}
            parts.append(f'<section><h3>{html.escape(key)}</h3><table><tr><th>Отбор</th><th>0</th>'
                         +''.join(f'<th>{k}</th>' for k in budgets)+'<th>AULC</th></tr>')
            for p in POLICIES:
                values=[scores['zero',0]]+[scores[p,k] for k in budgets]
                area=next(r['normalized_aulc'] for r in areas if (r['task'],r['model'],r['policy'])==(task,key,p))
                parts.append(f'<tr><td>{names[p]}</td>'+''.join(
                    f'<td style="background:linear-gradient(to right,#c8eee5 {100*v:.2f}%,transparent 0)">{v:.3f}</td>'
                    for v in values)+f'<td>{area:.3f}</td></tr>')
            parts.append('</table></section>')
    parts.append('<small>Одна инициализация. Показатели по классам без примеров учитываются как нулевые. Полные метрики и матрицы ошибок сохранены в CSV.</small></html>')
    (out/'report.html').write_text(''.join(parts),encoding='utf-8')


def run(lab,profile):
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    name=f'icl_{profile}_{stamp}'
    root=lab.ROOT/'results'
    out=root/name
    archive_dir=root/'archives'
    archive_dir.mkdir(parents=True,exist_ok=True)
    out.mkdir()
    config=dict(profile=profile,seed=SEED,plan=PROFILES[profile],models=MODELS,
                context=ICL_CONTEXT,embedding=EMBED,alpha=.5,dataset=lab.SHA,sessions=[])
    start=time.monotonic()
    config['status']='partial'
    try:
        with closing(sqlite3.connect(lab.ROOT/'.icl-cache.sqlite')) as db:
            db.execute('CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY,label TEXT,seconds REAL)')
            experiment(lab,db,lab.read_input(),profile,out,config)
        config['status']='ok'
    finally:
        config['seconds']=time.monotonic()-start
        (out/'settings.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        suffix='' if config['status']=='ok' else '_partial'
        target=archive_dir/f'AirlineLab_{name}{suffix}.zip'
        with ZipFile(target,'x',ZIP_DEFLATED) as z:
            for path in out.iterdir():
                if path.suffix in ('.csv','.html','.json') and path.is_file() and not path.is_symlink():
                    z.write(path,path.name)
        print('Архив:',target)
    if os.name=='nt':
        os.startfile(str(archive_dir))
        os.startfile(str(out/'report.html'))
