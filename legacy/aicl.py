"""Direct classification with iteratively selected demonstrations."""
from collections import Counter
from contextlib import contextmanager, closing
from datetime import datetime
import csv
import continuation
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
POLICIES = ('random', 'committee', 'diversity', 'balanced_hybrid')
VOTING = ('committee', 'balanced_hybrid')
# Candidate pool size, evaluation sample size, cumulative label budgets.
PROFILES = {'quick': (8, 6, (3,)), 'pilot': (24, 30, (3, 6, 12)),
            'medium': (60, 100, (3, 6, 12)),
            'full': (60, 200, (3, 6, 12))}
SEED = 44
ICL_CONTEXT = 4096


def partition(lab, rows, profile, seed=SEED):
    n, size, _ = PROFILES[profile]
    pool, test = lab.split(rows)
    # Reserve the same candidate set and validation block across all profiles.
    order = np.random.default_rng(SEED).permutation(pool)
    # Preserve the v0.3 validation samples, including across pool seeds.
    available = np.concatenate((order[:60], order[160:]))
    if seed != SEED:
        available = np.random.default_rng(seed).permutation(available)
    candidates = available[:n].tolist()
    if len(candidates) != n:
        raise ValueError('Недостаточно кандидатов')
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


def consensus(group):
    valid = Counter(x for x in group if x != '__invalid__')
    if not valid:
        return None
    leaders = [k for k in valid if valid[k] == max(valid.values())]
    return leaders[0] if len(leaders)==1 else None


def vote_mass(group):
    valid = Counter(x for x in group if x != '__invalid__')
    return {k:n/sum(valid.values()) for k,n in valid.items()}


def select(policy, chosen, count, votes, vectors, revealed=()):
    """Only previous rounds may contribute observed labels."""
    selected = list(chosen)
    balanced = policy in ('balanced', 'balanced_hybrid')
    counts = Counter(revealed)
    guesses = {i: vote_mass(v) for i,v in votes.items()} if balanced else {}
    while len(selected) < count:
        def score(i):
            if policy == 'random':
                return 0.0  # order is a seeded random permutation
            h = entropy(votes[i]) if policy in (*VOTING,"hybrid") else 0
            if policy == 'committee':
                return h
            if balanced:
                guess = guesses[i]
                deficit = sum(w/(1+counts[label]) for label,w in guess.items())
                if policy == 'balanced':
                    return deficit
            distance = (1 - max(float(vectors[i] @ vectors[j]) for j in selected))/2 if selected else 0
            if policy == 'balanced_hybrid':
                return (deficit + h + distance)/3
            return distance if policy == 'diversity' else (h + distance)/2
        remaining = (i for i in range(len(vectors)) if i not in selected)
        winner = max(remaining, key=score)
        selected.append(winner)
        if balanced:
            counts.update(guesses[winner])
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
def session(lab, key, settings, context=ICL_CONTEXT):
    model = mq.activate(lab.api, key, MODELS, context=context)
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
    _, size, budgets = config.get('plan', PROFILES[profile])
    context = config.get('context', ICL_CONTEXT)
    mq.choose(lab.api, automatic=True)
    pools, samples, vectors, paths = {}, {}, {}, {}
    training = {}
    for task in lab.TASKS:
        rows = lab.prepare(data, task)
        candidates, test = partition(lab, rows, profile, config.get('seed', SEED))
        pools[task] = [rows[i] for i in candidates]
        samples[task] = [rows[i] for i in test]
        train, _ = lab.split(rows)
        holdout = set(test)
        training[task] = [rows[i] for i in train if i not in holdout]

        paths[task] = {p:[] for p in POLICIES}
    selections, ballots = [], []
    progress = config.get('_progress') or Progress(profile, len(lab.TASKS), 1)
    restored = {}
    if config.get('source'):
        selections,ballots,restored=continuation.restore(
            lab.ROOT/config['source'],config,pools,samples,paths,lab.CATS,VOTING)
        progress.total=len(MODELS)*len(pools)*(len(VOTING)*(60-budgets[-2])+len(POLICIES)*size)
        print(f'Загружено {len(restored)} прогнозов. Новый этап — {budgets[-1]} примеров.',flush=True)
    for task in pools:
        vectors[task] = embeddings(lab, pools[task])
    for budget in (budgets[-1:] if restored else budgets):
        print(f'Отбор до {budget} примеров на задачу',flush=True)
        votes = {}
        # Re-evaluate the remaining unlabeled pool under each active strategy.
        for key in MODELS:
            with session(lab,key,config['sessions'],context) as model:
                for task, pool in pools.items():
                    for policy in VOTING:
                        prev = paths[task][policy]
                        for i,row in enumerate(pool):
                            if i in prev:
                                continue
                            slot = votes.setdefault((task,tuple(prev),i),{})
                            if key not in slot:
                                slot[key] = query(lab,db,model,task,row,[pool[j] for j in prev])[0]
                            progress.step()
        for task,pool in pools.items():
            for policy in POLICIES:
                prev = paths[task][policy]
                predictions = {}
                if policy in VOTING:
                    for i,row in enumerate(pool):
                        if i in prev:
                            continue
                        group = votes[task,tuple(prev),i]
                        predictions[i] = list(group.values())
                        ballots.append(dict(task=task,policy=policy,budget=budget,id=row[0],
                                            consensus=consensus(predictions[i]),entropy=entropy(predictions[i]),**group))
                chosen = select(policy,prev,budget,predictions,vectors[task],
                                [pool[j][2] for j in prev])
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
            with session(lab,key,config['sessions'],context) as model:
                for task,pool in pools.items():
                    plans = [('zero',0)] + [(p,k) for k in budgets for p in POLICIES]
                    curves = {p:[] for p in POLICIES}
                    for policy,k in plans:
                        demos = [pool[j] for j in paths[task][policy][:k]] if k else []
                        truth, answers, elapsed = [], [], []
                        for n,row in enumerate(samples[task],1):
                            if restored and k<budgets[-1]:
                                y,seconds,cached=restored[task,key,policy,k,row[0]]
                            else:
                                y,seconds,cached = query(lab,db,model,task,row,demos)
                                progress.step()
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
    distribution = []
    for task in lab.TASKS:
        for k in budgets:
            for policy in POLICIES:
                counts = Counter(r['label'] for r in selections if r['task']==task
                                 and r['policy']==policy and r['position']<=k)
                for label in lab.CATS[task]:
                    distribution.append(dict(task=task,shots=k,policy=policy,label=label,n=counts[label]))
    lab.csvout(out/'distribution.csv',distribution)
    report(lab,out,metrics,areas,profile,budgets,distribution)
    import comparison
    comparison.build(lab,out,training,samples,profile,MODELS,POLICIES,budgets)


def report(lab,out,metrics,areas,profile,budgets,distribution):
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
    names = dict(random='Случайный',committee='Разногласие',diversity='Разнообразие',hybrid='Гибридный',
                 balanced='Баланс',balanced_hybrid='Баланс + гибрид')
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
        parts.append('<section><h3>Открытые метки в демонстрациях</h3>')
        for k in budgets:
            parts.append(f'<details {"open" if k==budgets[-1] else ""}><summary>{k} примеров</summary>'
                         '<table><tr><th>Класс</th>'+''.join(f'<th>{names[p]}</th>' for p in POLICIES)+'</tr>')
            for label in lab.CATS[task]:
                cells = [r['n'] for r in distribution if r['task']==task and r['label']==label and r['shots']==k]
                parts.append(f'<tr><td>{html.escape(label)}</td>'+''.join(
                    f'<td style="background:linear-gradient(to right,#b5dafa {100*n/k}%,transparent 0)">{n}</td>'
                    for n in cells)+'</tr>')
            parts.append('</table></details>')
        parts.append('</section>')
    parts.append('<small>Одна инициализация. Показатели по классам без примеров учитываются как нулевые. Полные метрики и матрицы ошибок сохранены в CSV.</small></html>')
    (out/'details.html').write_text(''.join(parts),encoding='utf-8')


class Progress:
    def __init__(self, profile, tasks, repeats):
        pool,size,budgets = PROFILES[profile]
        votes = len(VOTING)*sum(pool-k for k in (0,*budgets[:-1]))
        self.total = repeats*len(MODELS)*tasks*(votes+size*(1+len(POLICIES)*len(budgets)))
        self.start = self.last = time.monotonic()
        self.done = 0

    def step(self):
        self.done += 1
        now = time.monotonic()
        if now-self.last >= 20 or self.done == self.total:
            minutes = (now-self.start)*(self.total-self.done)/self.done/60
            print(f'Общий прогресс {self.done}/{self.total} · осталось примерно {minutes:.0f} мин',flush=True)
            self.last = now


def summarize(lab, out, seeds):
    from collections import defaultdict
    grouped = defaultdict(list)
    page = ['<!doctype html><html lang="ru"><meta charset="utf-8"><title>AirlineLab 0.4</title>'
            '<style>body{max-width:950px;margin:40px auto;font:16px system-ui;color:#18324a}'
            'table{border-collapse:collapse;width:100%}td,th{padding:7px;border-bottom:1px solid #cde;text-align:left}'
            'a{color:#156876;margin-right:20px}</style><h1>Устойчивость отбора</h1>'
            '<p>Среднее и выборочное стандартное отклонение Macro-F1. Проверочные сообщения фиксированы. '
            'Меняется набор кандидатов. Δ рассчитана относительно случайного отбора с тем же бюджетом.</p>']
    for seed in seeds:
        folder = out/f'seed_{seed}'
        page.append(f'<a href="{folder.name}/report.html">Отчёт и распределения · {seed}</a>')
        with (folder/'metrics.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                grouped[r['task'],r['model'],int(r['shots']),r['policy']].append(float(r['macro_f1']))
    rows = []
    for task,title in lab.TASKS.items():
        page.append(f'<h2>{title}</h2><table><tr><th>Модель</th><th>Примеры</th><th>Метод</th>'
                    '<th>Macro-F1 ± SD</th><th>Δ</th></tr>')
        for (t,m,k,p),values in grouped.items():
            if t != task:
                continue
            avg,sd = np.mean(values),np.std(values,ddof=1)
            delta = avg-np.mean(grouped[t,m,k,'random']) if k else None
            rows.append(dict(task=t,model=m,shots=k,policy=p,runs=len(values),
                             mean_macro_f1=avg,sd_macro_f1=sd,delta_random=delta))
            diff = '—' if delta is None else f'{delta:+.3f}'
            page.append(f'<tr><td>{m}</td><td>{k}</td><td>{p}</td><td>{avg:.3f} ± {sd:.3f}</td><td>{diff}</td></tr>')
        page.append('</table>')
    lab.csvout(out/'summary.csv',rows)
    (out/'report.html').write_text(''.join(page)+'</html>',encoding='utf-8')


def run(lab,profile,target=None):
    seeds = [SEED,45,46] if profile=='repeat' else [SEED]
    mode = 'medium' if profile=='repeat' else profile
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    name=f'icl_{profile}_{target or 12}_{stamp}' if target else f'icl_{profile}_{stamp}'
    root=lab.ROOT/'results'
    out=root/name
    archive_dir=root/'archives'
    archive_dir.mkdir(parents=True,exist_ok=True)
    out.mkdir()
    config=dict(version='0.6.0',profile=profile,seeds=seeds,seed=SEED,policies=POLICIES,plan=PROFILES[mode],models=MODELS,
                context=ICL_CONTEXT,embedding=EMBED,hybrid_weights=[1/3]*3,dataset=lab.SHA,sessions=[])
    if target:
        prev=continuation.previous(target)
        source=lab.ROOT/f'resume_{prev}.zip'
        if not source.is_file():
            raise FileNotFoundError(f'Нужен {source.name} рядом с программой. Сначала завершите этап {prev}.')
        config.update(source=source.name,context=12288,plan=(60,200,(3,6,*continuation.STAGES[:continuation.STAGES.index(target)+1])))
    start=time.monotonic()
    config['status']='partial'
    try:
        with closing(sqlite3.connect(lab.ROOT/'.icl-cache.sqlite')) as db:
            db.execute('CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY,label TEXT,seconds REAL)')
            data = lab.read_input()
            progress = Progress(mode,len(lab.TASKS),len(seeds))
            for seed in seeds:
                folder = out if len(seeds)==1 else out/f'seed_{seed}'
                folder.mkdir(exist_ok=True)
                print(f'Выбор кандидатов · seed {seed}',flush=True)
                experiment(lab,db,data,mode,folder,dict(config,seed=seed,_progress=progress))
            if len(seeds)>1:
                summarize(lab,out,seeds)
        config['status']='ok'
    finally:
        config['seconds']=time.monotonic()-start
        (out/'settings.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        suffix='' if config['status']=='ok' else '_partial'
        target=archive_dir/f'AirlineLab_{name}{suffix}.zip'
        with ZipFile(target,'x',ZIP_DEFLATED) as z:
            for path in out.rglob('*'):
                if path.suffix in ('.csv','.html','.json','.png') and path.is_file() and not path.is_symlink():
                    z.write(path,path.relative_to(out))
        print('Архив:',target)
        if config['status']=='ok' and profile=='full':
            import shutil
            dest=lab.ROOT/f"resume_{config['plan'][2][-1]}.zip"
            tmp=dest.with_suffix('.tmp')
            shutil.copyfile(target,tmp)
            tmp.replace(dest)
            print('Контрольная точка:',dest)
    if os.name=='nt':
        os.startfile(str(archive_dir))
        os.startfile(str(out/'report.html'))
