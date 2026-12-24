"""Read a completed Full stage without extracting untrusted ZIP paths."""
import csv
import json
import math
from zipfile import ZipFile

STAGES = (12,20,30,40)


def previous(target):
    return STAGES[STAGES.index(target)-1]


def restore(path, config, pools, samples, paths, labels, voting):
    budgets = config['plan'][2][:-1]
    models = config['models']
    def check(ok):
        if not ok:
            raise ValueError(f'Архив {path.name} несовместим или неполон. Нужен этап до {budgets[-1]} включительно.')
    with ZipFile(path) as archive:
        def load(name):
            check(archive.getinfo(name).file_size < 32*1024*1024)
            return archive.read(name).decode('utf-8-sig')
        meta=json.loads(load('settings.json'))
        check(meta['status']=='ok' and meta['profile']=='full')
        check(meta['plan']==[60,200,list(budgets)])
        for k in ('seed','dataset','embedding','policies','models','hybrid_weights'):
            check(meta[k]==json.loads(json.dumps(config[k])))
        selections,ballots,records=[list(csv.DictReader(load(f+'.csv').splitlines()))
                                     for f in ('selected','votes','predictions')]
    for r in selections:
        r["position"]=int(r["position"])
        r["budget"]=int(r["budget"])
    expected_votes=set()
    expected_answers={}
    for task,pool in pools.items():
        by_id={r[0]:i for i,r in enumerate(pool)}
        for p in paths[task]:
            chosen=paths[task][p]
            for k in budgets:
                if p in voting:
                    expected_votes.update((task,p,k,r[0]) for i,r in enumerate(pool) if i not in chosen)
                for r in selections:
                    if (r['task'],r['policy'],int(r['budget']))!=(task,p,k):
                        continue
                    check(r['id'] in by_id)
                    i=by_id[r['id']]
                    check(i not in chosen and pool[i][2]==r['label'] and int(r['position'])==len(chosen)+1)
                    chosen.append(i)
                check(len(chosen)==k)
        plans=[('zero',0)]+[(p,k) for k in budgets for p in paths[task]]
        for m in models:
            for p,k in plans:
                for uid,_,y in samples[task]:
                    expected_answers[task,m,p,k,uid]=y
    check(len(selections)==len(pools)*len(config['policies'])*budgets[-1])
    for r in ballots:
        key=(r['task'],r['policy'],int(r['budget']),r['id'])
        check(key in expected_votes)
        expected_votes.remove(key)
    check(not expected_votes)
    answers={}
    for r in records:
        key=(r['task'],r['model'],r['policy'],int(r['shots']),r['id'])
        check(expected_answers.pop(key,None)==r['expected'])
        check(r['answer'] in [*labels[r['task']],'__invalid__'])
        sec=float(r['seconds'])
        check(math.isfinite(sec) and sec>=0)
        answers[key]=(r['answer'],sec,True)
    check(not expected_answers)
    return selections,ballots,answers
