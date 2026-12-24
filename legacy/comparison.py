"""Paired evaluation on identical demonstrations and held-out examples."""
import csv
import time
from collections import Counter, defaultdict
from html import escape

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from aicl import assess

ML = ('Logistic Regression', 'Linear SVM')
NAMES = {'random':'Random','committee':'Committee','diversity':'Diversity',
         'balanced_hybrid':'Balanced Hybrid','hybrid':'Hybrid','zero':'Zero-shot'}
COLORS = ['#1555a5','#00917e','#dc7025','#7947ac']


def classical(train, test, name):
    start = time.perf_counter()
    labels = [r[2] for r in train]
    if len(set(labels)) == 1:
        return [labels[0]]*len(test),0.,None,'constant'
    vec = TfidfVectorizer(ngram_range=(1,2),min_df=1 if len(train)<100 else 2,
                          max_features=30000,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b' if len(train)<100 else r'(?u)\b\w\w+\b')
    try:
        x = vec.fit_transform([r[1] for r in train])
    except ValueError as exc:
        if 'empty vocabulary' not in str(exc):
            raise
        return [Counter(labels).most_common(1)[0][0]]*len(test),0.,None,'empty'
    clf = (LogisticRegression(C=5,class_weight='balanced',max_iter=400) if name==ML[0]
           else LinearSVC(class_weight='balanced',random_state=44))
    clf.fit(x,labels)
    fitted = time.perf_counter()
    answers = clf.predict(vec.transform([r[1] for r in test]))
    return list(answers),fitted-start,(time.perf_counter()-fitted)/len(test),'fit'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def build(lab,out,training,samples,profile,models,policies,budgets):
    grouped = defaultdict(list)
    for r in read(out/'predictions.csv'):
        if r['model'] in models and r['policy'] in ('zero',*policies):
            grouped[r['task'],r['model'],r['policy'],int(r['shots'])].append(r)
    selected = read(out/'selected.csv')
    scores,refs,answers,classes,matrices = [],[],[],[],[]
    for task,test in samples.items():
        lookup = {str(r[0]):r for r in training[task]}
        truth = [r[2] for r in test]
        labels = lab.CATS[task]
        ids = [str(r[0]) for r in test]
        if set(ids)&lookup.keys() or len(set(ids))!=len(ids):
            raise ValueError('Пересечение выборок или повтор id')
        def record(name,policy,k,pred,seconds,fit=None,status='llm'):
            info = dict(task=task,model=name,policy=policy,shots=k)
            scores.append(dict(**info,n=len(test),**assess(lab,task,truth,pred),
                               mean_seconds=seconds,fit_seconds=fit,status=status,
                               invalid=pred.count('__invalid__')))
            if policy=='full_train':
                refs.append(dict(task=task,model=name,labels=k,n=len(test),**assess(lab,task,truth,pred)))
            if name in ML:
                for i,y,z in zip(ids,truth,pred):
                    answers.append(dict(**info,id=i,expected=y,answer=z))
            f=f1_score(truth,pred,labels=labels,average=None,zero_division=0)
            for label,v in zip(labels,f):
                classes.append(dict(**info,label=label,support=truth.count(label),f1=v))
            cats=labels+['__invalid__']
            for y,row in zip(cats,confusion_matrix(truth,pred,labels=cats)):
                for z,n in zip(cats,row):
                    if n:
                        matrices.append(dict(**info,expected=y,answer=z,n=n))
        plans=[('zero',0)]+[(p,k) for k in budgets for p in policies]
        for policy,k in plans:
            for name in models:
                rows=grouped[task,name,policy,k]
                if [(r['id'],r['expected']) for r in rows]!=list(zip(ids,truth)):
                    raise ValueError('Не совпадают проверочные сообщения')
                record(name,policy,k,[r['answer'] for r in rows],np.mean([float(r['seconds']) for r in rows]))
        with threadpool_limits(limits=1):
            # Extend the random demonstrations with a fixed, nested sequence.
            prefix=[r['id'] for r in selected if r['task']==task and r['policy']=='random']
            used=set(prefix)
            rest=[i for i in lookup if i not in used]
            np.random.default_rng(44).shuffle(rest)
            order=prefix+rest
            extra=[('ml_curve',b) for b in (30,100,300,1000,3000) if budgets[-1]<b<len(lookup)]
            for policy,k in plans[1:]+extra+[('full_train',len(lookup))]:
                if policy=='full_train':
                    train=training[task]
                elif policy=='ml_curve':
                    train=[lookup[i] for i in order[:k]]
                else:
                    subset=[r for r in selected if r['task']==task and r['policy']==policy and int(r['position'])<=k]
                    train=[lookup[r['id']] for r in subset]
                    if len({r[0] for r in train})!=k or len(train)!=k or any(r[2]!=s['label'] for r,s in zip(train,subset)):
                        raise ValueError('Ошибка в отобранных метках')
                for name in ML:
                    pred,fit,seconds,status=classical(train,test,name)
                    record(name,policy,k,pred,seconds,fit,status)
    for file,rows in [('comparison',scores),('supervised',refs),('ml_predictions',answers),
                      ('per_class',classes),('confusion_all',matrices)]:
        lab.csvout(out/(file+'.csv'),rows)
    charts(out,lab,profile,models,policies,budgets,scores,classes,matrices)


def charts(out,lab,profile,models,policies,budgets,scores,classes,matrices):
    names=['Qwen','Gemma','LogReg','SVM']
    keys=(*models,*ML)
    tasks=list(lab.TASKS)
    k=budgets[-1]
    n=scores[0]['n']
    page=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>AirlineLab · Сравнение</title>
<style>body{background:#eff3f8;color:#142b45;font:17px/1.5 system-ui;max-width:1070px;margin:36px auto;padding:0 12px}
section{background:white;border-radius:14px;padding:18px;margin:24px 0}img{width:100%}h1,h2{line-height:1.15}
a{color:#1555a5}small{color:#536678}</style><h1>LLM и классические классификаторы</h1>''',
          f'<b>{escape(profile)} · по {n} обращений на задачу · до {k} размеченных примеров</b>',
          '<p>Причины определяются только для эталонных негативных обращений. Macro-F1 учитывает все классы, в том числе отсутствующие. Сравнения описательные.</p>']
    if (out/'details.html').exists():
        page.append('<a href="details.html">Все стратегии LLM, AULC и распределение меток</a>')
    if k>12:
        page.append(f'<p>Продолжение Full. Новые прогнозы только для {k} примеров. Предыдущие бюджеты импортированы. Для 0–12 использован контекст 4096, далее 12288.</p>')
    if profile=='archive':
        page.append('<p>Исторический пилот v0.3.0. Прогнозы Qwen и Gemma из сохранённого запуска. Комитет и Hybrid отбирали примеры с участием Bonsai. Классические модели пересчитаны на тех же данных в облачной среде. Замеры времени LLM и ML получены на разных компьютерах.</p>')
    constant=sum(r['status'] in ('constant','empty') for r in scores)
    if constant:
        page.append(f'<p>В {constant} конфигурациях классических моделей недостаточно классов или признаков. Использован постоянный прогноз. См. status в comparison.csv.</p>')
    index={(r['task'],r['model'],r['policy'],r['shots']):r for r in scores}
    def values(t,p='random',b=k,field='macro_f1'):
        return np.array([index[t,m,p,b][field] for m in keys])
    def panels(height=4):
        fig,axes=plt.subplots(1,len(tasks),figsize=(6*len(tasks),height),squeeze=False,layout='constrained')
        for ax,t in zip(axes[0],tasks):
            ax.set_title(lab.TASKS[t],loc='left',pad=13,weight='bold',color='#17365b')
            ax.spines[['top','right']].set_visible(False)
            ax.set_axisbelow(True)
        return fig,axes[0]
    def save(fig,file,title,notes):
        fig.savefig(out/(file+'.png'),dpi=160,bbox_inches='tight')
        plt.close(fig)
        page.append(f'<section><h2>{title}</h2><img src="{file}.png" alt="{title}"><p>'+escape(' '.join(notes))+'</p></section>')
    def leaders(y):
        return ', '.join(names[i] for i,v in enumerate(y) if np.isclose(v,max(y)))
    for field,title in [('macro_f1','Macro-F1'),('accuracy','Accuracy')]:
        fig,axes=panels(3.5)
        notes=[]
        for t,ax in zip(tasks,axes):
            y=values(t,field=field)
            bars=ax.barh(names,y,color=COLORS,height=.65)
            ax.bar_label(bars,fmt='%.3f',padding=4)
            ax.set_xlim(0,1.14)
            ax.invert_yaxis()
            notes.append(f'{lab.TASKS[t]} — максимум у {leaders(y)} ({max(y):.3f}).')
        save(fig,field,f'{title} · одинаковые {k} примеров Random',notes)
    fig,axes=panels()
    notes=[]
    for t,ax in zip(tasks,axes):
        for i,m in enumerate(keys):
            xs=([0] if i<2 else [])+list(budgets)
            ys=[index[t,m,'random' if x else 'zero',x]['macro_f1'] for x in xs]
            ax.plot(xs,ys,'o-',color=COLORS[i],label=names[i],lw=2)
        ax.set(ylim=(0,1.03),xticks=[0,*budgets],xlabel='Размеченные примеры',ylabel='Macro-F1')
        ax.grid(alpha=.18)
        ax.legend(ncol=2,fontsize=8)
        gain=values(t)[:2]-[index[t,m,'zero',0]['macro_f1'] for m in models]
        notes.append(f'{lab.TASKS[t]} — изменение относительно Zero-shot у Qwen {gain[0]:+.3f}, у Gemma {gain[1]:+.3f}.')
    save(fig,'learning','Как меняется качество с бюджетом · Random',notes)
    fig,axes=panels(4.5)
    notes=[]
    for t,ax in zip(tasks,axes):
        rows=[r for r in scores if r['task']==t and r['policy']=='full_train']
        y=[*values(t)[:2],*[r['macro_f1'] for r in rows]]
        ticks=[f'{name} · {k if i<2 else rows[0]["shots"]}' for i,name in enumerate(names)]
        bars=ax.barh(ticks,y,color=COLORS)
        ax.bar_label(bars,fmt='%.3f',padding=4)
        ax.set_xlim(0,1.15)
        ax.invert_yaxis()
        notes.append(f'{lab.TASKS[t]} — разность между лучшими LLM и ML {max(y[:2])-max(y[2:]):+.3f}.')
    save(fig,'reference',f'Macro-F1 · LLM с {k} примерами Random и ML со всей разметкой',
         ['Числа у моделей показывают объём разметки. Бюджеты различаются.',*notes])
    fig,axes=panels()
    notes=[]
    for t,ax in zip(tasks,axes):
        target=max(values(t)[:2])
        hits=[]
        for i,m in enumerate(keys):
            if i<2:
                ax.axhline(values(t)[i],color=COLORS[i],ls='--',label=f'{names[i]} · {k}')
                continue
            series=[(r['shots'],r['macro_f1']) for r in scores if r['task']==t and r['model']==m
                    and (r['policy'] in ('ml_curve','full_train') or (r['policy']=='random' and r['shots']>=min(12,k)))]
            ax.plot(*zip(*series),marker='o',label=names[i],color=COLORS[i])
            hits.extend(b for b,v in series if v>=target)
        ax.set(xscale='log',ylim=(0,1.02),xlabel='Разметка для ML · логарифмическая шкала',ylabel='Macro-F1')
        ax.grid(alpha=.2)
        ax.legend(ncol=2,fontsize=8)
        notes.append(lab.TASKS[t]+(f' — первый проверенный бюджет, где ML достигает лучшей LLM с {k} примерами, составил {min(hits)}.' if hits else f' — ML не достигла лучшей LLM с {k} примерами на проверенных бюджетах.'))
    save(fig,'scale','Что даёт дополнительная разметка классическим моделям',notes)
    fig,axes=panels(3.8)
    notes=[]
    for t,ax in zip(tasks,axes):
        delta=np.array([values(t,p)-values(t) for p in policies[1:]])
        lim=max(.05,np.abs(delta).max())
        ax.imshow(delta,aspect='auto',cmap='RdBu',vmin=-lim,vmax=lim)
        ax.set_xticks(range(4),names)
        ax.set_yticks(range(len(delta)),[NAMES[p] for p in policies[1:]])
        for (i,j),v in np.ndenumerate(delta):
            ax.text(j,i,f'{v:+.3f}',ha='center',va='center',color='white' if abs(v)>.55*lim else '#142b45')
        notes.append(f'{lab.TASKS[t]} — прирост в {(delta>1e-9).sum()} из {delta.size} сравнений.')
    save(fig,'selection',f'Вклад отбора · разница Macro-F1 с Random при {k} примерах',notes)
    fig,axes=panels(5)
    notes=[]
    for t,ax in zip(tasks,axes):
        labels=lab.CATS[t]
        data=[[r for r in classes if r['task']==t and r['model']==m and r['policy']=='random' and r['shots']==k] for m in keys]
        grid=np.array([[r['f1'] for r in col] for col in data]).T
        ax.imshow(grid,cmap='Blues',vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(4),names)
        ax.set_yticks(range(len(labels)),[f"{r['label']} ({r['support']})" for r in data[0]],fontsize=8)
        for (i,j),v in np.ndenumerate(grid):
            ax.text(j,i,f'{v:.2f}' if data[0][i]['support'] else '—',ha='center',va='center',color='white' if v>.58 else '#142b45')
        notes.append(f"{lab.TASKS[t]} — представлены {sum(r['support']>0 for r in data[0])} из {len(labels)} классов.")
    save(fig,'classes',f'F1 по классам · Random, {k} примеров',notes+['В скобках указано число обращений. Прочерк означает отсутствие класса.'])
    fig,axes=panels(3.6)
    notes=[]
    for t,ax in zip(tasks,axes):
        ms=[v*1000 if v else np.nan for v in values(t,field='mean_seconds')]
        bars=ax.barh(names,ms,color=COLORS)
        ax.set_xscale('log')
        ax.set_xlabel('мс на сообщение · логарифмическая шкала')
        ax.invert_yaxis()
        notes.append(lab.TASKS[t]+' — '+', '.join(f'{name} {v:.3g} мс' for name,v in zip(names,ms) if np.isfinite(v))+'.')
    save(fig,'speed',f'Время предсказания · Random, {k} примеров',notes+['Для ML время обработки пакета делится на его размер. Для LLM учитывается исходный запрос к серверу. Обучение и загрузка исключены.'])
    for t in tasks:
        labels=lab.CATS[t]
        fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
        notes=[]
        for m,name,ax in zip(keys,names,axes.flat):
            grid=np.zeros((len(labels),len(labels)+1),dtype=int)
            for r in matrices:
                if (r['task'],r['model'],r['policy'],r['shots'])==(t,m,'random',k):
                    grid[labels.index(r['expected']),(labels+['__invalid__']).index(r['answer'])]=r['n']
            ax.imshow(grid,cmap='Blues',vmin=0,vmax=max(1,grid.max()),aspect='auto')
            ax.set_title(name,loc='left',weight='bold')
            ax.set_xticks(range(len(labels)+1),[*range(1,len(labels)+1),'?'])
            ax.set_yticks(range(len(labels)),[f'{i+1} {x}' for i,x in enumerate(labels)],fontsize=8)
            for (i,j),v in np.ndenumerate(grid):
                if v:
                    ax.text(j,i,str(v),ha='center',va='center',color='white' if v>.55*grid.max() else '#142b45')
            notes.append(f'{name} — {n-np.trace(grid)} ош.')
        save(fig,'matrix_'+t,f'{lab.TASKS[t]} · ошибки при {k} примерах Random',
             ['Строка — эталон, столбец — номер прогноза, ? — ошибка формата.',*notes])
    (out/'report.html').write_text(''.join(page)+'</html>',encoding='utf-8')
