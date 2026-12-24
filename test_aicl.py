"""Offline tests for selection, honest splits, prompts and direct evaluation."""
import csv
import json
import math
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import aicl
import lab
import model_queue as mq


class ActiveTests(unittest.TestCase):
    def test_vote_entropy(self):
        self.assertEqual(aicl.entropy(['a','a','a']), 0)
        self.assertAlmostEqual(aicl.entropy(['a','b','c']), 1)
        self.assertAlmostEqual(aicl.entropy(['a','b','a']),
                               -(2/3*math.log(2/3)+math.log(1/3)/3)/math.log(3))
        self.assertEqual(aicl.entropy(['a','b','__invalid__']), 0)

    def test_choices(self):
        v=np.array([[1,0],[1,0],[-1,0],[0,1]])
        votes={1:['a','b','c'],2:['b']*3,3:['a','b','a']}
        self.assertEqual(aicl.select('committee',[0],2,votes,v),[0,1])
        self.assertEqual(aicl.select('diversity',[0],2,{},v),[0,2])
        self.assertEqual(aicl.select('hybrid',[0],2,votes,v),[0,3])
        self.assertEqual(aicl.select('random',[0],3,{},v),[0,1,2])

    def test_split_isolation(self):
        rows=[(str(i),'text',str(i%10)) for i in range(6500)]
        p,v=aicl.partition(lab,rows,'pilot')
        pool,t=aicl.partition(lab,rows,'full')
        self.assertTrue(set(p)<=set(pool))
        self.assertFalse(set(pool)&set(v))
        self.assertFalse(set(pool+v)&set(t))
        self.assertEqual(len(set(t)),200)

    def test_prompt_and_cache(self):
        m=mq.LoadedModel('model','Q4',4096,'off','max')
        reply=dict(output=[dict(type='message',content='positive')])
        task='airline_sentiment'
        with patch.object(lab,'api',return_value=reply) as send, closing(sqlite3.connect(':memory:')) as db:
            db.execute('CREATE TABLE calls (id TEXT PRIMARY KEY,label TEXT,seconds REAL)')
            for demos in [[],[('demo','distinct example','negative')]]:
                for y in ['secret','other-secret']:
                    label,_,reuse=aicl.query(lab,db,m,task,('target','example text',y),demos)
                    self.assertEqual(label,'positive')
                    self.assertEqual(reuse,y!='secret')
            self.assertEqual(send.call_count,2)
            for i,call in enumerate(send.call_args_list):
                body=call.args[1]
                self.assertNotIn('secret',body['input'])
                self.assertEqual('distinct example' in body['input'],bool(i))
                self.assertEqual(body['reasoning'],'off')

    def test_budget_and_direct_results(self):
        rows=[(str(i),'sample text '+str(i),lab.CATS['airline_sentiment'][i%3]) for i in range(180)]
        def dummy(lab,db,m,task,row,demos):
            labels=lab.CATS[task]
            return labels[(int(row[0])+len(demos)*aicl.MODELS.index(m.ident))%len(labels)],0.1,False
        def ready(api,key,keys,context):
            return mq.LoadedModel(key,'test',context,None,'max')
        with tempfile.TemporaryDirectory() as d, patch.object(lab,'prepare',return_value=rows), \
                patch.object(lab,'TASKS',{'airline_sentiment':'test'}), \
                patch.object(mq,'choose'),patch.object(mq,'activate',side_effect=ready), \
                patch.object(mq,'unload'),patch.object(aicl,'query',side_effect=dummy), \
                patch.object(aicl,'embeddings',return_value=np.eye(24)):
            out=Path(d)
            aicl.experiment(lab,None,None,'pilot',out,{'sessions':[]})
            def read(name):
                return list(csv.DictReader((out/name).read_text(encoding='utf-8-sig').splitlines()))
            metrics=read('metrics.csv')
            self.assertEqual(len(metrics),26)
            self.assertEqual(len(read('aulc.csv')),8)
            demos=read('selected.csv')
            tests=read('predictions.csv')
            self.assertFalse({x['id'] for x in demos}&{x['id'] for x in tests})
            for policy in aicl.POLICIES:
                self.assertEqual(len({x['id'] for x in demos if x['policy']==policy}),12)
            self.assertEqual(len(tests),26*30)

    def test_deficit_and_batch(self):
        v=np.eye(5)
        votes={i:[label]*3 for i,label in enumerate('aabbc')}
        for policy in ('balanced','balanced_hybrid'):
            chosen=aicl.select(policy,[],3,votes,v)
            self.assertEqual(chosen,[0,2,4])
            # The first prediction was wrong. Its revealed label is b.
            self.assertEqual(aicl.select(policy,[0],2,votes,v,['b']),[0,1])
        self.assertIsNone(aicl.consensus(['__invalid__']*3))
        self.assertIsNone(aicl.consensus(['b','a']))
        self.assertEqual(aicl.vote_mass(['a','b']),{'a':0.5,'b':0.5})
        self.assertEqual(aicl.consensus(['b','b','a']),'b')

    def test_repeated_pools(self):
        rows=[(str(i),'text',str(i%10)) for i in range(6500)]
        pool,validation=aicl.partition(lab,rows,'medium')
        _,test=aicl.partition(lab,rows,'full')
        for seed in [45,46]:
            other,check=aicl.partition(lab,rows,'medium',seed)
            self.assertEqual(check,validation)
            self.assertNotEqual(pool,other)
            self.assertFalse(set(other)&set(test+check))
            self.assertEqual(len(set(other)),60)

    def test_constant_ml(self):
        import comparison
        data=[('1','first','neutral'),('2','second','neutral')]
        for name in comparison.ML:
            pred,_,_,status=comparison.classical(data,[('3','third','positive')],name)
            self.assertEqual((pred,status),(['neutral'],'constant'))

    def test_pair_disagreement(self):
        self.assertEqual(len(aicl.MODELS),2)
        self.assertEqual(aicl.entropy(['neutral','negative']),1.)
        self.assertEqual(aicl.vote_mass(['positive','__invalid__']),{'positive':1.})
        self.assertEqual(aicl.vote_mass(['__invalid__']*2),{})

    def test_stage_inputs(self):
        import continuation
        self.assertEqual([continuation.previous(k) for k in (20,30,40)],[12,20,30])
        with tempfile.TemporaryDirectory() as d, patch.object(lab,'ROOT',Path(d)), patch.object(lab,'api') as api:
            with self.assertRaisesRegex(FileNotFoundError,'resume_20'):
                aicl.run(lab,'full',30)
            api.assert_not_called()

    def test_extension_preserves_prefix(self):
        vectors=np.eye(60)
        votes={i:['a','b'] for i in range(60)}
        for policy in aicl.POLICIES:
            prev=list(range(12))
            for k in (20,30,40):
                chosen=aicl.select(policy,prev,k,votes,vectors,['a']*len(prev))
                self.assertEqual(chosen[:len(prev)],prev)
                self.assertEqual(len(set(chosen)),k)
                prev=chosen
