"""Small offline regression tests. Run with python -m unittest test_queue."""
import csv
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
import model_queue as queue

QWEN, GEMMA = queue.PREFERRED
BONSAI = 'prism-ml/bonsai-27b'


class LocalServer:
    def __init__(self):
        self.keys = [BONSAI, GEMMA, QWEN, 'other']
        self.loaded = {'other': ('external', 4096)}
        self.events = []

    def __call__(self, path, body=None):
        if path == '/api/v1/models':
            models = [dict(type='embedding', key='nomic', loaded_instances=[dict(id='embed')])]
            for key in self.keys:
                active = []
                if key in self.loaded:
                    ident, ctx = self.loaded[key]
                    active.append(dict(id=ident, config=dict(context_length=ctx)))
                models.append(dict(type='llm', key=key, loaded_instances=active))
            return dict(models=models)
        if path == '/api/v1/models/load':
            key = body['model']
            if any(k in self.loaded for k in queue.PREFERRED):
                raise AssertionError('Overlapping loads')
            self.events.append(('load', key))
            self.loaded[key] = (key + ':1', body['context_length'])
            return dict(instance_id=key + ':1', status='loaded')
        if path == '/api/v1/models/unload':
            key = next(k for k, v in self.loaded.items() if v[0] == body['instance_id'])
            self.events.append(('unload', key))
            del self.loaded[key]
            return body
        raise AssertionError(path)


class QueueTests(unittest.TestCase):
    def setUp(self):
        lab.observed.clear()
        self.api = LocalServer()
        env = patch.dict(os.environ, {'AIRLINELAB_GPU':'studio'})
        env.start()
        self.addCleanup(env.stop)

    def test_select(self):
        with patch('builtins.input', side_effect=['oops', '1,4,1']):
            self.assertEqual(queue.choose(self.api), [QWEN, BONSAI])
        with patch('builtins.input', return_value='0'):
            self.assertEqual(queue.choose(self.api), list(queue.PREFERRED))
        self.api.keys.remove(GEMMA)
        with self.assertRaisesRegex(RuntimeError, GEMMA):
            queue.choose(self.api, automatic=True)
        self.assertEqual(self.api.events, [])

    def test_reload_even_when_context_matches(self):
        self.api.loaded[GEMMA] = ('old', 8192)
        m = queue.activate(self.api, GEMMA, [GEMMA])
        self.assertEqual(m, queue.LoadedModel(GEMMA + ':1', '', 2048, 'off', 'studio'))
        self.assertEqual(m, queue.activate(self.api, GEMMA, [GEMMA]))
        self.assertEqual(self.api.events, [('unload', GEMMA), ('load', GEMMA)] * 2)
        self.assertIn('other', self.api.loaded)

    def test_gpu_cli(self):
        def fake_cli(cmd, **kwargs):
            self.assertEqual(cmd, ['lms.exe', 'load', GEMMA, '--gpu', 'max',
                                   '--context-length', '2048', '--yes'])
            self.assertNotIn(GEMMA, self.api.loaded)
            self.api.loaded[GEMMA] = ('abc', 2048)
            return subprocess.CompletedProcess(cmd, 0)
        self.api.loaded[GEMMA] = ('old', 2048)
        with patch.dict(os.environ, {'AIRLINELAB_GPU':'max'}), \
                patch.object(queue, 'locate_lms', return_value='lms.exe'), \
                patch.object(subprocess, 'run', side_effect=fake_cli):
            self.assertEqual(queue.activate(self.api, GEMMA, [GEMMA]).ident,'abc')
        self.assertEqual(self.api.events, [('unload', GEMMA)])

    def test_no_silent_fallback(self):
        with patch.dict(os.environ, {'AIRLINELAB_GPU':'0.85'}), \
                patch.object(queue, 'locate_lms', return_value='lms.exe'), \
                patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([],1,'','oom')):
            with self.assertRaisesRegex(RuntimeError,'oom'):
                queue.activate(self.api, GEMMA, [GEMMA])
        self.assertFalse(self.api.events)

    def test_reasoning(self):
        for key in queue.PREFERRED:
            m = queue.activate(self.api,key,[key])
            answer = dict(output=[dict(type='message',content='{"label":"neutral"}')],
                          stats={'reasoning_output_tokens':0})
            with patch.object(lab,'api',return_value=answer) as send:
                self.assertEqual(lab.predict(m,'airline_sentiment','example')[0],'neutral')
                path,body = send.call_args.args
                self.assertEqual(path,'/api/v1/chat')
                self.assertFalse(body['store'])
                if key == QWEN:
                    self.assertNotIn('reasoning',body)
                else:
                    self.assertEqual(body['reasoning'],'off')
                answer['stats']['reasoning_output_tokens']=8
                with self.assertRaisesRegex(RuntimeError,'Thinking'):
                    lab.predict(m,'airline_sentiment','example')

    def test_bad_labels_and_retry(self):
        m=queue.activate(self.api,BONSAI,[BONSAI])
        bad={'output':[dict(type='message',content='not a label')]}
        good={'output':[dict(type='message',content='Lost Luggage')]}
        with patch.object(lab,'api',side_effect=[bad,good]) as send:
            self.assertEqual(lab.predict(m,'negativereason','t',retry=True)[0], 'Lost Luggage')
            self.assertEqual(send.call_count,2)

    def test_pilot_recovers_after_failed_model(self):
        def simulate(mode, data, out, m):
            self.assertEqual(mode, 'pilot')
            if m[0] == GEMMA + ':1':
                raise ValueError('sample failure')
        with tempfile.TemporaryDirectory() as tmp, patch.object(lab, 'ROOT', Path(tmp)), \
                patch.object(lab, 'api', self.api), patch.object(lab, 'read_input', return_value=[]), \
                patch.object(lab, 'execute', simulate), patch('sys.argv', ['lab.py', 'pilot-all']), \
                patch.object(lab.os, 'startfile', create=True):
            with self.assertRaisesRegex(RuntimeError, GEMMA):
                lab.main()
            with next((Path(tmp)/'results').glob('queue_*.csv')).open(encoding='utf-8-sig') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['status'] for r in rows], ['ok', 'error'])
            self.assertEqual(self.api.events, [(op,k) for k in queue.PREFERRED for op in ('load','unload')])
            self.assertEqual(set(self.api.loaded), {'other'})


if __name__ == '__main__':
    unittest.main()
