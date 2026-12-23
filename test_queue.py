"""Small offline regression tests. Run with python -m unittest test_queue."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
import model_queue as queue

QWEN, GEMMA, BONSAI = queue.PREFERRED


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
        self.api = LocalServer()

    def test_select(self):
        with patch('builtins.input', side_effect=['oops', '1,3,1']):
            self.assertEqual(queue.choose(self.api), [QWEN, BONSAI])
        with patch('builtins.input', return_value='0'):
            self.assertEqual(queue.choose(self.api), list(queue.PREFERRED))
        self.api.keys.remove(GEMMA)
        with self.assertRaisesRegex(RuntimeError, GEMMA):
            queue.choose(self.api, automatic=True)
        self.assertEqual(self.api.events, [])

    def test_switch_and_reuse(self):
        self.api.loaded[GEMMA] = ('old', 8192)
        m = queue.activate(self.api, GEMMA, [GEMMA])
        self.assertEqual(m, (GEMMA + ':1', '', 2048))
        self.assertEqual(m, queue.activate(self.api, GEMMA, [GEMMA]))
        self.assertEqual(self.api.events, [('unload', GEMMA), ('load', GEMMA)])
        self.assertIn('other', self.api.loaded)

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
            self.assertEqual([r['status'] for r in rows], ['ok', 'error', 'ok'])
            self.assertEqual(self.api.events, [(op,k) for k in queue.PREFERRED for op in ('load','unload')])
            self.assertEqual(set(self.api.loaded), {'other'})


if __name__ == '__main__':
    unittest.main()
