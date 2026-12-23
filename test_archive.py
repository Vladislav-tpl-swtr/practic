"""Offline tests for single-run and queue exports."""
import csv
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import lab
import result_archive


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / 'results'
        self.folder.mkdir()
        (self.folder / 'comparison.csv').write_text('old data')
        (self.folder / 'check_000').mkdir()
        (self.folder / 'check_000' / 'check.csv').write_text('old data')

    def make_run(self, mode, n):
        run = self.folder / f'{mode}_20261224_{n}'
        run.mkdir()
        for filename in result_archive.FILES[mode]:
            data = 'current'
            if filename == 'metrics.csv':
                data = 'step,n,model\n0,100,m\n1,150,m\n'
            if filename == 'check.csv':
                data = f'run,n\n{run.name},15\n{run.name},20\n'
            (run / filename).write_text(data, encoding='utf8')
        for name in ('comparison.csv', 'cache_test.jsonl', 'Tweets.csv', '.env', 'old.zip'):
            (run / name).write_text('old data')
        return dict(model=f'model/{n}',folder=run.name,status='ok',seconds=3,error='')

    def test_isolation_for_each_mode(self):
        for mode in result_archive.FILES:
            with self.subTest(mode=mode):
                rows = [self.make_run(mode, i) for i in [1,2]]
                path = result_archive.export(self.folder, mode, '123', rows, 2)
                with ZipFile(path) as z:
                    self.assertIsNone(z.testzip())
                    self.assertFalse(any(b'old data' in z.read(n) for n in z.namelist()))
                    expected = {f'{mode}_20261224_{i}/{f}' for i in [1,2]
                                for f in result_archive.FILES[mode]}
                    expected.add(f'queue_{mode}_123.csv')
                    if mode == 'check':
                        expected.add('comparison.csv')
                        self.assertEqual(len(z.read('comparison.csv').splitlines()),5)
                    if mode in ('pilot','base','full'):
                        expected.add('final_metrics.csv')
                        self.assertEqual(len(z.read('final_metrics.csv').splitlines()),3)
                        self.assertNotIn(b'100',z.read('final_metrics.csv'))
                    self.assertEqual(set(z.namelist()),expected)
                self.assertEqual((self.folder/'comparison.csv').read_text(),'old data')

    def test_single_baseline(self):
        def simulate(mode, data, out, m):
            (out/'report.html').write_text('html')
            (out/'metrics.csv').write_text('step,n\n0,100\n')
        with patch.object(lab, 'ROOT', self.root), patch('sys.argv',['lab.py','base']), \
                patch.object(lab, 'read_input',return_value=[]), patch.object(lab,'execute',simulate), \
                patch.object(lab.os,'startfile',create=True):
            lab.main()
        files=list((self.folder/'archives').glob('AirlineLab_base_baseline_*.zip'))
        self.assertEqual(len(files),1)
        with ZipFile(files[0]) as z:
            self.assertIn('final_metrics.csv',z.namelist())

    def test_partial_and_redaction(self):
        row=self.make_run('speed',1)
        row.update(status='error',error='fake-secret-token')
        with patch.dict(os.environ, {'LM_API_TOKEN':'fake-secret-token'}):
            path=result_archive.export(self.folder,'speed','456',[row],3)
        self.assertTrue(path.name.endswith('_partial.zip'))
        with ZipFile(path) as z:
            content=z.read('queue_speed_456.csv').decode('utf-8-sig')
            self.assertNotIn('fake-secret-token',content)
            self.assertEqual(next(csv.DictReader(io.StringIO(content)))['status'],'error')

    def test_keyboard_interrupt_preserves_partial_files(self):
        def stop(mode, data, out, m):
            (out/'metrics.csv').write_text('step,n\n0,100\n')
            raise KeyboardInterrupt
        with patch.object(lab,'ROOT',self.root), patch('sys.argv',['lab.py','base']), \
                patch.object(lab,'read_input',return_value=[]),patch.object(lab,'execute',stop):
            with self.assertRaises(KeyboardInterrupt):
                lab.main()
        with ZipFile(next((self.folder/'archives').glob('*_partial.zip'))) as z:
            self.assertTrue(any(x.endswith('/metrics.csv') for x in z.namelist()))
            self.assertNotIn('final_metrics.csv',z.namelist())


if __name__ == '__main__':
    unittest.main()
