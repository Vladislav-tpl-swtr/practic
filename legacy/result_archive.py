"""Export only the results of one AirlineLab invocation."""
import csv
import io
import os
import re
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

FILES = {
    'base': ('metrics.csv', 'report.html'),
    'pilot': ('metrics.csv', 'report.html', 'settings.json'),
    'full': ('metrics.csv', 'report.html', 'settings.json'),
    'speed': ('timing.csv', 'speed.csv', 'settings.json'),
    'check': ('answers.csv', 'check.csv', 'settings.json'),
}


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8-sig')


def export(folder, mode, stamp, history, expected):
    """Build and verify one ZIP. Never scan the shared results directory."""
    if not history:
        raise ValueError('Нет запусков для архива.')
    partial = len(history) != expected or any(r['status'] != 'ok' for r in history)
    tag = f'{expected}models' if expected > 1 else history[0]['model'] or 'baseline'
    tag = re.sub(r'[^A-Za-z0-9._-]', '_', tag)[:64]
    basename = f'AirlineLab_{mode}_{tag}_{stamp}' + ('_partial' if partial else '')
    dest = folder / 'archives'
    dest.mkdir(exist_ok=True)
    target = dest / (basename + '.zip')
    if target.exists():
        raise FileExistsError(target)
    entries = {}
    comparison = []
    summary = []
    for row in history:
        name = row['folder']
        if not re.fullmatch(re.escape(mode) + r'_[0-9_]+', name):
            raise ValueError('Недопустимая папка результатов.')
        run = folder / name
        if run.resolve() != folder.resolve() / name:
            raise ValueError('Папка результатов перенаправлена.')
        for filename in FILES[mode]:
            path = run / filename
            if not path.is_file() or path.is_symlink():
                continue
            content = path.read_bytes()
            entries[f'{name}/{filename}'] = content
            if filename == 'check.csv' and row['status'] == 'ok':
                comparison.extend(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
            if filename == 'metrics.csv' and row['status'] == 'ok':
                metrics = list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
                last = max((int(r['step']) for r in metrics), default=-1)
                summary.extend(dict(run=name, **r) for r in metrics if int(r['step']) == last)
    # Rebuild these tables from the selected runs, never from historical comparison.csv.
    entries[f'queue_{mode}_{stamp}.csv'] = csv_bytes(history)
    if comparison:
        entries['comparison.csv'] = csv_bytes(comparison)
    if summary:
        entries['final_metrics.csv'] = csv_bytes(summary)
    token = os.environ.get('LM_API_TOKEN', '').encode()
    with tempfile.NamedTemporaryFile(dir=dest, suffix='.tmp', delete=False) as f:
        tmp = Path(f.name)
    try:
        with ZipFile(tmp, 'w', compression=ZIP_DEFLATED) as z:
            for filename, content in entries.items():
                if token:
                    content = content.replace(token, b'[REDACTED]')
                z.writestr(filename, content)
        with ZipFile(tmp) as z:
            if z.testzip() is not None or set(z.namelist()) != set(entries):
                raise OSError('Ошибка проверки ZIP.')
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target
