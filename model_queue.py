"""Load with the LM Studio CLI, inspect and unload via the local REST API."""
import os
from pathlib import Path
import shutil
import subprocess
from typing import NamedTuple
from time import sleep

PREFERRED = ('qwen/qwen3-vl-4b', 'google/gemma-4-e4b', 'prism-ml/bonsai-27b')
CONTEXT = 2048


def inventory(api):
    models = api('/api/v1/models')['models']
    return {m['key']: m for m in models if m.get('type') == 'llm' and m.get('key')}


def quant(m):
    return (m.get('quantization') or {}).get('name', '')


def instances(m):
    return m.get('loaded_instances') or []


def choose(api, automatic=False):
    catalog = inventory(api)
    keys = [k for k in PREFERRED if k in catalog] + sorted(set(catalog) - set(PREFERRED))
    if not keys:
        raise RuntimeError('LM Studio не видит локальных LLM. Скачайте модели в Model Search.')
    if not automatic:
        print('\nМодели LM Studio')
        for n, key in enumerate(keys, 1):
            status = '  [в памяти]' if instances(catalog[key]) else ''
            print(f'  {n}  {key}  {quant(catalog[key])}{status}')
        print('  0  Qwen → Gemma → Bonsai')
        print('При переключении выгружаются модели этой тройки и выбранные LLM.')
        while True:
            raw = input('Номер, список через запятую или 0 для тройки (Enter — отмена): ').strip()
            if not raw:
                return []
            if raw == '0':
                break
            try:
                indexes = [int(x) for x in raw.replace(',', ' ').split()]
            except ValueError:
                indexes = []
            if indexes and all(1 <= i <= len(keys) for i in indexes):
                return list(dict.fromkeys(keys[i-1] for i in indexes))
            print('Укажите номера из списка.')
    missing = [k for k in PREFERRED if k not in catalog]
    if missing:
        raise RuntimeError('Для запуска тройки не найдены ' + ', '.join(missing)
                           + '. Выберите доступные модели по номерам в start.bat.')
    return list(PREFERRED)


def unload(api, ident):
    print('Выгружаю', ident, flush=True)
    api('/api/v1/models/unload', {'instance_id': ident})
    for _ in range(20):
        if not any(i['id'] == ident for m in inventory(api).values() for i in instances(m)):
            return
        sleep(.25)
    raise RuntimeError('LM Studio ещё не выгрузила ' + ident + '. Очередь остановлена.')


class LoadedModel(NamedTuple):
    ident: str
    quantization: str
    context: int
    reasoning: str | None
    gpu_request: str


def gpu_request():
    value = os.getenv('AIRLINELAB_GPU', 'max').strip().lower()
    if value in ('max', 'off', 'studio'):
        return value
    try:
        fraction = float(value)
        if 0 <= fraction <= 1:
            return str(fraction)
    except ValueError:
        pass
    raise ValueError('AIRLINELAB_GPU: max, off, studio или доля от 0 до 1, например 0.85.')


def locate_lms():
    home = Path.home()
    exe = 'lms.exe' if os.name == 'nt' else 'lms'
    candidates = [home / '.lmstudio' / 'bin' / exe,
                  home / '.cache' / 'lm-studio' / 'bin' / exe]
    for path in candidates:
        if path.is_file():
            return str(path)
    path = shutil.which(exe)
    if path:
        return path
    raise RuntimeError('Не найден lms. Проверьте lms --version и установку LM Studio. '
                       'Для работы с настройками GPU самой LM Studio задайте AIRLINELAB_GPU=studio.')


def load_cli(exe, key, gpu, context):
    if not key or key.startswith('-'):
        raise ValueError('Некорректный ключ модели.')
    command = [exe, 'load', key, '--gpu', gpu, '--context-length', str(context), '--yes']
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                timeout=240, encoding='utf-8', errors='replace')
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('Загрузка через lms заняла больше 240 с. Проверьте Model Server.') from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-550:]
        raise RuntimeError(f'lms load не загрузил {key} (--gpu {gpu}). '
                           f'При нехватке памяти уменьшите AIRLINELAB_GPU до 0.85. {detail}')


def reasoning_setting(key, item):
    capability = (item.get('capabilities') or {}).get('reasoning')
    options = capability.get('allowed_options') if isinstance(capability, dict) else None
    if options and 'off' in options:
        return 'off'
    if key in PREFERRED[1:]:
        if options and 'off' not in options:
            raise RuntimeError(f'{key}: сервер не поддерживает отключение Thinking. Параметры: {options}')
        return 'off'
    return None


def activate(api, key, selected, context=CONTEXT):
    catalog = inventory(api)
    if key not in catalog:
        raise RuntimeError('Модель больше не доступна в LM Studio: ' + key)
    gpu = gpu_request()
    reasoning = reasoning_setting(key, catalog[key])
    exe = locate_lms() if gpu != 'studio' else None
    # REST v1 does not report a reliable layer count. Reload rather than
    # assuming that an old instance used the requested GPU fraction.
    owned = set(PREFERRED).union(selected)
    for name, item in catalog.items():
        for inst in instances(item):
            if name in owned:
                unload(api, inst['id'])
            else:
                print('Оставляю постороннюю модель в памяти:', inst['id'])
    print(f'Загружаю {key}, контекст {context}, запрос GPU: {gpu}', flush=True)
    if exe:
        load_cli(exe, key, gpu, context)
    else:
        api('/api/v1/models/load', {'model': key, 'context_length': context,
                                    'echo_load_config': True})
    for _ in range(24):
        item = inventory(api).get(key, {})
        active = instances(item)
        if active:
            break
        sleep(.25)
    if len(active) != 1:
        raise RuntimeError(f'Ожидался один экземпляр {key}. LM Studio сообщает: {len(active)}.')
    ident = active[0]['id']
    config = active[0].get('config') or {}
    actual = config.get('context_length')
    if actual != context:
        unload(api, ident)
        raise RuntimeError(f'Для {key} ожидался контекст {context}, сервер сообщил {actual}.')
    return LoadedModel(ident, quant(item), actual, reasoning, gpu)
