"""Sequential local LM Studio model management, using native REST v1."""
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


def activate(api, key, selected):
    catalog = inventory(api)
    if key not in catalog:
        raise RuntimeError('Модель больше не доступна в LM Studio: ' + key)
    owned = set(PREFERRED).union(selected)
    reuse = None
    for name, item in catalog.items():
        for inst in instances(item):
            if name not in owned:
                print('Оставляю постороннюю модель в памяти:', inst['id'])
                continue
            ctx = (inst.get('config') or {}).get('context_length')
            if name == key and ctx == CONTEXT and reuse is None:
                reuse = inst['id']
            else:
                unload(api, inst['id'])
    if reuse:
        print('Уже загружена:', reuse)
        return reuse, quant(catalog[key]), CONTEXT
    print(f'Загружаю {key}, контекст {CONTEXT}…', flush=True)
    result = api('/api/v1/models/load', {'model': key, 'context_length': CONTEXT,
                                         'echo_load_config': True})
    ident = result.get('instance_id')
    if not ident or result.get('status', 'loaded') != 'loaded':
        raise RuntimeError('LM Studio не подтвердила загрузку ' + key)
    actual = (result.get('load_config') or {}).get('context_length')
    if actual is None:
        item = inventory(api).get(key, {})
        actual = next(((i.get('config') or {}).get('context_length')
                       for i in instances(item) if i['id'] == ident), None)
    if actual != CONTEXT:
        unload(api, ident)
        raise RuntimeError(f'Для {key} ожидался контекст {CONTEXT}, сервер сообщил {actual}.')
    return ident, quant(catalog[key]), actual
