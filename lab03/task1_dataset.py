"""Задание 1. Выбор набора данных и формирование выборок.

Корпус: roneneldan/TinyStories (Hugging Face Datasets).
Обучающая выборка: 50 000 случайных историй из split 'train'.
Валидационная выборка: 2 000 случайных историй из split 'validation'.
Разделение выполнено по документам (историям) ещё до нарезки окон;
истории train, дословно совпадающие с историями val, удаляются.
"""
import json
import os

import numpy as np
from datasets import load_dataset

from common import DATA_DIR, SEED

N_TRAIN = 50_000
N_VAL = 2_000


MOJIBAKE = [('â€™', "'"), ('â€˜', "'"), ('â€œ', '"'), ('â€¦', '...'),
            ('â€”', '-'), ('â€“', '-'), ('â€\x9d', '"'), ('â€', '"'), ('Â', '')]
ASCII_MAP = {'\u2019': "'", '\u2018': "'", '\u201c': '"', '\u201d': '"',
             '\u2014': '-', '\u2013': '-', '\u2026': '...', '\xa0': ' '}


def clean(text):
    """Чистит историю: исправляет «кракозябры» вида 'â€™' и типографские символы."""
    text = text.strip().replace('\r', '')
    if not text.isascii():
        # UTF-8, ошибочно прочитанный как cp1252: 'â€™' -> ', 'â€œ' -> " и т.д.
        for src, dst in MOJIBAKE:
            text = text.replace(src, dst)
        for src, dst in ASCII_MAP.items():
            text = text.replace(src, dst)
    return text


def describe(name, stories):
    chars = np.array([len(s) for s in stories])
    words = np.array([len(s.split()) for s in stories])
    print(f'{name}: историй {len(stories):,}, символов {chars.sum():,}, '
          f'слов {words.sum():,}')
    print(f'    длина истории в словах: средняя {words.mean():.0f}, '
          f'медиана {np.median(words):.0f}, мин {words.min()}, макс {words.max()}')
    return {'stories': len(stories), 'chars': int(chars.sum()), 'words': int(words.sum()),
            'mean_words': float(words.mean()), 'median_words': float(np.median(words))}


def main():
    ds = load_dataset('roneneldan/TinyStories')
    print('Полный корпус roneneldan/TinyStories:')
    for split in ds:
        print(f'    {split}: {ds[split].num_rows:,} историй')

    rng = np.random.default_rng(SEED)
    train_idx = rng.choice(ds['train'].num_rows, N_TRAIN, replace=False)
    val_idx = rng.choice(ds['validation'].num_rows, N_VAL, replace=False)
    train = [clean(t) for t in ds['train'].select(train_idx)['text']]
    val = [clean(t) for t in ds['validation'].select(val_idx)['text']]
    n_empty = sum(1 for t in train if not t)
    n_nonascii = sum(1 for t in train if not t.isascii())
    val = list(dict.fromkeys(t for t in val if t))
    val_set = set(val)
    # удаляем пустые строки, повторы внутри train и истории, совпадающие с val
    seen, clean_train, n_dup, n_leak = set(), [], 0, 0
    for t in train:
        if not t:
            continue
        if t in val_set:
            n_leak += 1
            continue
        if t in seen:
            n_dup += 1
            continue
        seen.add(t)
        clean_train.append(t)
    train = clean_train
    print(f'\nОчистка: пустых {n_empty}, с не-ASCII символами после исправления {n_nonascii}, повторов внутри train {n_dup}, '
          f'историй train, дословно совпадающих с val: {n_leak} (удалены)')

    print(f'\nИспользуемая подвыборка (seed={SEED}):')
    stats = {'train': describe('train', train), 'val': describe('val  ', val)}
    stats.update(empty=n_empty, dup=n_dup, leak=n_leak)
    print(f'Совпадающих историй в train и val после очистки: {len(set(train) & val_set)}')
    size_mb = sum(len(t.encode()) for t in train) / 2**20
    print(f'Объём обучающего текста: {size_mb:.1f} МБ')

    with open(os.path.join(DATA_DIR, 'train.json'), 'w') as f:
        json.dump(train, f)
    with open(os.path.join(DATA_DIR, 'val.json'), 'w') as f:
        json.dump(val, f)
    with open(os.path.join(DATA_DIR, 'dataset_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    print('\nПример истории из обучающей выборки:\n')
    print(train[0])


if __name__ == '__main__':
    main()
