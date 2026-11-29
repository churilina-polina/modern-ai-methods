"""Задание 2. Подготовка данных: BPE-токенизация, разбиение, окна контекста.

Токенизатор: byte-level BPE (библиотека tokenizers), словарь 4096 токенов,
обучается ТОЛЬКО на обучающей выборке. Между историями ставится
специальный токен <|endoftext|>. Затем корпус превращается в поток
идентификаторов, из которого нарезаются окна длины BLOCK_SIZE + 1:
вход — первые BLOCK_SIZE токенов, цель — те же токены, сдвинутые на один.
"""
import json
import os

import numpy as np
from tokenizers import ByteLevelBPETokenizer, Tokenizer

from common import DATA_DIR, EOS

VOCAB_SIZE = 4096
BLOCK_SIZE = 256
TOKENIZER_PATH = os.path.join(DATA_DIR, 'bpe_tokenizer.json')


def load_tokenizer():
    return Tokenizer.from_file(TOKENIZER_PATH)


def encode_stories(tok, stories):
    eos_id = tok.token_to_id(EOS)
    ids = []
    for enc in tok.encode_batch(stories):
        ids.extend(enc.ids)
        ids.append(eos_id)
    return np.array(ids, dtype=np.uint16)


def main():
    train = json.load(open(os.path.join(DATA_DIR, 'train.json')))
    val = json.load(open(os.path.join(DATA_DIR, 'val.json')))

    tok = ByteLevelBPETokenizer()
    tok.train_from_iterator(train, vocab_size=VOCAB_SIZE, min_frequency=2,
                            special_tokens=[EOS], show_progress=False)
    tok.save(TOKENIZER_PATH)
    tok = load_tokenizer()
    print(f'Размер словаря BPE: {tok.get_vocab_size()} '
          f'(256 базовых байтов + слияния + {EOS})')

    train_ids = encode_stories(tok, train)
    val_ids = encode_stories(tok, val)
    train_ids.tofile(os.path.join(DATA_DIR, 'train.bin'))
    val_ids.tofile(os.path.join(DATA_DIR, 'val.bin'))

    chars_train = sum(len(s) for s in train)
    chars_val = sum(len(s) for s in val)
    print(f'\nТокенов в train: {len(train_ids):,} '
          f'({chars_train / len(train_ids):.2f} символа на токен)')
    print(f'Токенов в val:   {len(val_ids):,} '
          f'({chars_val / len(val_ids):.2f} символа на токен)')
    n_chars = len(set(''.join(train)))
    print(f'Для сравнения, посимвольная токенизация: словарь {n_chars} символов, '
          f'длина train {chars_train:,} токенов')

    sample = 'Once upon a time, a little girl named Lily found a shiny stone.'
    enc = tok.encode(sample)
    print(f'\nПример: {sample!r}')
    print(f'Токены ({len(enc.ids)}):', [t.replace('Ġ', '_') for t in enc.tokens])
    print('Идентификаторы:', enc.ids)
    rare = 'The dinosaur was unbelievably enormous.'
    print(f'Редкие слова: {rare!r} ->',
          [t.replace('Ġ', '_') for t in tok.encode(rare).tokens])

    print(f'\nОкно контекста: {BLOCK_SIZE} токенов')
    print(f'Неперекрывающихся окон за эпоху: train {len(train_ids) // (BLOCK_SIZE + 1):,}, '
          f'val {len(val_ids) // (BLOCK_SIZE + 1):,}')
    seq = train_ids[:9].astype(int).tolist()
    print('Пример пары «вход -> цель» (сдвиг на один токен):')
    print('    исходная последовательность:', seq)
    print('    вход модели:                ', seq[:-1])
    print('    целевые токены:             ', seq[1:])

    stats = {'vocab_size': tok.get_vocab_size(), 'train_tokens': int(len(train_ids)),
             'val_tokens': int(len(val_ids)), 'train_chars': chars_train,
             'val_chars': chars_val, 'char_vocab': n_chars, 'block_size': BLOCK_SIZE}
    with open(os.path.join(DATA_DIR, 'tokenizer_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)


if __name__ == '__main__':
    main()
