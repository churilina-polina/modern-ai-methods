"""Задание 6. Анализ качества генерации итоговой модели.

* перплексия на валидации (float32), а также в пересчёте на слово и на символ —
  эти величины не зависят от токенизатора и нужны для сравнения в задании 8;
* стратегии декодирования: greedy, temperature, top-k, top-p — на одинаковых
  промптах, с одинаковой длиной генерации, по 3 запуска для случайных стратегий;
* distinct-n, доля повторяющихся 4-грамм, доля 8-грамм, дословно встречающихся
  в обучающей выборке (проверка на копирование).
"""
import json
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import CKPT_DIR, DATA_DIR, EOS, RESULTS_DIR, get_device, set_seed
from metrics import distinct_n, ngrams, repetition_rate, words
from model import GPT, GPTConfig
from task2_tokenizer import BLOCK_SIZE, load_tokenizer
from task4_train import evaluate, load_ids, make_windows

PROMPTS = ['Once upon a time, there was a little dog named',
           'Lily and her mom went to the park. Lily saw',
           'Tom was sad because',
           'One day, a big red ball',
           'The little bird wanted to fly, but']
MAX_NEW = 120
SEEDS = [0, 1, 2]
STRATEGIES = {
    'greedy':       dict(strategy='greedy'),
    'temp τ=0.7':   dict(strategy='sample', temperature=0.7),
    'temp τ=1.0':   dict(strategy='sample', temperature=1.0),
    'temp τ=1.5':   dict(strategy='sample', temperature=1.5),
    'top-k k=10':   dict(strategy='sample', top_k=10),
    'top-k k=50':   dict(strategy='sample', top_k=50),
    'top-p p=0.9':  dict(strategy='sample', top_p=0.9),
    'top-p p=0.5':  dict(strategy='sample', top_p=0.5),
}


def load_model(path, device):
    ckpt = torch.load(path, map_location='cpu')
    model = GPT(GPTConfig(**ckpt['config']))
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval()


def train_ngram_index(n=8):
    """Хэши всех n-грамм слов обучающей выборки (для поиска дословного копирования)."""
    train = json.load(open(os.path.join(DATA_DIR, 'train.json')))
    hashes = {hash(g) for t in train for g in ngrams(words(t), n)}
    return hashes


def copy_rate(texts, index, n=8):
    grams = [g for t in texts for g in ngrams(words(t), n)]
    return sum(hash(g) in index for g in grams) / len(grams) if grams else 0.0


def generate(model, tok, device, prompt, params, seed):
    gen = torch.Generator().manual_seed(seed)
    idx = torch.tensor([tok.encode(prompt).ids], device=device)
    out = model.generate(idx, MAX_NEW, generator=gen, eos_id=tok.token_to_id(EOS), **params)
    return tok.decode(out[0, idx.shape[1]:].tolist())   # только продолжение


def main(ckpt_name=None):
    set_seed()
    device = get_device()
    tok = load_tokenizer()
    if ckpt_name is None:
        ckpt_name = sorted(f for f in os.listdir(CKPT_DIR) if f.startswith('main_'))[-1]
    model = load_model(os.path.join(CKPT_DIR, ckpt_name), device)
    print(f'Модель: {ckpt_name}, параметров {model.num_params():,}')

    val_ids = load_ids('val')
    val_loss = evaluate(model, make_windows(val_ids, BLOCK_SIZE), device)
    tstats = json.load(open(os.path.join(DATA_DIR, 'tokenizer_stats.json')))
    dstats = json.load(open(os.path.join(DATA_DIR, 'dataset_stats.json')))
    n_tok = (len(val_ids) // (BLOCK_SIZE + 1)) * BLOCK_SIZE   # число оцененных токенов
    frac = n_tok / tstats['val_tokens']                        # доля покрытого текста
    total_nll = val_loss * n_tok
    ppl_word = math.exp(total_nll / (dstats['val']['words'] * frac))
    bpc = total_nll / (tstats['val_chars'] * frac) / math.log(2)
    print(f'\nВалидация: loss {val_loss:.4f}, перплексия (на токен BPE) {math.exp(val_loss):.2f}')
    print(f'    перплексия на слово {ppl_word:.2f}, бит на символ {bpc:.3f}')

    print('\nСтроим индекс 8-грамм обучающей выборки...')
    index = train_ngram_index()
    val_texts = json.load(open(os.path.join(DATA_DIR, 'val.json')))[:200]   # эталон: начала реальных историй
    ref_texts = [' '.join(words(t)[:90]) for t in val_texts]
    # эталон считаем так же, как для генерации: группами по 5 текстов, затем среднее
    groups = [ref_texts[i:i + len(PROMPTS)] for i in range(0, len(ref_texts), len(PROMPTS))]
    ref_d = {n: float(np.mean([distinct_n(g, n) for g in groups])) for n in (1, 2, 3)}
    results = {'val_loss': val_loss, 'val_ppl': math.exp(val_loss), 'ppl_word': ppl_word,
               'bpc': bpc, 'strategies': {}, 'reference': {
                   'distinct1': ref_d[1], 'distinct2': ref_d[2], 'distinct3': ref_d[3],
                   'rep4': float(np.mean([repetition_rate(t) for t in ref_texts])),
                   'copy8': copy_rate(ref_texts, index)}}

    print(f'\n{"Стратегия":<15} | {"dist-1":>6} | {"dist-2":>6} | {"dist-3":>6} | '
          f'{"повт. 4-гр":>10} | {"копир. 8-гр":>11} | {"слов":>5}')
    print('-' * 78)
    for name, params in STRATEGIES.items():
        seeds = [0] if params['strategy'] == 'greedy' else SEEDS
        texts = {p: [generate(model, tok, device, p, params, s) for s in seeds] for p in PROMPTS}
        flat = [t for ts in texts.values() for t in ts]
        # distinct-n считаем отдельно для каждого запуска и усредняем
        per_seed = [[texts[p][i] for p in PROMPTS] for i in range(len(seeds))]
        r = {'distinct1': float(np.mean([distinct_n(t, 1) for t in per_seed])),
             'distinct2': float(np.mean([distinct_n(t, 2) for t in per_seed])),
             'distinct3': float(np.mean([distinct_n(t, 3) for t in per_seed])),
             'rep4': float(np.mean([repetition_rate(t) for t in flat])),
             'copy8': copy_rate(flat, index),
             'words': float(np.mean([len(words(t)) for t in flat])),
             'texts': texts}
        results['strategies'][name] = r
        print(f'{name:<15} | {r["distinct1"]:>6.3f} | {r["distinct2"]:>6.3f} | '
              f'{r["distinct3"]:>6.3f} | {r["rep4"]:>10.3f} | {r["copy8"]:>11.3f} | {r["words"]:>5.0f}')
    ref = results['reference']
    print(f'{"реальные тексты":<15} | {ref["distinct1"]:>6.3f} | {ref["distinct2"]:>6.3f} | '
          f'{ref["distinct3"]:>6.3f} | {ref["rep4"]:>10.3f} | {ref["copy8"]:>11.3f} | {90:>5}')

    with open(os.path.join(RESULTS_DIR, 'generation.json'), 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    prompt = PROMPTS[0]
    print(f'\nПримеры для промпта «{prompt}» (первый запуск):')
    for name, r in results['strategies'].items():
        print(f'\n[{name}] {r["texts"][prompt][0].strip()}')

    names = list(results['strategies'])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, (key, label) in enumerate([('distinct1', 'distinct-1'), ('distinct2', 'distinct-2'),
                                      ('rep4', 'доля повторов 4-грамм'),
                                      ('copy8', 'доля 8-грамм из train')]):
        vals = [results['strategies'][n][key] for n in names]
        ax.bar(x + (i - 1.5) * 0.2, vals, 0.2, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_title('Сравнение стратегий декодирования (5 промптов, 120 токенов)')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'decoding_strategies.png'), dpi=150)
    print('\nГрафик сохранён в results/decoding_strategies.png')


if __name__ == '__main__':
    main(*sys.argv[1:])
