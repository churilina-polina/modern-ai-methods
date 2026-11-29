"""Задание 8. Transfer Learning: дообучение distilgpt2 на том же корпусе и сравнение.

* та же обучающая и валидационная выборка (data/train.json, data/val.json);
* тот же протокол оценки: истории склеиваются через <|endoftext|>, поток режется
  на неперекрывающиеся окна по 256 токенов;
* так как токенизаторы разные (свой BPE на 4096 токенов против GPT-2 BPE на 50257),
  перплексия на токен напрямую несравнима — для сравнения она пересчитывается
  на слово и в биты на символ (суммарная NLL / число слов или символов текста);
* генерация теми же функциями, на тех же промптах и с той же длиной.
"""
import json
import math
import os
import platform
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import CKPT_DIR, DATA_DIR, RESULTS_DIR, get_device, set_seed
from metrics import distinct_n, repetition_rate, words
from model import sample_next
from task6_generation import MAX_NEW, PROMPTS, SEEDS, copy_rate, train_ngram_index

MODEL_NAME = 'distilgpt2'
BLOCK = 256
BATCH = 16
EPOCHS = 1
LR = 5e-5
WARMUP = 100
WEIGHT_DECAY = 0.01
OUT_DIR = os.path.join(CKPT_DIR, 'distilgpt2_tinystories')


def encode(tok, stories):
    ids = []
    for enc in tok(stories)['input_ids']:
        ids.extend(enc)
        ids.append(tok.eos_token_id)
    return np.array(ids, dtype=np.int64)


def windows(ids, offset=0):
    n = (len(ids) - offset) // (BLOCK + 1)
    return torch.from_numpy(ids[offset:offset + n * (BLOCK + 1)].reshape(n, BLOCK + 1))


@torch.no_grad()
def evaluate(model, val_w, device, bs=32):
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(val_w), bs):
        w = val_w[i:i + bs].to(device)
        logits = model(w[:, :-1]).logits.float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                 w[:, 1:].reshape(-1), reduction='sum')
        total += loss.item()
        count += w[:, 1:].numel()
    model.train()
    return total / count, count


def normalized(val_loss, n_eval, n_total_tokens, n_words, n_chars):
    frac = n_eval / n_total_tokens
    total = val_loss * n_eval
    return {'val_loss': val_loss, 'ppl_token': math.exp(val_loss),
            'ppl_word': math.exp(total / (n_words * frac)),
            'bpc': total / (n_chars * frac) / math.log(2)}


@torch.no_grad()
def generate(model, tok, device, prompt, seed, strategy='greedy', **kw):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    idx = torch.tensor([tok(prompt)['input_ids']], device=device)
    start = idx.shape[1]
    for _ in range(MAX_NEW):
        logits = model(idx[:, -BLOCK:]).logits[:, -1, :].float()
        nxt = logits.argmax(-1, keepdim=True) if strategy == 'greedy' else \
            sample_next(logits, generator=gen, **kw)
        idx = torch.cat([idx, nxt], dim=1)
        if nxt.item() == tok.eos_token_id:
            break
    return tok.decode(idx[0, start:].tolist(), skip_special_tokens=True)


def gen_metrics(model, tok, device, index):
    res = {}
    for name, strategy, kw, seeds in [('greedy', 'greedy', {}, [0]),
                                      ('top-p p=0.9', 'sample', {'top_p': 0.9}, SEEDS)]:
        texts = {p: [generate(model, tok, device, p, s, strategy, **kw) for s in seeds]
                 for p in PROMPTS}
        flat = [t for ts in texts.values() for t in ts]
        per_seed = [[texts[p][i] for p in PROMPTS] for i in range(len(seeds))]
        res[name] = {'distinct1': float(np.mean([distinct_n(t, 1) for t in per_seed])),
                     'distinct2': float(np.mean([distinct_n(t, 2) for t in per_seed])),
                     'rep4': float(np.mean([repetition_rate(t) for t in flat])),
                     'copy8': copy_rate(flat, index), 'texts': texts}
    return res


def device_memory_mb(device):
    if device.type == 'mps':
        return torch.mps.driver_allocated_memory() / 2**20
    if device.type == 'cuda':
        return torch.cuda.max_memory_allocated() / 2**20
    return float('nan')


def main():
    set_seed()
    device = get_device()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Предобученная модель {MODEL_NAME}: {n_params:,} параметров, '
          f'словарь {tok.vocab_size}, устройство {device} ({platform.machine()})')

    train = json.load(open(os.path.join(DATA_DIR, 'train.json')))
    val = json.load(open(os.path.join(DATA_DIR, 'val.json')))
    dstats = json.load(open(os.path.join(DATA_DIR, 'dataset_stats.json')))
    t0 = time.time()
    train_ids, val_ids = encode(tok, train), encode(tok, val)
    print(f'Токенизация GPT-2: train {len(train_ids):,} токенов, val {len(val_ids):,} '
          f'({dstats["val"]["chars"] / len(val_ids):.2f} символа на токен), {time.time() - t0:.0f} с')
    val_w = windows(val_ids)
    norm = lambda loss, n: normalized(loss, n, len(val_ids), dstats['val']['words'],
                                      dstats['val']['chars'])

    index = train_ngram_index()
    loss0, n_eval = evaluate(model, val_w, device)
    zero = norm(loss0, n_eval)
    print(f'\nДо дообучения (zero-shot): val loss {loss0:.3f}, PPL на токен {zero["ppl_token"]:.2f}, '
          f'на слово {zero["ppl_word"]:.2f}, бит/символ {zero["bpc"]:.3f}')
    zero_gen = {p: generate(model, tok, device, p, 0) for p in PROMPTS[:2]}
    print('    пример (greedy):', zero_gen[PROMPTS[0]].replace('\n', ' ')[:200])

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': WEIGHT_DECAY},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=LR)
    steps_per_epoch = len(train_ids) // (BLOCK + 1) // BATCH
    total_steps = steps_per_epoch * EPOCHS
    print(f'\nДообучение: {EPOCHS} эпоха, {total_steps} шагов, батч {BATCH} x {BLOCK} токенов, '
          f'AdamW lr {LR:g}, разогрев {WARMUP} + косинус, weight decay {WEIGHT_DECAY}, bf16')
    log = {'steps': [], 'epochs': [{'epoch': 0, **zero}]}
    step, t_start = 0, time.time()
    model.train()
    for epoch in range(1, EPOCHS + 1):
        w_all = windows(train_ids, int(np.random.randint(0, BLOCK)))
        w_all = w_all[torch.randperm(len(w_all))]
        ep_loss = 0.0
        for b in range(steps_per_epoch):
            lr = LR * (step + 1) / WARMUP if step < WARMUP else \
                0.5 * LR * (1 + math.cos(math.pi * (step - WARMUP) / max(1, total_steps - WARMUP)))
            for g in opt.param_groups:
                g['lr'] = lr
            w = w_all[b * BATCH:(b + 1) * BATCH].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(
                        model(w[:, :-1]).logits.float().reshape(-1, model.config.vocab_size),
                        w[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
            if step % 100 == 0:
                log['steps'].append({'step': step, 'loss': loss.item(), 'lr': lr})
                print(f'    шаг {step:>5}/{total_steps}  loss {loss.item():.3f}  '
                      f'{time.time() - t_start:.0f} с', flush=True)
            step += 1
        loss_e, n_eval = evaluate(model, val_w, device)
        log['epochs'].append({'epoch': epoch, 'train_loss': ep_loss / steps_per_epoch,
                              **norm(loss_e, n_eval)})
    train_time = time.time() - t_start
    mem = device_memory_mb(device)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    size_mb = sum(os.path.getsize(os.path.join(OUT_DIR, f)) for f in os.listdir(OUT_DIR)) / 2**20
    ft = log['epochs'][-1]
    print(f'\nПосле дообучения: val loss {ft["val_loss"]:.3f}, PPL на токен {ft["ppl_token"]:.2f}, '
          f'на слово {ft["ppl_word"]:.2f}, бит/символ {ft["bpc"]:.3f}')
    print(f'Время дообучения {train_time / 60:.1f} мин, память GPU ~{mem:.0f} МБ, '
          f'размер весов {size_mb:.0f} МБ')

    ft_gen = gen_metrics(model, tok, device, index)
    scratch = json.load(open(os.path.join(RESULTS_DIR, 'generation.json')))
    main_log = json.load(open(os.path.join(RESULTS_DIR, 'train_log_main.json')))
    mparams = json.load(open(os.path.join(RESULTS_DIR, 'model_params.json')))
    result = {'zero_shot': zero, 'finetuned': ft, 'train_time_s': train_time, 'memory_mb': mem,
              'weights_mb': size_mb, 'params': n_params, 'steps': total_steps,
              'train_tokens': int(len(train_ids)), 'log': log, 'generation': ft_gen,
              'zero_shot_samples': zero_gen}
    with open(os.path.join(RESULTS_DIR, 'transfer.json'), 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    sg = scratch['strategies']
    rows = [
        ('Параметров', f'{mparams["total"]:,}', f'{n_params:,}'),
        ('Словарь', '4 096 (свой BPE)', f'{tok.vocab_size:,} (GPT-2 BPE)'),
        ('Эпох / шагов', f'{len(main_log["epochs"]) - 1} / {main_log["epochs"][-1]["steps"]}',
         f'{EPOCHS} / {total_steps}'),
        ('Время обучения, мин', f'{main_log["total_time_s"] / 60:.1f}', f'{train_time / 60:.1f}'),
        ('PPL на токен (свой токенизатор)', f'{scratch["val_ppl"]:.2f}', f'{ft["ppl_token"]:.2f}'),
        ('PPL на слово', f'{scratch["ppl_word"]:.2f}', f'{ft["ppl_word"]:.2f}'),
        ('Бит на символ', f'{scratch["bpc"]:.3f}', f'{ft["bpc"]:.3f}'),
        ('distinct-2 (top-p 0.9)', f'{sg["top-p p=0.9"]["distinct2"]:.3f}',
         f'{ft_gen["top-p p=0.9"]["distinct2"]:.3f}'),
        ('Повторы 4-грамм (greedy)', f'{sg["greedy"]["rep4"]:.3f}', f'{ft_gen["greedy"]["rep4"]:.3f}'),
        ('Копирование 8-грамм (top-p 0.9)', f'{sg["top-p p=0.9"]["copy8"]:.3f}',
         f'{ft_gen["top-p p=0.9"]["copy8"]:.3f}'),
    ]
    print(f'\n{"Показатель":<34} | {"С нуля":>18} | {"distilgpt2 + FT":>22}')
    print('-' * 80)
    for r in rows:
        print(f'{r[0]:<34} | {r[1]:>18} | {r[2]:>22}')
    print(f'(PPL на слово distilgpt2 без дообучения: {zero["ppl_word"]:.2f})')

    for prompt in PROMPTS[:2]:
        print(f'\nПромпт: «{prompt}» (top-p 0.9, первый запуск)')
        print('  [с нуля]     ', sg['top-p p=0.9']['texts'][prompt][0].replace('\n', ' ').strip())
        print('  [distilgpt2] ', ft_gen['top-p p=0.9']['texts'][prompt][0].replace('\n', ' ').strip())


if __name__ == '__main__':
    main()
