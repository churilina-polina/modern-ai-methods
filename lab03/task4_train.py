"""Задание 4. Обучение модели с нуля.

Функция потерь — кросс-энтропия следующего токена, оптимизатор AdamW,
расписание скорости обучения — линейный разогрев + косинусное затухание,
регуляризация — Dropout и Weight Decay, ограничение нормы градиента.
После каждой эпохи считаются потери и перплексия на валидации,
генерируется текст по фиксированным промптам и сохраняется чекпойнт.

Запуск основного эксперимента:  python task4_train.py
Эксперименты задания 7:          python task4_train.py --run high_lr --lr 1e-2 --epochs 1
                                 python task4_train.py --run no_mask --no-causal --epochs 1
"""
import argparse
import json
import math
import os
import platform
import time

import numpy as np
import torch

from common import CKPT_DIR, DATA_DIR, EOS, RESULTS_DIR, get_device, set_seed
from model import GPT, GPTConfig
from task2_tokenizer import BLOCK_SIZE, VOCAB_SIZE, load_tokenizer

PROMPTS = ['Once upon a time, there was a little dog named',
           'Lily and her mom went to the park. Lily saw',
           'Tom was sad because']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='main')
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--min-lr', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=300)
    p.add_argument('--weight-decay', type=float, default=0.1)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--no-causal', action='store_true')
    p.add_argument('--train-frac', type=float, default=1.0,
                   help='доля обучающего потока токенов (эксперимент с переобучением)')
    p.add_argument('--max-steps', type=int, default=0, help='ограничение шагов (0 = без)')
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--no-amp', dest='amp', action='store_false', help='обучать в fp32')
    return p.parse_args()


def load_ids(name):
    return np.fromfile(os.path.join(DATA_DIR, f'{name}.bin'), dtype=np.uint16).astype(np.int64)


def make_windows(ids, block, offset=0):
    """Неперекрывающиеся окна длины block+1 (вход + сдвинутая на 1 цель)."""
    n = (len(ids) - offset) // (block + 1)
    return torch.from_numpy(ids[offset:offset + n * (block + 1)].reshape(n, block + 1))


@torch.no_grad()
def evaluate(model, windows, device, batch_size=64):
    """Средняя кросс-энтропия по всем токенам валидации (натуральный логарифм)."""
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(windows), batch_size):
        w = windows[i:i + batch_size].to(device)
        _, loss = model(w[:, :-1], w[:, 1:])
        n = w[:, 1:].numel()
        total += loss.item() * n
        count += n
    model.train()
    return total / count


def generate_samples(model, tok, device, max_new_tokens=80):
    eos_id = tok.token_to_id(EOS)
    out = {}
    for prompt in PROMPTS:
        idx = torch.tensor([tok.encode(prompt).ids], device=device)
        res = model.generate(idx, max_new_tokens, strategy='greedy', eos_id=eos_id)
        out[prompt] = tok.decode(res[0].tolist())
    return out


def lr_at(step, total, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, total - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, progress)))


def main():
    args = parse_args()
    set_seed()
    device = get_device()
    tok = load_tokenizer()
    train_ids, val_ids = load_ids('train'), load_ids('val')
    if args.train_frac < 1.0:
        train_ids = train_ids[:int(len(train_ids) * args.train_frac)]
    val_windows = make_windows(val_ids, BLOCK_SIZE)

    cfg = GPTConfig(vocab_size=VOCAB_SIZE, block_size=BLOCK_SIZE,
                    dropout=args.dropout, causal=not args.no_causal)
    model = GPT(cfg).to(device)

    # weight decay только для матриц весов; смещения, LayerNorm и эмбеддинги позиций — без него
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and 'pos_emb' not in n]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2 or 'pos_emb' in n]
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': args.weight_decay},
                                   {'params': no_decay, 'weight_decay': 0.0}],
                                  lr=args.lr, betas=(0.9, 0.95))

    steps_per_epoch = len(train_ids) // (BLOCK_SIZE + 1) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    hparams = {
        'Параметров модели': f'{model.num_params():,}',
        'Блоков / голов / размерность': f'{cfg.n_layer} / {cfg.n_head} / {cfg.n_embd}',
        'Окно контекста': BLOCK_SIZE, 'Размер словаря': VOCAB_SIZE,
        'Размер батча': args.batch_size, 'Токенов за шаг': args.batch_size * BLOCK_SIZE,
        'Эпох': args.epochs, 'Шагов за эпоху': steps_per_epoch, 'Всего шагов': total_steps,
        'Оптимизатор': 'AdamW (betas 0.9, 0.95)',
        'Скорость обучения': f'{args.lr:g} -> {args.min_lr:g}',
        'Расписание': f'линейный разогрев {args.warmup} шагов + косинус',
        'Weight decay': args.weight_decay, 'Dropout': args.dropout,
        'Ограничение нормы градиента': args.grad_clip,
        'Точность вычислений': 'bfloat16 (autocast), валидация в float32' if args.amp else 'float32',
        'Доля обучающих данных': args.train_frac,
        'Маска причинности': 'да' if cfg.causal else 'НЕТ',
        'Устройство': f'{device} ({platform.processor() or platform.machine()})',
        'PyTorch': torch.__version__,
    }
    print(f'Запуск «{args.run}». Гиперпараметры:')
    for k, v in hparams.items():
        print(f'    {k:<30} {v}')

    log = {'run': args.run, 'hparams': hparams, 'steps': [], 'epochs': []}
    init_val = evaluate(model, val_windows, device)
    log['epochs'].append({'epoch': 0, 'train_loss': None, 'val_loss': init_val,
                          'val_ppl': math.exp(init_val)})
    print(f'\nЭпоха 0 (до обучения): val loss {init_val:.3f}, ppl {math.exp(init_val):.1f}')

    step, t_start, stop = 0, time.time(), False
    for epoch in range(1, args.epochs + 1):
        # каждая эпоха — новое смещение нарезки и новый порядок окон
        offset = int(np.random.randint(0, BLOCK_SIZE))
        windows = make_windows(train_ids, BLOCK_SIZE, offset)
        windows = windows[torch.randperm(len(windows))]
        model.train()
        ep_loss, ep_n, t_ep = 0.0, 0, time.time()
        for b in range(steps_per_epoch):
            lr = lr_at(step, total_steps, args)
            for g in optimizer.param_groups:
                g['lr'] = lr
            w = windows[b * args.batch_size:(b + 1) * args.batch_size].to(device)
            # смешанная точность bf16 ускоряет обучение на GPU Apple в ~1.7 раза
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
                _, loss = model(w[:, :-1], w[:, 1:])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            lv = loss.item()
            ep_loss += lv
            ep_n += 1
            if step % args.log_every == 0:
                log['steps'].append({'step': step, 'loss': lv, 'lr': lr,
                                     'grad_norm': float(gnorm)})
                print(f'    шаг {step:>5}/{total_steps}  loss {lv:.3f}  lr {lr:.2e}  '
                      f'|grad| {float(gnorm):.2f}  {time.time() - t_start:.0f} с', flush=True)
            step += 1
            if not math.isfinite(lv) or (args.max_steps and step >= args.max_steps):
                stop = True
                break

        val_loss = evaluate(model, val_windows, device)
        train_loss = ep_loss / max(ep_n, 1)
        samples = generate_samples(model, tok, device)
        ep_time = time.time() - t_ep
        log['epochs'].append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
                              'val_ppl': math.exp(val_loss), 'time_s': ep_time,
                              'steps': step, 'samples': samples})
        print(f'Эпоха {epoch}: train loss {train_loss:.3f}, val loss {val_loss:.3f}, '
              f'val ppl {math.exp(val_loss):.2f}, время {ep_time / 60:.1f} мин')
        print('    ' + samples[PROMPTS[0]].replace('\n', ' ')[:200])
        torch.save({'model': model.state_dict(), 'config': cfg.__dict__, 'epoch': epoch},
                   os.path.join(CKPT_DIR, f'{args.run}_epoch{epoch:02d}.pt'))
        with open(os.path.join(RESULTS_DIR, f'train_log_{args.run}.json'), 'w') as f:
            json.dump(log, f, indent=2, ensure_ascii=False)
        if stop:
            break

    log['total_time_s'] = time.time() - t_start
    with open(os.path.join(RESULTS_DIR, f'train_log_{args.run}.json'), 'w') as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    print(f'\nОбучение завершено за {log["total_time_s"] / 60:.1f} мин')


if __name__ == '__main__':
    main()
