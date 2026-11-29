"""Задание 7. Проблемы обучения: воспроизведение и анализ.

Эксперименты (короткие запуски того же task4_train.py):
  1) high_lr   — скорость обучения 1e-2 без разогрева (нестабильность);
  2) no_mask   — модель без маски причинности (утечка будущего токена);
  3) overfit   — 1 % обучающих данных, без dropout и weight decay (переобучение).
Анализ итоговой модели: зацикливание greedy и копирование из обучающей выборки
(данные берутся из results/generation.json, созданного task6_generation.py).
"""
import json
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import torch

from common import CKPT_DIR, EOS, RESULTS_DIR, get_device
from task2_tokenizer import load_tokenizer
from task6_generation import load_model

EXPERIMENTS = {
    'high_lr': ['--lr', '1e-2', '--min-lr', '1e-2', '--warmup', '1', '--max-steps', '600',
                '--epochs', '1', '--log-every', '10'],
    'no_mask': ['--no-causal', '--max-steps', '600', '--epochs', '1', '--log-every', '10'],
    'overfit': ['--train-frac', '0.01', '--dropout', '0', '--weight-decay', '0',
                '--epochs', '40', '--warmup', '50', '--log-every', '10'],
}


def run(name, extra):
    if os.path.exists(os.path.join(RESULTS_DIR, f'train_log_{name}.json')) and '--force' not in sys.argv:
        print(f'[{name}] лог уже есть, повторно не обучаем (используйте --force)')
        return
    print(f'[{name}] обучение: python task4_train.py --run {name} {" ".join(extra)}')
    subprocess.run([sys.executable, 'task4_train.py', '--run', name, *extra], check=True,
                   stdout=subprocess.DEVNULL)


def load_log(name):
    return json.load(open(os.path.join(RESULTS_DIR, f'train_log_{name}.json')))


def main():
    for name, extra in EXPERIMENTS.items():
        run(name, extra)
    main_log, hl, nm, of = (load_log(n) for n in ('main', 'high_lr', 'no_mask', 'overfit'))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    # 1. большая скорость обучения
    ax = axes[0]
    base = [s for s in main_log['steps'] if s['step'] <= 600]
    ax.plot([s['step'] for s in hl['steps']], [s['loss'] for s in hl['steps']],
            color='tab:red', label='lr = 1e-2 без разогрева')
    ax.plot([s['step'] for s in base], [s['loss'] for s in base], 'o-', color='tab:blue',
            label='lr = 1e-3 с разогревом (основной)')
    ax.set_title('1) Слишком большая скорость обучения')
    ax.set_xlabel('Шаг')
    ax.set_ylabel('train loss')
    ax.grid(alpha=0.3)
    ax.legend()
    # 2. без маски
    ax = axes[1]
    ax.plot([s['step'] for s in nm['steps']], [s['loss'] for s in nm['steps']],
            color='tab:red', label='без маски причинности')
    ax.plot([s['step'] for s in base], [s['loss'] for s in base], 'o-', color='tab:blue',
            label='с маской (основной)')
    ax.set_title('2) Обучение без маски причинности')
    ax.set_xlabel('Шаг')
    ax.set_ylabel('train loss')
    ax.grid(alpha=0.3)
    ax.legend()
    # 3. переобучение
    ax = axes[2]
    ep = [e for e in of['epochs'] if e['epoch'] > 0]
    ax.plot([e['epoch'] for e in ep], [e['train_loss'] for e in ep], 'o-', label='train loss')
    ax.plot([e['epoch'] for e in ep], [e['val_loss'] for e in ep], 's-', label='val loss')
    best = min(ep, key=lambda e: e['val_loss'])
    ax.axvline(best['epoch'], color='gray', ls='--', label=f'минимум val (эпоха {best["epoch"]})')
    ax.set_title('3) Переобучение: 1 % данных, без регуляризации')
    ax.set_xlabel('Эпоха')
    ax.set_ylabel('Кросс-энтропия')
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'problems.png'), dpi=150)

    print('\n1) Большая скорость обучения (lr=1e-2, без разогрева), первые 600 шагов:')
    for s in hl['steps'][::6]:
        b = next((x for x in main_log['steps'] if x['step'] == s['step']), None)
        print(f'    шаг {s["step"]:>3}: loss {s["loss"]:.3f}  |grad| {s["grad_norm"]:>6.2f}'
              + (f'    | основной: loss {b["loss"]:.3f}' if b else ''))
    print(f'    итог: val loss {hl["epochs"][-1]["val_loss"]:.3f} против '
          f'{next(x for x in main_log["steps"] if x["step"] == 600)["loss"]:.3f} '
          f'(train loss основной модели на шаге 600)')

    print('\n2) Без маски причинности (600 шагов):')
    print(f'    train loss на шаге 600: {nm["steps"][-1]["loss"]:.3f} '
          f'(у модели с маской {base[-1]["loss"]:.3f})')
    print(f'    val loss (тоже с «подглядыванием»): {nm["epochs"][-1]["val_loss"]:.3f}')
    device = get_device()
    tok = load_tokenizer()
    model = load_model(os.path.join(CKPT_DIR, 'no_mask_epoch01.pt'), device)
    prompt = 'Once upon a time, there was a little dog named'
    idx = torch.tensor([tok.encode(prompt).ids], device=device)
    out = model.generate(idx, 40, strategy='greedy', eos_id=tok.token_to_id(EOS))
    print(f'    генерация (greedy): «{tok.decode(out[0].tolist())}»')

    print('\n3) Переобучение на 1 % данных (без dropout и weight decay):')
    for e in ep:
        if e['epoch'] in (1, 5, 10, best['epoch'], 20, 30, 40):
            print(f'    эпоха {e["epoch"]:>2}: train {e["train_loss"]:.3f}  val {e["val_loss"]:.3f}')
    print(f'    минимум val loss {best["val_loss"]:.3f} на эпохе {best["epoch"]}, '
          f'к эпохе {ep[-1]["epoch"]}: train {ep[-1]["train_loss"]:.3f}, val {ep[-1]["val_loss"]:.3f}')

    gen = json.load(open(os.path.join(RESULTS_DIR, 'generation.json')))
    g = gen['strategies']['greedy']
    print('\n4) Зацикливание при жадном декодировании:')
    print(f'    доля повторяющихся 4-грамм: greedy {g["rep4"]:.3f}, '
          f'top-p 0.9 {gen["strategies"]["top-p p=0.9"]["rep4"]:.3f}, '
          f'реальные тексты {gen["reference"]["rep4"]:.3f}')
    print('\n5) Копирование фрагментов обучающей выборки (доля 8-грамм, найденных в train):')
    for name in ('greedy', 'temp τ=0.7', 'top-p p=0.9', 'temp τ=1.5'):
        print(f'    {name:<12} {gen["strategies"][name]["copy8"]:.3f}')
    print(f'    реальные тексты из val: {gen["reference"]["copy8"]:.3f}')
    print('\nГрафик сохранён в results/problems.png')


if __name__ == '__main__':
    main()
