"""Задание 5. Визуализация обучения: потери, перплексия, примеры генерации по эпохам."""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS_DIR
from task4_train import PROMPTS


def main(run='main'):
    log = json.load(open(os.path.join(RESULTS_DIR, f'train_log_{run}.json')))
    ep = [e for e in log['epochs'] if e['epoch'] > 0]
    epochs = [e['epoch'] for e in ep]
    train_loss = [e['train_loss'] for e in ep]
    val_loss = [e['val_loss'] for e in ep]
    val_ppl = [e['val_ppl'] for e in ep]
    steps_per_epoch = ep[0]['steps']

    print(f'{"Эпоха":>5} | {"train loss":>10} | {"val loss":>8} | {"val PPL":>8} | {"время, мин":>10}')
    print('-' * 54)
    e0 = log['epochs'][0]
    print(f'{0:>5} | {"-":>10} | {e0["val_loss"]:>8.3f} | {e0["val_ppl"]:>8.1f} | {"-":>10}')
    for e in ep:
        t = e.get('time_s_active', e['time_s'])
        print(f'{e["epoch"]:>5} | {e["train_loss"]:>10.3f} | {e["val_loss"]:>8.3f} | '
              f'{e["val_ppl"]:>8.2f} | {t / 60:>10.1f}')
    if 'pause_s' in log:
        print(f'Время обучения без простоя: {log["active_time_s"] / 60:.1f} мин '
              f'(во время 7-й эпохи ноутбук ушёл в сон на {log["pause_s"] / 3600:.1f} ч, '
              f'процесс стоял на паузе и затем продолжился)')
    else:
        print(f'Общее время обучения: {log["total_time_s"] / 60:.1f} мин')

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    steps = np.array([s['step'] for s in log['steps']])
    loss = np.array([s['loss'] for s in log['steps']])
    ax = axes[0]
    ax.plot(steps / steps_per_epoch, loss, color='tab:blue', alpha=0.3, lw=1,
            label='train loss (отдельные шаги)')
    ax.plot(epochs, train_loss, 'o-', color='tab:blue', lw=2, label='train loss (среднее за эпоху)')
    ax.plot(epochs, val_loss, 's-', color='tab:orange', lw=2, label='val loss (конец эпохи)')
    ax.set_xlabel('Эпоха')
    ax.set_ylabel('Кросс-энтропия')
    ax.set_title('Функция потерь на обучении и валидации')
    ax.set_ylim(min(train_loss + val_loss) - 0.2, 4.0)
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(epochs, val_ppl, 's-', color='tab:green', lw=2)
    for x, y in zip(epochs, val_ppl):
        ax.annotate(f'{y:.2f}', (x, y), textcoords='offset points', xytext=(0, 7),
                    ha='center', fontsize=9)
    ax.set_xlabel('Эпоха')
    ax.set_ylabel('Perplexity = exp(val loss)')
    ax.set_title('Перплексия на валидационной выборке')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'training_curves.png'), dpi=150)
    print('График сохранён в results/training_curves.png')

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(steps, [s['lr'] for s in log['steps']], color='tab:purple')
    ax.set_xlabel('Шаг')
    ax.set_ylabel('Скорость обучения')
    ax.set_title('Расписание: разогрев + косинусное затухание')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'lr_schedule.png'), dpi=150)

    chosen = sorted({epochs[0], epochs[len(epochs) // 2 - 1], epochs[-1]})
    print('\nГенерация (greedy, 80 токенов) по одному промпту на разных эпохах:')
    for prompt in PROMPTS[:2]:
        print(f'\nПромпт: «{prompt}»')
        for e in ep:
            if e['epoch'] in chosen:
                text = e['samples'][prompt].replace('\n', ' ')
                print(f'  [эпоха {e["epoch"]}] {text}')


if __name__ == '__main__':
    main(*sys.argv[1:])
