"""Графики к заданию 8: дообучение distilgpt2 и сравнение с моделью, обученной с нуля."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import RESULTS_DIR as RESULTS

tr = json.load(open(os.path.join(RESULTS, 'transfer.json'), encoding='utf-8'))
gen = json.load(open(os.path.join(RESULTS, 'generation.json'), encoding='utf-8'))

steps = [s['step'] for s in tr['log']['steps']]
loss = [s['loss'] for s in tr['log']['steps']]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.plot(steps, loss, marker='o', ms=3, color='#1f77b4', label='train loss (distilgpt2)')
ax1.axhline(tr['zero_shot']['val_loss'], color='#d62728', ls='--', label='val loss до дообучения')
ax1.axhline(tr['finetuned']['val_loss'], color='#2ca02c', ls='--', label='val loss после дообучения')
ax1.set_xlabel('Шаг')
ax1.set_ylabel('Cross-entropy (токены GPT-2)')
ax1.set_title('Дообучение distilgpt2 на TinyStories')
ax1.grid(alpha=0.3)
ax1.legend()

v = gen
labels = ['С нуля\n(12.3 млн)', 'distilgpt2\nzero-shot', 'distilgpt2\n+ дообучение']
ppl_w = [v['ppl_word'], tr['zero_shot']['ppl_word'], tr['finetuned']['ppl_word']]
colors = ['#ff7f0e', '#d62728', '#2ca02c']
bars = ax2.bar(labels, ppl_w, color=colors)
for b, val in zip(bars, ppl_w):
    ax2.text(b.get_x() + b.get_width() / 2, val + 0.8, f'{val:.2f}', ha='center')
ax2.set_ylabel('Перплексия на слово (val)')
ax2.set_title('Сравнение моделей (меньше — лучше)')
ax2.set_ylim(0, max(ppl_w) * 1.15)
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
out = os.path.join(RESULTS, 'transfer.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print('saved', out)
