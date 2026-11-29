"""Схема архитектуры модели (рисунок для отчёта): results/architecture.png."""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from common import RESULTS_DIR


def box(ax, x, y, w, h, text, color, fs=10.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                fc=color, ec='#333333', lw=1.2))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=1.3, color='#333333'))


def main():
    fig, ax = plt.subplots(figsize=(11, 12))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 13)
    ax.axis('off')
    cx = 4.2
    # вход
    box(ax, cx, 0.6, 4.6, 0.6, 'Идентификаторы токенов  x  (B × T),  T ≤ 256', '#eeeeee')
    arrow(ax, cx, 0.9, cx, 1.35)
    box(ax, cx - 1.35, 1.7, 2.4, 0.6, 'Эмбеддинг токенов\nE: 4096 × 384', '#cfe2f3', 9.5)
    box(ax, cx + 1.35, 1.7, 2.4, 0.6, 'Позиционный эмбеддинг\nP: 256 × 384', '#cfe2f3', 9.5)
    ax.text(cx, 1.7, '+', ha='center', va='center', fontsize=16, weight='bold')
    arrow(ax, cx, 2.0, cx, 2.45)
    box(ax, cx, 2.7, 3.2, 0.45, 'Dropout(0.1)  →  h(0)', '#eeeeee')
    arrow(ax, cx, 2.93, cx, 3.45)

    # блок Transformer
    ax.add_patch(FancyBboxPatch((cx - 3.0, 3.45), 6.0, 5.9, boxstyle='round,pad=0.02,rounding_size=0.15',
                                fc='#fff8e1', ec='#b8860b', lw=1.8, ls='--'))
    ax.text(cx + 3.15, 7.6, '× 6\nблоков', fontsize=13, weight='bold', color='#b8860b', va='center')
    box(ax, cx, 3.95, 2.6, 0.45, 'LayerNorm', '#d9ead3')
    arrow(ax, cx, 4.18, cx, 4.55)
    box(ax, cx, 5.15, 4.6, 1.1, 'Многоголовое причинное самовнимание\n6 голов × 64,  Q, K, V = LN(H)·W\n'
        'softmax(QKᵀ/√64 + M)·V,  M — маска (−∞ над диагональю)', '#f4cccc', 9.3)
    arrow(ax, cx, 5.7, cx, 6.05)
    ax.text(cx, 6.22, '⊕', ha='center', va='center', fontsize=18)
    box(ax, cx, 6.75, 2.6, 0.45, 'LayerNorm', '#d9ead3')
    arrow(ax, cx, 6.4, cx, 6.53)
    arrow(ax, cx, 6.98, cx, 7.3)
    box(ax, cx, 7.85, 4.6, 0.9, 'FFN: Linear 384→1536 → GELU →\nLinear 1536→384 → Dropout', '#d0e0e3', 9.5)
    arrow(ax, cx, 8.3, cx, 8.75)
    ax.text(cx, 8.92, '⊕', ha='center', va='center', fontsize=18)
    # остаточные связи
    ax.annotate('', xy=(cx - 0.2, 6.22), xytext=(cx - 2.6, 3.6),
                arrowprops=dict(arrowstyle='->', lw=1.2, color='#b8860b',
                                connectionstyle='angle,angleA=90,angleB=180,rad=0'))
    ax.annotate('', xy=(cx - 0.2, 8.92), xytext=(cx - 2.6, 6.35),
                arrowprops=dict(arrowstyle='->', lw=1.2, color='#b8860b',
                                connectionstyle='angle,angleA=90,angleB=180,rad=0'))
    ax.text(cx - 2.85, 4.9, 'остаточная\nсвязь', fontsize=8.5, color='#b8860b', rotation=90, va='center')
    ax.text(cx - 2.85, 7.6, 'остаточная\nсвязь', fontsize=8.5, color='#b8860b', rotation=90, va='center')

    arrow(ax, cx, 9.1, cx, 9.75)
    box(ax, cx, 10.0, 2.6, 0.45, 'LayerNorm', '#d9ead3')
    arrow(ax, cx, 10.23, cx, 10.6)
    box(ax, cx, 10.95, 4.6, 0.65, 'Линейный слой 384 → 4096 (логиты)\nвеса общие с эмбеддингом токенов', '#cfe2f3', 9.5)
    arrow(ax, cx, 11.28, cx, 11.7)
    box(ax, cx, 12.05, 4.6, 0.6, 'softmax → P(x_{t+1} | x_1..x_t)\n(обучение: CrossEntropy по логитам)', '#eeeeee', 9.5)

    # таблица параметров справа
    ax.text(8.0, 4.6, 'Параметры', fontsize=12, weight='bold')
    rows = [('эмбеддинги токенов', 1572864), ('позиционные', 98304),
            ('внимание (1 блок)', 591360), ('FFN (1 блок)', 1181568),
            ('LayerNorm (1 блок)', 1536), ('6 блоков', 10646784),
            ('финальный LN', 768), None, ('ИТОГО', 12318720)]
    lines = ['' if r is None else f'{r[0]:<19}{r[1]:>11,}'.replace(',', ' ') for r in rows]
    for i, l in enumerate(lines):
        ax.text(7.6, 4.1 - i * 0.38, l, fontsize=9.5, family='monospace',
                weight='bold' if 'ИТОГО' in l else 'normal')
    ax.set_title('Decoder-only Transformer, реализованный с нуля (≈12.3 млн параметров)', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'architecture.png'), dpi=150)
    print('Схема сохранена в results/architecture.png')


if __name__ == '__main__':
    main()
