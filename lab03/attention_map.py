"""Карты внимания обученной модели (иллюстрация работы маски причинности)."""
import os

import matplotlib.pyplot as plt
import torch

from common import CKPT_DIR, RESULTS_DIR, get_device
from task2_tokenizer import load_tokenizer
from task6_generation import load_model


def main():
    device = get_device()
    tok = load_tokenizer()
    ckpt = sorted(f for f in os.listdir(CKPT_DIR) if f.startswith('main_'))[-1]
    model = load_model(os.path.join(CKPT_DIR, ckpt), device)
    text = 'Lily had a red ball. She threw the ball to her dog, and the dog'
    enc = tok.encode(text)
    labels = [t.replace('Ġ', ' ') for t in enc.tokens]
    idx = torch.tensor([enc.ids], device=device)
    with torch.no_grad():
        model(idx, keep_attn=True)
    shown = [(0, 0), (2, 3), (5, 1)]   # (блок, голова)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    for ax, (layer, head) in zip(axes, shown):
        att = model.blocks[layer].attn.last_attn[0, head].cpu().numpy()
        ax.imshow(att, cmap='viridis')
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(f'Блок {layer + 1}, голова {head + 1}')
        ax.set_xlabel('ключ (на какой токен смотрим)')
        ax.set_ylabel('запрос (текущая позиция)')
    plt.suptitle('Веса внимания обученной модели: над диагональю нули (маска причинности)')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'attention_maps.png'), dpi=150, bbox_inches='tight')
    upper = max(model.blocks[l].attn.last_attn[0].triu(1).max().item() for l in range(6))
    print(f'Модель {ckpt}; текст: «{text}»')
    print(f'Максимальный вес внимания на будущие токены во всех блоках и головах: {upper:.1e}')
    print('Карты сохранены в results/attention_maps.png')


if __name__ == '__main__':
    main()
