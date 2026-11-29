"""Задание 3. Архитектура модели: состав, число параметров, проверка маски причинности."""
import json
import os

import torch

from common import RESULTS_DIR, get_device, set_seed
from model import GPT, GPTConfig
from task2_tokenizer import VOCAB_SIZE, BLOCK_SIZE


def main():
    set_seed()
    cfg = GPTConfig(vocab_size=VOCAB_SIZE, block_size=BLOCK_SIZE)
    model = GPT(cfg)
    print(model)

    groups = {
        'эмбеддинги токенов (общие с выходным слоем)': model.tok_emb.weight.numel(),
        'позиционные эмбеддинги': model.pos_emb.weight.numel(),
        f'{cfg.n_layer} блоков Transformer': sum(p.numel() for p in model.blocks.parameters()),
        '  из них внимание (на 1 блок)': sum(p.numel() for p in model.blocks[0].attn.parameters()),
        '  из них FFN (на 1 блок)': sum(p.numel() for p in model.blocks[0].ffn.parameters()),
        '  из них LayerNorm (на 1 блок)': sum(p.numel() for n, p in model.blocks[0].named_parameters()
                                            if n.startswith('ln')),
        'финальный LayerNorm': sum(p.numel() for p in model.ln_f.parameters()),
    }
    print('\nЧисло обучаемых параметров по частям:')
    for name, n in groups.items():
        print(f'    {name:<46} {n:>12,}')
    total = model.num_params()
    print(f'    {"ИТОГО (уникальные параметры)":<46} {total:>12,}  (~{total / 1e6:.1f} млн)')

    # проверка маски: изменение будущего токена не должно менять логиты прошлых позиций
    model.eval()
    x = torch.randint(0, VOCAB_SIZE, (1, 32))
    x2 = x.clone()
    x2[0, 20] = (x2[0, 20] + 1) % VOCAB_SIZE
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    past = (l1[0, :20] - l2[0, :20]).abs().max().item()
    future = (l1[0, 20:] - l2[0, 20:]).abs().max().item()
    print('\nПроверка маски причинности (меняем токен на позиции 20):')
    print(f'    макс. изменение логитов на позициях 0-19:  {past:.2e}')
    print(f'    макс. изменение логитов на позициях 20-31: {future:.2e}')

    _, loss = model(x[:, :-1], x[:, 1:])
    print(f'\nПотери случайно инициализированной модели: {loss.item():.3f} '
          f'(ожидаемо ln({VOCAB_SIZE}) = {torch.log(torch.tensor(float(VOCAB_SIZE))):.3f})')
    print('Устройство для обучения:', get_device())

    with open(os.path.join(RESULTS_DIR, 'model_params.json'), 'w') as f:
        json.dump({'total': total, **groups, 'config': cfg.__dict__}, f, indent=2,
                  ensure_ascii=False)


if __name__ == '__main__':
    main()
