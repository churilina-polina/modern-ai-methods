"""Decoder-only Transformer (GPT-подобная модель), реализованный с нуля на PyTorch.

Состав: эмбеддинги токенов + позиционные эмбеддинги -> N блоков Transformer
(Pre-LN: LayerNorm -> многоголовое причинное самовнимание -> остаточная связь,
LayerNorm -> FFN -> остаточная связь) -> финальный LayerNorm -> линейная
проекция на словарь (логиты).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 256      # окно контекста
    n_layer: int = 6           # число блоков Transformer
    n_head: int = 6            # число голов внимания
    n_embd: int = 384          # размерность скрытого представления
    dropout: float = 0.1
    causal: bool = True        # False — эксперимент «без маски» из задания 7


class CausalSelfAttention(nn.Module):
    """Многоголовое самовнимание с маской причинности."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, 'n_embd должно делиться на n_head'
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.causal = cfg.causal
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # W_Q, W_K, W_V одной матрицей
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)       # выходная проекция голов
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # M: 0 для разрешённых позиций (текущая и прошлые), -inf для будущих
        mask = torch.full((cfg.block_size, cfg.block_size), float('-inf')).triu(1)
        self.register_buffer('mask', mask, persistent=False)
        self.last_attn = None  # веса внимания для визуализации

    def forward(self, x, keep_attn=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # QK^T / sqrt(d_k)
        if self.causal:
            scores = scores + self.mask[:T, :T]                        # + M
        att = F.softmax(scores, dim=-1)
        if keep_attn:
            self.last_attn = att.detach()
        att = self.attn_drop(att)
        y = att @ v                                                    # softmax(...) V
        y = y.transpose(1, 2).contiguous().view(B, T, C)               # конкатенация голов
        return self.resid_drop(self.proj(y))


class FeedForward(nn.Module):
    """Полносвязная сеть блока: Linear -> GELU -> Linear (расширение в 4 раза)."""

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Блок Transformer в варианте Pre-LN."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffn = FeedForward(cfg)

    def forward(self, x, keep_attn=False):
        x = x + self.attn(self.ln1(x), keep_attn)   # U = H + Attention(LN(H))
        x = x + self.ffn(self.ln2(x))               # H' = U + FFN(LN(U))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # E[x_t]
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)   # P_t
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight   # связывание весов входа и выхода
        self.apply(self._init_weights)
        # уменьшенная инициализация проекций, которые складываются в остаточный поток
        for name, p in self.named_parameters():
            if name.endswith('proj.weight') or name.endswith('net.2.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, idx, targets=None, keep_attn=False):
        B, T = idx.shape
        assert T <= self.cfg.block_size, 'последовательность длиннее окна контекста'
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))   # h(0) = E[x_t] + P_t
        for block in self.blocks:
            x = block(x, keep_attn)
        logits = self.lm_head(self.ln_f(x))                     # (B, T, vocab)
        loss = None
        if targets is not None:
            # CrossEntropyLoss принимает логиты, softmax отдельно не нужен
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, strategy='greedy', temperature=1.0,
                 top_k=None, top_p=None, eos_id=None, generator=None):
        """Авторегрессионная генерация: greedy, temperature, top-k, top-p."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if strategy == 'greedy':
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                next_id = sample_next(logits, temperature, top_k, top_p, generator)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and next_id.item() == eos_id:
                break
        return idx


def sample_next(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    """Выбор следующего токена сэмплированием из p_i = exp(z_i/τ) / Σ exp(z_j/τ)."""
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
        logits = logits.masked_fill(logits < kth, float('-inf'))
    if top_p is not None:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # убираем токены, если без них суммарная вероятность уже >= p
        remove = cum - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits = sorted_logits.masked_fill(remove, float('-inf'))
        logits = torch.full_like(logits, float('-inf')).scatter(1, sorted_idx, sorted_logits)
    probs = F.softmax(logits, dim=-1)   # перенормировка после фильтрации
    return torch.multinomial(probs.cpu(), 1, generator=generator).to(logits.device)
