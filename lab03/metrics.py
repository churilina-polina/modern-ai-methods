"""Метрики качества генерации."""
from collections import Counter


def words(text):
    return text.lower().replace('\n', ' ').split()


def ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(texts, n):
    """distinct-n = число уникальных n-грамм / общее число n-грамм (по всем текстам)."""
    grams = [g for t in texts for g in ngrams(words(t), n)]
    return len(set(grams)) / len(grams) if grams else 0.0


def repetition_rate(text, n=4):
    """Доля повторяющихся n-грамм внутри одного текста (признак зацикливания)."""
    grams = ngrams(words(text), n)
    if not grams:
        return 0.0
    counts = Counter(grams)
    return sum(c - 1 for c in counts.values()) / len(grams)
