import common  # noqa: F401
from nltk.corpus import brown
from text_chunker import chunker

# 4.2 Первые N слов коллекции Brown
N = 12000
input_data = ' '.join(brown.words()[:N])

# 4.3 Разбиение на чанки по M слов
M = 700
chunks = chunker(input_data, M)
print(f'N = {N} words, M = {M} words per chunk')
print('Number of text chunks =', len(chunks), '\n')

# 4.4 Первые 20 чанков, по 50 символов каждого
for i, chunk in enumerate(chunks[:20], 1):
    print(f'Chunk {i:2d} ({len(chunk.split(" "))} words): {chunk[:50]}')
