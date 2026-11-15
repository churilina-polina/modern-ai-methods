import common  # noqa: F401
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import brown
from text_chunker import chunker

# 5.2 Первые N слов Brown, чанки по M слов, каждому чанку — индекс
N = 5400
M = 800
input_data = ' '.join(brown.words()[:N])
text_chunks = chunker(input_data, M)

chunks = []
for count, chunk in enumerate(text_chunks):
    chunks.append({'index': count, 'text': chunk})

# 5.3 Терм-документная матрица. min_df/max_df оставляют слова,
# встречающиеся не меньше чем в 7 и не больше чем в 20 документах (чтобы матрица помещалась на экран)
count_vectorizer = CountVectorizer(min_df=7, max_df=20)
document_term_matrix = count_vectorizer.fit_transform([c['text'] for c in chunks])

vocabulary = np.array(count_vectorizer.get_feature_names_out())
print(f'N = {N}, M = {M}, documents (chunks) = {len(chunks)}')
print('Matrix shape (documents x words):', document_term_matrix.shape)
print('\nVocabulary:\n', vocabulary)

chunk_names = ['Chunk-' + str(i) for i in range(len(text_chunks))]
print('\nDocument term matrix (words x chunks):')
formatted_text = '{:>12}' * (len(chunk_names) + 1)
print()
print(formatted_text.format('Word', *chunk_names))
print()
for word, item in zip(vocabulary, document_term_matrix.T):
    output = [word] + [str(freq) for freq in item.toarray()[0]]
    print(formatted_text.format(*output))
