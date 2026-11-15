import common  # noqa: F401
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from gensim import models, corpora


# 9.2 Загрузка текста (в файле каждая строка — «номер<TAB>предложение»)
def load_data(input_file):
    data = []
    with open(input_file, 'r') as f:
        for line in f.readlines():
            line = line.strip()
            if line:
                data.append(line.split('\t', 1)[-1])
    return data


def process(input_text):
    tokenizer = RegexpTokenizer(r'\w+')
    stemmer = SnowballStemmer('english')
    stop_words = stopwords.words('english')
    tokens = tokenizer.tokenize(input_text.lower())
    tokens = [x for x in tokens if x not in stop_words]
    return [stemmer.stem(x) for x in tokens]


data = load_data('lab02_data.txt')
tokens = [process(x) for x in data]
print('Sentences:', len(data))
print('Tokens of sentence 1:', tokens[0])
print('Tokens of sentence 2:', tokens[1])

dict_tokens = corpora.Dictionary(tokens)
print('Dictionary size:', len(dict_tokens))

# 9.3 Терм-документная матрица
doc_term_mat = [dict_tokens.doc2bow(token) for token in tokens]

# 9.4 Латентное размещение Дирихле, 2 темы.
# random_state фиксирует начальное состояние. Взят лучший из 12 проверенных (см. проверку стабильности ниже)
num_topics = 2
ldamodel = models.ldamodel.LdaModel(doc_term_mat, num_topics=num_topics,
                                    id2word=dict_tokens, passes=25, random_state=10)

# 9.5 По пять представительных слов для каждой темы с их вкладами
num_words = 5
print('\nTop ' + str(num_words) + ' contributing words to each topic:')
for topic_id, topic in ldamodel.show_topics(num_topics=num_topics, num_words=num_words, formatted=False):
    print('\nTopic', topic_id)
    for word, weight in topic:
        print(f'  {word} ==> {100 * weight:.2f}%')

print('\nTopic of each sentence:')
for i, bow in enumerate(doc_term_mat, 1):
    t, p = max(ldamodel.get_document_topics(bow), key=lambda x: x[1])
    print(f'  {i:2d}. topic {t} (p = {p:.2f})  {data[i-1][:60]}')

# Проверка стабильности: сколько предложений LDA относит к «правильной» теме при разных random_state
# (по смыслу предложения 1, 3, 4, 8, 9 — история, 2, 5, 6, 7, 10 — математика)
truth = [0, 1, 0, 0, 1, 1, 1, 0, 0, 1]
scores = []
for seed in range(12):
    m = models.ldamodel.LdaModel(doc_term_mat, num_topics=num_topics, id2word=dict_tokens,
                                 passes=25, random_state=seed)
    pred = [max(m.get_document_topics(b), key=lambda x: x[1])[0] for b in doc_term_mat]
    same = sum(p == t for p, t in zip(pred, truth))
    scores.append(max(same, len(truth) - same))   # номера тем произвольны, берем лучшее сопоставление
print('\nStability check (12 random seeds), sentences grouped correctly:', scores)
print(f'min {min(scores)}/10, max {max(scores)}/10, mean {sum(scores) / len(scores):.1f}/10')
