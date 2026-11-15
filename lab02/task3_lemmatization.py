import common  # noqa: F401
from nltk.stem import WordNetLemmatizer

# 3.2 Тот же набор слов, что и в задании 2
input_words = ['writing', 'calves', 'be', 'branded', 'horse', 'randomize',
               'possibly', 'provision', 'hospital', 'kept', 'scratchy', 'code',
               'singing', 'studies', 'happiness', 'generously']

lemmatizer = WordNetLemmatizer()

# 3.3 Лемматизация в режимах «существительное» и «глагол»
names = ['INPUT WORD', 'NOUN LEMMATIZER', 'VERB LEMMATIZER']
fmt = '{:>18}' * len(names)
print(fmt.format(*names))
print('=' * 18 * len(names))
for word in input_words:
    print(fmt.format(word, lemmatizer.lemmatize(word, pos='n'), lemmatizer.lemmatize(word, pos='v')))
