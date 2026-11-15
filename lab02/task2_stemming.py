import common  # noqa: F401
from nltk.stem.porter import PorterStemmer
from nltk.stem.lancaster import LancasterStemmer
from nltk.stem.snowball import SnowballStemmer

# 2.2 Набор входных слов
input_words = ['writing', 'calves', 'be', 'branded', 'horse', 'randomize',
               'possibly', 'provision', 'hospital', 'kept', 'scratchy', 'code',
               'singing', 'studies', 'happiness', 'generously']

# 2.3 Три стеммера
porter = PorterStemmer()
lancaster = LancasterStemmer()
snowball = SnowballStemmer('english')

names = ['INPUT WORD', 'PORTER', 'LANCASTER', 'SNOWBALL']
fmt = '{:>14}' * len(names)
print(fmt.format(*names))
print('=' * 14 * len(names))
for word in input_words:
    print(fmt.format(word, porter.stem(word), lancaster.stem(word), snowball.stem(word)))
