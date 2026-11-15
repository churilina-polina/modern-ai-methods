import common  # noqa: F401
import random
from nltk import NaiveBayesClassifier
from nltk.classify import accuracy as nltk_accuracy
from nltk.corpus import names


# 7.2 Последние N букв слова
def extract_features(word, N=2):
    last_n_letters = word[-N:]
    return {'feature': last_n_letters.lower()}


# 7.3 Обучающие данные
male_list = [(name, 'male') for name in names.words('male.txt')]
female_list = [(name, 'female') for name in names.words('female.txt')]
data = male_list + female_list

# 7.4 Seed и перемешивание
random.seed(5)
random.shuffle(data)

# 7.5 Имена для финального тестирования (составлены вручную)
input_names = ['Alexander', 'Danielle', 'David', 'Cheryl', 'Polina', 'Elena', 'Dmitry', 'Nikita', 'Sasha']

num_train = int(0.8 * len(data))
print(f'Names: {len(data)} (male {len(male_list)}, female {len(female_list)}), train {num_train}, test {len(data) - num_train}')

# 7.6 Варьируем N от 1 до 5
for i in range(1, 6):
    print('\nNumber of end letters:', i)
    features = [(extract_features(n, i), gender) for (n, gender) in data]
    train_data, test_data = features[:num_train], features[num_train:]
    classifier = NaiveBayesClassifier.train(train_data)
    accuracy = round(100 * nltk_accuracy(classifier, test_data), 2)
    print('Accuracy = ' + str(accuracy) + '%')
    print('  ' + '  '.join(f'{name} ==> {classifier.classify(extract_features(name, i))}' for name in input_names))
