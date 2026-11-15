import common  # noqa: F401
from sklearn.datasets import fetch_20newsgroups
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import CountVectorizer

# 6.2 Пять категорий (ключи — имена категорий в scikit-learn)
category_map = {'misc.forsale': 'Sales', 'rec.motorcycles': 'Motorcycles',
                'rec.sport.baseball': 'Baseball', 'sci.crypt': 'Cryptography',
                'sci.space': 'Space'}

# 6.3 Тренировочный набор документов
training_data = fetch_20newsgroups(subset='train', categories=category_map.keys(),
                                   shuffle=True, random_state=5, data_home='sklearn_data')
print('Categories:', list(category_map.values()))
print('Training documents:', len(training_data.data))

# 6.4 Счетчик слов
count_vectorizer = CountVectorizer()
train_tc = count_vectorizer.fit_transform(training_data.data)
print('Dimensions of training data:', train_tc.shape)

# 6.5 Преобразователь TF-IDF
tfidf = TfidfTransformer()
train_tfidf = tfidf.fit_transform(train_tc)

# 6.6 Тестовые предложения (составлены вручную)
input_data = [
    'You need to be careful with cars when you are driving on slippery roads',
    'A lot of devices can be operated wirelessly',
    'Players need to be careful when they are close to goal posts',
    'Political debates help us understand the perspectives of both sides',
    'The astronauts saw the Moon and distant planets through the telescope',
    'I am selling my used laptop, the price is negotiable',
    'The new cipher uses a public key to encrypt the message',
]

# 6.7 Мультиномиальный байесовский классификатор
classifier = MultinomialNB().fit(train_tfidf, training_data.target)

# 6.8 Тестовые данные преобразуются ТЕМ ЖЕ векторизатором и TF-IDF (transform, а не fit_transform),
# иначе словарь тестовых данных не совпадет со словарем обучения
input_tc = count_vectorizer.transform(input_data)
input_tfidf = tfidf.transform(input_tc)

# 6.9 Предсказания
predictions = classifier.predict(input_tfidf)
proba = classifier.predict_proba(input_tfidf)
print()
for sent, category, p in zip(input_data, predictions, proba):
    print('Input:', sent)
    print(f'Predicted category: {category_map[training_data.target_names[category]]} (p = {p.max():.2f})\n')
