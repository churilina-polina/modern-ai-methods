# Лабораторная работа 2: решение задач NLP с помощью библиотеки Hugging Face

Дисциплина «Современные методы искусственного интеллекта», Университет ИТМО.
Выполнила: Чурилина Полина Олеговна, группа K3320.

## Структура

| Файл | Задание |
|---|---|
| `task1_tokenization.py` | 1. Токенизация: `sent_tokenize`, `word_tokenize`, `WordPunctTokenizer` |
| `task2_stemming.py` | 2. Стемминг: Porter, Lancaster, Snowball |
| `task3_lemmatization.py` | 3. Лемматизация WordNet (существительное / глагол) |
| `task4_chunking.py` | 4. Разбиение корпуса Brown на чанки |
| `task5_bag_of_words.py` | 5. Bag of Words: терм-документная матрица |
| `task6_category_predictor.py` | 6. Прогнозатор категорий: TF-IDF + MultinomialNB на 20 Newsgroups |
| `task7_gender_classifier.py` | 7. Определение пола по последним N буквам имени |
| `task8_sentiment.py` | 8. Сентимент-анализ отзывов о фильмах (movie_reviews) |
| `task9_topic_modeling.py` | 9. Тематическое моделирование LDA (gensim) |
| `task10/task10_sentiment_bert.ipynb` | 10. Дообучение DistilBERT на SST-2 (Hugging Face) |
| `text_chunker.py`, `common.py` | Вспомогательные модули |
| `lab02_data.txt` | Текст для задания 9 |

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p, download_dir='nltk_data') for p in ['punkt','punkt_tab','brown','names','movie_reviews','stopwords','wordnet','omw-1.4']]"

python task1_tokenization.py      # и т.д.
jupyter notebook task10/task10_sentiment_bert.ipynb
```
