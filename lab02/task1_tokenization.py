import common  # noqa: F401
from nltk.tokenize import sent_tokenize, word_tokenize, WordPunctTokenizer

# 1.2 Входной текст
input_text = ("Dr. Smith didn't expect the U.S. results so soon! The e-mail arrived at 9:30 a.m., "
              "and it cost only $3.50 to send. Isn't NLP amazing? Let's tokenize it.")
print("Input text:\n", input_text)

# 1.3.1 Токенизатор предложений
print("\nSentence tokenizer:")
for i, s in enumerate(sent_tokenize(input_text), 1):
    print(f"  {i}. {s}")

# 1.3.2 Токенизатор слов
print("\nWord tokenizer:")
print(word_tokenize(input_text))

# 1.3.3 Токенизатор пунктуации и слов
print("\nWord punct tokenizer:")
print(WordPunctTokenizer().tokenize(input_text))
