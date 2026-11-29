# Лабораторная работа 3: разработка генеративной модели

Дисциплина «Современные методы искусственного интеллекта», Университет ИТМО.
Выполнила: Чурилина Полина Олеговна, группа K3320.

Decoder-only Transformer (GPT), написанный с нуля на PyTorch и обученный на подвыборке
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Для сравнения дообучена distilgpt2.

## Структура

| Файл | Задание |
|---|---|
| `task1_dataset.py` | 1. Загрузка TinyStories, очистка, удаление дубликатов и утечки, train/val |
| `task2_tokenizer.py` | 2. Byte-level BPE-токенизатор (4096 токенов), окна по 256 токенов |
| `model.py`, `task3_model.py` | 3. Архитектура GPT: маскированное многоголовое внимание, Pre-LN, weight tying |
| `task4_train.py` | 4. Обучение: AdamW, разогрев + косинус, dropout, weight decay, bf16 |
| `task5_visualize.py` | 5. Кривые потерь и перплексии, генерация на разных эпохах |
| `task6_generation.py`, `metrics.py` | 6. Перплексия, distinct-n, повторы, копирование; стратегии декодирования |
| `task7_problems.py` | 7. Эксперименты: большой lr, отсутствие маски, переобучение |
| `task8_transfer.py`, `task8_plot.py` | 8. Transfer Learning: дообучение distilgpt2 и сравнение |
| `attention_map.py`, `draw_architecture.py` | Карты внимания и схема архитектуры |
| `common.py` | Пути, сид, выбор устройства |
| `results/` | Логи, метрики (JSON) и графики |
| `report/make_report.py` | Генерация отчета |

## Результаты

| Модель | Параметров | Перплексия на слово (val) | Бит на символ |
|---|---|---|---|
| GPT с нуля, 8 эпох | 12.3 млн | 10.09 | 0.653 |
| distilgpt2 без дообучения | 81.9 млн | 48.71 | 1.097 |
| distilgpt2 + 1 эпоха дообучения | 81.9 млн | 11.50 | 0.690 |

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python task1_dataset.py
python task2_tokenizer.py
python task3_model.py
python task4_train.py --run main      # около 1.5 ч на Apple M5
python task5_visualize.py
python task6_generation.py
python task7_problems.py
python task8_transfer.py              # около 2 ч
python task8_plot.py
```
