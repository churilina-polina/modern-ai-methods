import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# Задание 10. Анализ тональности: дообучение DistilBERT на SST-2
**Задача:** бинарная классификация тональности (positive / negative) коротких отзывов о фильмах.
**Датасет:** Stanford Sentiment Treebank v2 (SST-2) из Hugging Face.
**Модель:** `distilbert-base-uncased`, дообучение (fine-tuning) всей сети с новой классификационной головой.""")

code("""import os, json, time, random
import numpy as np
import torch
import matplotlib.pyplot as plt
import certifi
os.environ.setdefault('SSL_CERT_FILE', certifi.where())
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, TrainingArguments, Trainer, set_seed)
from transformers.utils import logging as hf_logging
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

hf_logging.set_verbosity_error()
SEED = 42
set_seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
print('Device:', device, '| torch', torch.__version__)""")

md("""## 10.1–10.2. Датасет SST-2
Метки официальной тестовой части SST-2 скрыты (используются для лидерборда GLUE), поэтому:
* **train** — 20 000 случайных предложений из официального train;
* **validation** — ещё 2 000 предложений из train (не пересекаются с обучающими), для контроля во время обучения;
* **test** — официальная часть `validation` (872 размеченных предложения), модель ее не видит при обучении.""")

code("""raw = load_dataset('stanfordnlp/sst2')
print(raw)

shuffled = raw['train'].shuffle(seed=SEED)
train_ds = shuffled.select(range(20000))
val_ds   = shuffled.select(range(20000, 22000))
test_ds  = raw['validation']
label_names = ['negative', 'positive']

for name, ds in [('train', train_ds), ('validation', val_ds), ('test', test_ds)]:
    pos = sum(list(ds['label']))
    print(f'{name:10s}: {len(ds):5d} sentences, positive {pos} ({100*pos/len(ds):.1f}%), negative {len(ds)-pos}')

print('\\nExamples:')
for ex in train_ds.select(range(5)):
    print(f"  [{label_names[ex['label']]}] {ex['sentence']}")""")

md("""## 10.2. Предобработка: токенизатор AutoTokenizer
DistilBERT использует WordPiece-токенизатор: редкие слова разбиваются на части (`##`), в начало добавляется `[CLS]`, в конец `[SEP]`.""")

code("""MODEL_NAME = 'distilbert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

sample = "The plot was not bad at all, but the acting felt unconvincing."
enc = tokenizer(sample)
print('Text:     ', sample)
print('Tokens:   ', tokenizer.convert_ids_to_tokens(enc['input_ids']))
print('Input ids:', enc['input_ids'])

lengths = [len(x) for x in tokenizer(list(train_ds['sentence']))['input_ids']]
print(f'\\nToken length in train: mean {np.mean(lengths):.1f}, 95th percentile {np.percentile(lengths, 95):.0f}, max {max(lengths)}')

MAX_LEN = 64
def tokenize(batch):
    return tokenizer(batch['sentence'], truncation=True, max_length=MAX_LEN)

train_tok = train_ds.map(tokenize, batched=True)
val_tok   = val_ds.map(tokenize, batched=True)
test_tok  = test_ds.map(tokenize, batched=True)
collator = DataCollatorWithPadding(tokenizer)   # динамический паддинг до длины самого длинного в батче
print('Tokenized columns:', train_tok.column_names)""")

md("""## 10.3. Модель и дообучение
`AutoModelForSequenceClassification` берет предобученный DistilBERT (6 слоев трансформера, 66 млн параметров) и добавляет поверх `[CLS]`-представления новую классификационную голову (2 класса). Дообучаются **все** веса: lr = 2e-5, 2 эпохи, batch 32, AdamW с линейным затуханием lr и warmup.

Сначала для сравнения — точность **без дообучения** (голова случайная).""")

code("""def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {'accuracy': accuracy_score(labels, preds), 'f1': f1_score(labels, preds)}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2, id2label={0: 'negative', 1: 'positive'}, label2id={'negative': 0, 'positive': 1})
n_params = sum(p.numel() for p in model.parameters())
print(f'Parameters: {n_params/1e6:.1f} M')

args = TrainingArguments(
    output_dir='checkpoints', num_train_epochs=2, learning_rate=2e-5,
    per_device_train_batch_size=32, per_device_eval_batch_size=64,
    weight_decay=0.01, warmup_steps=75, lr_scheduler_type='linear',
    eval_strategy='epoch', save_strategy='no', logging_steps=50,
    report_to='none', seed=SEED, disable_tqdm=True)

trainer = Trainer(model=model, args=args, train_dataset=train_tok, eval_dataset=val_tok,
                  data_collator=collator, compute_metrics=compute_metrics)

before = trainer.evaluate(test_tok)
print(f"Before fine-tuning (test): accuracy = {before['eval_accuracy']:.4f}, F1 = {before['eval_f1']:.4f}")""")

code("""t0 = time.time()
train_result = trainer.train()
train_time = time.time() - t0
print(f'Training time: {train_time/60:.1f} min, steps: {train_result.global_step}')

print('\\nValidation after each epoch:')
val_log = [h for h in trainer.state.log_history if 'eval_accuracy' in h]
for h in val_log:
    print(f"  epoch {h['epoch']:.0f}: val loss {h['eval_loss']:.4f}, accuracy {h['eval_accuracy']:.4f}, F1 {h['eval_f1']:.4f}")""")

code("""# Кривая обучения
train_log = [h for h in trainer.state.log_history if 'loss' in h and 'eval_loss' not in h]
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot([h['epoch'] for h in train_log], [h['loss'] for h in train_log], label='train loss')
ax.plot([h['epoch'] for h in val_log], [h['eval_loss'] for h in val_log], 'o--', label='validation loss')
ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.set_title('DistilBERT fine-tuning on SST-2')
ax.grid(alpha=.3); ax.legend(); plt.tight_layout(); plt.show()""")

md("""## 10.4–10.5. Метрики на валидации и на тесте""")

code("""val_metrics = trainer.evaluate(val_tok)
pred = trainer.predict(test_tok)
y_true = pred.label_ids
y_pred = pred.predictions.argmax(-1)
test_acc, test_f1 = accuracy_score(y_true, y_pred), f1_score(y_true, y_pred)

print(f"Validation (2000): accuracy = {val_metrics['eval_accuracy']:.4f}, F1 = {val_metrics['eval_f1']:.4f}")
print(f'Test (872):        accuracy = {test_acc:.4f}, F1 = {test_f1:.4f}')
print(f"Before fine-tuning (test): accuracy = {before['eval_accuracy']:.4f}, F1 = {before['eval_f1']:.4f}")
print()
print(classification_report(y_true, y_pred, target_names=label_names, digits=4))""")

code("""cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(4.5, 4))
im = ax.imshow(cm, cmap='Blues')
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=14,
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax.set_xticks([0, 1], label_names); ax.set_yticks([0, 1], label_names)
ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title('Confusion matrix (test)')
plt.colorbar(im); plt.tight_layout(); plt.show()

print('Examples of errors:')
sentences = list(test_ds['sentence'])
errors = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]
for i in errors[:6]:
    print(f'  true {label_names[y_true[i]]:8s} pred {label_names[y_pred[i]]:8s} | {sentences[i]}')""")

md("""## 10.5–10.6. Инференс на произвольных текстах
Тексты составлены вручную и не входят в датасет. Среди них есть «сложные» случаи: отрицание, смешанная оценка, сарказм. Первый и последний — те же, что в задании 8, для сравнения с наивным Байесом.""")

code("""custom_texts = [
    'The costumes in this movie were great',
    'I think the story was terrible and the characters were very weak',
    'A wonderful, moving film with outstanding performances',
    'The acting was good, but the plot made no sense at all',
    'Oh great, another two hours of my life I will never get back',
    'I expected to hate it, but it turned out to be surprisingly charming',
    'Not the worst film I have seen this year',
    'The plot was not bad at all',
]

model.eval()
enc = tokenizer(custom_texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt').to(model.device)
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()

custom = []
for text, p in zip(custom_texts, probs):
    label = label_names[p.argmax()]
    custom.append({'text': text, 'label': label, 'p_pos': float(p[1])})
    print(f'{label:8s} (positive {p[1]:.3f} / negative {p[0]:.3f})  {text}')""")

code("""json.dump({'before': {'accuracy': before['eval_accuracy'], 'f1': before['eval_f1']},
           'val': {'accuracy': val_metrics['eval_accuracy'], 'f1': val_metrics['eval_f1']},
           'test': {'accuracy': test_acc, 'f1': test_f1},
           'val_per_epoch': [{'epoch': h['epoch'], 'loss': h['eval_loss'], 'accuracy': h['eval_accuracy'], 'f1': h['eval_f1']} for h in val_log],
           'train_time_min': train_time / 60, 'n_params_m': n_params / 1e6,
           'cm': cm.tolist(), 'n_errors': len(errors), 'custom': custom,
           'report': classification_report(y_true, y_pred, target_names=label_names, output_dict=True)},
          open('results.json', 'w'), indent=2, ensure_ascii=False)
print('saved results.json')""")

nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'task10_sentiment_bert.ipynb')
print('ok')
