# Sentiment Analysis с BERT

## Описание

Проект по анализу тональности текстов с использованием трансформеров. В проекте есть baseline-модель на `TF-IDF + LogisticRegression`, fine-tuned модель на `DistilBERT`, сравнение метрик, confusion matrix, анализ ошибок и Gradio demo.

## Структура проекта

```text
data/dataset.csv                    # датасет review/sentiment
fine_tuned_model/                   # сохранённая fine-tuned модель
results/baseline_results.txt        # результаты baseline
results/fine_tuned_results.txt      # результаты fine-tuned модели
results/comparison_results.txt      # сравнение моделей
results/confusion_matrix_finetuned.png
results/error_analysis.txt          # анализ ошибок
src/app.py                          # оценка готовой модели, baseline, анализ ошибок
app.py                              # Gradio demo
requirements.txt
README.md
```

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Оценка готовой модели и анализ ошибок

```bash
python3 src/app.py
```

Команда использует готовые веса из `fine_tuned_model/` и не запускает fine-tuning заново. После запуска создаются/обновляются:

- `fine_tuned_model/` — сохранённая модель и tokenizer;
- `results/fine_tuned_results.txt` — отчёт fine-tuned модели;
- `results/comparison_results.txt` — сравнение fine-tuned и baseline;
- `results/confusion_matrix_finetuned.png` — confusion matrix;
- `results/error_analysis.txt` — False Positive / False Negative анализ.

## Запуск Gradio demo

```bash
python3 app.py
```

Откройте в браузере:

```text
http://127.0.0.1:7860
```

## Использование модели в коде

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained('./fine_tuned_model')
tokenizer = AutoTokenizer.from_pretrained('./fine_tuned_model')

text = "This movie was great!"
inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128)

with torch.no_grad():
    outputs = model(**inputs)

pred = torch.argmax(outputs.logits, dim=1).item()
label_map = {0: 'Negative', 1: 'Positive'}
print(label_map[pred])
```

## Результаты

Итоговые значения метрик сохраняются в:

```text
results/comparison_results.txt
```

Формат файла:

```text
=== Fine-tuned Model ===
F1 (macro): X.XXXX
Accuracy: X.XXXX

=== Baseline Model ===
F1 (macro): X.XXXX
Accuracy: X.XXXX

Улучшение F1: XX.XX%
```

## Анализ ошибок

Файл:

```text
results/error_analysis.txt
```

Содержит:

- общее количество ошибок;
- количество False Positives;
- количество False Negatives;
- примеры ошибочных текстов;
- среднюю длину ошибочных текстов;
- наблюдения для дальнейшего анализа.

## Требования

- Python 3.8+
- `torch`
- `transformers`
- `scikit-learn`
- `pandas`
- `matplotlib`
- `seaborn`
- `gradio`

## Чекпоинт День 7

- [x] `results/error_analysis.txt` с анализом ошибок
- [x] Gradio demo-приложение
- [x] `README.md` с документацией
- [x] полный проект с baseline, fine-tuned моделью, сравнением метрик и анализом ошибок
