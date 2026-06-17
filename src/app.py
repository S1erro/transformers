from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report, accuracy_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

# Имя модели для английского
MODEL_NAME = "distilbert-base-uncased"
RESULTS_DIR = Path("./results")
FINE_TUNED_MODEL_DIR = Path("./fine_tuned_model")

def tokenize_texts(texts, tokenizer, max_length=128):
    return tokenizer(
        texts,
        max_length=max_length,
        truncation=True, # Truncate to a maximum length specified with the argument max_length
        padding=True, # Pad to the longest sequence in the batch
        return_tensors='pt' # will return tensors instead of list of python integers ('pt' = PyTorch torch.Tensor)
    )

def get_cls_embeddings(texts, tokenizer, model, batch_size=32):
    all_embedings = []

    for i in range(0, len(texts), batch_size):

        batch = texts[i:i+batch_size]
        tokens = tokenize_texts(batch, tokenizer)

        with torch.no_grad():
            outputs = model(**tokens, output_attentions=True) 

        cls_emb = outputs.last_hidden_state[:, 0, :]
        all_embedings.append(cls_emb.cpu().numpy())

    return np.vstack(all_embedings)

def similarity(text1, text2, tokenizer, model):

    text1_emb = get_cls_embeddings(text1, tokenizer, model)
    text2_emb = get_cls_embeddings(text2, tokenizer, model)

    return cosine_similarity(text1_emb, text2_emb)

def visualize_attention(tokens, attention, tokenizer, layer=0, head=0):
    
    attn = attention[layer][0, head]  # [seq_len, seq_len]

    token_list = tokenizer.convert_ids_to_tokens(tokens['input_ids'][0])

    # Рисуем heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        attn.cpu().numpy(),
        xticklabels=token_list,
        yticklabels=token_list,
        cmap='viridis',
        cbar=True
    )
    plt.title(f'Attention - Layer {layer}, Head {head}')
    plt.xlabel('Keys')
    plt.ylabel('Queries')
    plt.tight_layout()
    plt.savefig(f'attention_layer{layer}_head{head}.png')
    plt.show()

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0

    for batch in dataloader:
        optimizer.zero_grad()

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

def evaluate(model, dataloader, device):
    model.eval()
    predictions = []
    true_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            preds = torch.argmax(outputs.logits, dim=1)

            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions, average='macro')

    return accuracy, f1, true_labels, predictions


def predict_fine_tuned(texts, model, tokenizer, device, batch_size=16, max_length=128):
    """Return label predictions for texts using a fine-tuned transformers model."""
    model.eval()
    predictions = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        tokens = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}

        with torch.no_grad():
            outputs = model(**tokens)

        batch_predictions = torch.argmax(outputs.logits, dim=1)
        predictions.extend(batch_predictions.cpu().numpy().tolist())

    return predictions


def train_baseline(train_texts, train_labels):
    """Train a TF-IDF + LogisticRegression baseline model."""
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    x_train = vectorizer.fit_transform(train_texts)

    baseline_model = LogisticRegression(max_iter=1000, n_jobs=-1)
    baseline_model.fit(x_train, train_labels)

    return baseline_model, vectorizer


def predict_baseline(texts, baseline_model, baseline_vectorizer):
    """Return label predictions for texts using the baseline model."""
    x = baseline_vectorizer.transform(texts)
    return baseline_model.predict(x).tolist()


def save_confusion_matrix(true_labels, predicted_labels, output_path, title, class_names=None):
    """Build and save a confusion matrix heatmap."""
    cm = confusion_matrix(true_labels, predicted_labels)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_comparison_results(
    output_path,
    fine_tuned_report,
    f1_ft,
    acc_ft,
    baseline_report=None,
    f1_base=None,
    acc_base=None
):
    """Save fine-tuned and baseline metrics comparison to a txt file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('=== Сравнение моделей ===\n\n')

        f.write('=== Fine-tuned Model ===\n')
        f.write(fine_tuned_report)
        f.write('\n')
        f.write(f'F1 (macro): {f1_ft:.4f}\n')
        f.write(f'Accuracy: {acc_ft:.4f}\n')

        if baseline_report is not None and f1_base is not None and acc_base is not None:
            f.write('\n=== Baseline Model ===\n')
            f.write(baseline_report)
            f.write('\n')
            f.write(f'F1 (macro): {f1_base:.4f}\n')
            f.write(f'Accuracy: {acc_base:.4f}\n')

            if f1_base != 0:
                improvement = (f1_ft - f1_base) / f1_base * 100
                f.write(f'\nУлучшение F1: {improvement:.2f}%\n')
            else:
                f.write('\nУлучшение F1: невозможно посчитать, baseline F1 = 0\n')


def analyze_errors(texts, true_labels, predicted_labels, output_path, label_names=None):
    """Analyze false positives/false negatives and save examples to a txt file."""
    df_test = pd.DataFrame({
        'text': texts,
        'true_label': true_labels,
        'pred_label': predicted_labels
    })

    errors = df_test[df_test['true_label'] != df_test['pred_label']].copy()
    fp = errors[(errors['pred_label'] == 1) & (errors['true_label'] == 0)]
    fn = errors[(errors['pred_label'] == 0) & (errors['true_label'] == 1)]

    df_test['text_length'] = df_test['text'].astype(str).str.len()
    errors['text_length'] = errors['text'].astype(str).str.len()

    avg_error_len = errors['text_length'].mean() if len(errors) else 0
    avg_all_len = df_test['text_length'].mean()

    print(f'Всего ошибок: {len(errors)}')
    print(f'False Positives: {len(fp)}')
    print(f'False Negatives: {len(fn)}')

    print("\n=== FALSE POSITIVES (сказали positive, а было negative) ===")
    for _, row in fp.head(5).iterrows():
        print(f'\nТекст: {row["text"][:100]}...')
        print(f'Истинный класс: {row["true_label"]}, Предсказан: {row["pred_label"]}')

    print("\n=== FALSE NEGATIVES (сказали negative, а было positive) ===")
    for _, row in fn.head(5).iterrows():
        print(f'\nТекст: {row["text"][:100]}...')
        print(f'Истинный класс: {row["true_label"]}, Предсказан: {row["pred_label"]}')

    print(f'\nСредняя длина ошибочных текстов: {avg_error_len:.0f}')
    print(f'Средняя длина всех текстов: {avg_all_len:.0f}')

    def label_to_name(label):
        if label_names is None:
            return str(label)
        return label_names.get(label, str(label))

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('=== АНАЛИЗ ОШИБОК ===\n\n')
        f.write(f'Всего примеров: {len(df_test)}\n')
        f.write(f'Всего ошибок: {len(errors)}\n')
        f.write(f'False Positives: {len(fp)}\n')
        f.write(f'False Negatives: {len(fn)}\n')
        f.write(f'Средняя длина ошибочных текстов: {avg_error_len:.0f}\n')
        f.write(f'Средняя длина всех текстов: {avg_all_len:.0f}\n\n')

        f.write('=== ПРИМЕРЫ FALSE POSITIVES ===\n')
        for _, row in fp.head(5).iterrows():
            f.write(f'\nТекст: {row["text"]}\n')
            f.write(
                f'Истинный: {label_to_name(row["true_label"])}, '
                f'Предсказан: {label_to_name(row["pred_label"])}\n'
            )

        f.write('\n\n=== ПРИМЕРЫ FALSE NEGATIVES ===\n')
        for _, row in fn.head(5).iterrows():
            f.write(f'\nТекст: {row["text"]}\n')
            f.write(
                f'Истинный: {label_to_name(row["true_label"])}, '
                f'Предсказан: {label_to_name(row["pred_label"])}\n'
            )

        f.write('\n\n=== НАБЛЮДЕНИЯ ===\n')
        f.write('1. Проверьте, чаще ли модель ошибается на длинных или коротких текстах.\n')
        f.write('2. Обратите внимание на тексты с сарказмом, смешанной тональностью и отрицаниями.\n')
        f.write('3. False Positive означает, что модель увидела positive-сигналы в negative-тексте.\n')
        f.write('4. False Negative означает, что модель пропустила positive-сигналы.\n')

    return errors, fp, fn

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }



if __name__ == "__main__":
    RESULTS_DIR.mkdir(exist_ok=True)

    if not FINE_TUNED_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Готовая модель не найдена в {FINE_TUNED_MODEL_DIR}. "
            "Сначала обучите модель или поместите сохранённые веса в эту папку."
        )

    df = pd.read_csv('./data/dataset.csv')
    df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
    df = df.dropna(subset=['review', 'sentiment']).copy()

    texts = df['review'].astype(str).tolist()
    labels = df['sentiment'].astype(int).tolist()
    class_names = ['negative', 'positive']
    label_names = {0: 'negative', 1: 'positive'}

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # День 7: используем уже готовую fine-tuned модель, не запускаем обучение заново.
    tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(FINE_TUNED_MODEL_DIR)
    model.to(device)
    model.eval()

    y_pred_ft = predict_fine_tuned(val_texts, model, tokenizer, device)
    f1_ft = f1_score(val_labels, y_pred_ft, average='macro')
    acc_ft = accuracy_score(val_labels, y_pred_ft)
    report_ft = classification_report(val_labels, y_pred_ft, target_names=class_names)

    save_confusion_matrix(
        val_labels,
        y_pred_ft,
        RESULTS_DIR / 'confusion_matrix_finetuned.png',
        'Confusion Matrix - Fine-tuned Model',
        class_names=class_names
    )

    analyze_errors(
        val_texts,
        val_labels,
        y_pred_ft,
        RESULTS_DIR / 'error_analysis.txt',
        label_names=label_names
    )

    with open(RESULTS_DIR / 'fine_tuned_results.txt', 'w', encoding='utf-8') as f:
        f.write('=== Fine-tuned Model ===\n')
        f.write(report_ft)
        f.write('\n')
        f.write(f'Final Validation F1: {f1_ft:.4f}\n')
        f.write(f'Final Validation Accuracy: {acc_ft:.4f}\n')

    print("=== Fine-tuned Model ===")
    print(report_ft)

    baseline_model, baseline_vectorizer = train_baseline(train_texts, train_labels)
    y_pred_base = predict_baseline(val_texts, baseline_model, baseline_vectorizer)
    f1_base = f1_score(val_labels, y_pred_base, average='macro')
    acc_base = accuracy_score(val_labels, y_pred_base)
    report_base = classification_report(val_labels, y_pred_base, target_names=class_names)

    with open(RESULTS_DIR / 'baseline_results.txt', 'w', encoding='utf-8') as f:
        f.write('Classification report:\n')
        f.write(report_base)
        f.write('\n\n')
        f.write(f'F1 macro: {f1_base:.4f}\n')
        f.write(f'Accuracy: {acc_base:.4f}\n')

    print("\n=== Baseline Model ===")
    print(report_base)
    print('\n=== Сравнение ===')
    print(f'Fine-tuned F1: {f1_ft:.4f}, Accuracy: {acc_ft:.4f}')
    print(f'Baseline F1: {f1_base:.4f}, Accuracy: {acc_base:.4f}')
    if f1_base != 0:
        print(f'Улучшение F1: {(f1_ft - f1_base) / f1_base * 100:.2f}%')

    save_comparison_results(
        RESULTS_DIR / 'comparison_results.txt',
        report_ft,
        f1_ft,
        acc_ft,
        report_base,
        f1_base,
        acc_base
    )

