from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = Path("./fine_tuned_model")
BASE_MODEL_NAME = "distilbert-base-uncased"
LABEL_MAP = {
    0: "Negative",
    1: "Positive",
}


def load_model():
    """Load the fine-tuned model if it exists, otherwise load the base model."""
    model_path = MODEL_DIR if MODEL_DIR.exists() else BASE_MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    return tokenizer, model


tokenizer, model_ft = load_model()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_ft.to(device)


def predict_sentiment(text):
    """Predict sentiment for a single text and format probabilities for Gradio."""
    if not text or not text.strip():
        return "Введите текст для анализа."

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model_ft(**inputs)

    probs = torch.nn.functional.softmax(outputs.logits, dim=1)[0]
    pred = torch.argmax(probs).item()

    result = f"Prediction: {LABEL_MAP.get(pred, str(pred))}\n\n"
    result += "Probabilities:\n"

    for i, prob in enumerate(probs):
        result += f"{LABEL_MAP.get(i, str(i))}: {prob.item() * 100:.2f}%\n"

    return result


demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(lines=3, placeholder="Введите текст для анализа..."),
    outputs=gr.Textbox(label="Результат"),
    title="Sentiment Analysis с BERT",
    description="Введите текст, и fine-tuned DistilBERT определит его тональность.",
    examples=[
        ["This movie was absolutely wonderful!"],
        ["I did not like this film at all."],
    ],
)


if __name__ == "__main__":
    demo.launch()