import json
from transformers import pipeline
import evaluate
import os

# =========================
# LOAD DATASET
# =========================
with open("dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

texts = [item["text"] for item in data]
references = [item["summary"] for item in data]

# =========================
# LOAD ROUGE
# =========================
rouge = evaluate.load("rouge")

# =========================
# LOAD MODELS
# =========================
print("Loading models...")

t5 = pipeline("summarization", model="t5-small")
pegasus = pipeline("summarization", model="google/pegasus-xsum")
bart = pipeline("summarization", model="facebook/bart-large-cnn")

#CHANGE THIS PATH IF NEEDED
AGRIBERT_PATH = r"C:\Users\cool\OneDrive\Desktop\Comeback\Internship\2\agribert_model"

# Safe loading
if os.path.exists(AGRIBERT_PATH):
    agribert = pipeline("summarization", model=AGRIBERT_PATH)
    print("AgriBERT loaded successfully")
else:
    print("AgriBERT model not found, using T5 as fallback")
    agribert = pipeline("summarization", model="t5-small")

# =========================
# GENERATE SUMMARIES
# =========================
def generate_summaries(model, texts, prefix=""):
    outputs = []
    for text in texts:
        if prefix:
            text = prefix + text

        result = model(
            text,
            max_length=50,
            min_length=10,
            do_sample=False
        )

        outputs.append(result[0]["summary_text"])
    return outputs

print("Generating summaries...")

t5_summaries = generate_summaries(t5, texts, prefix="summarize: ")
pegasus_summaries = generate_summaries(pegasus, texts)
bart_summaries = generate_summaries(bart, texts)
agribert_summaries = generate_summaries(agribert, texts)

# =========================
# COMPUTE ROUGE
# =========================
def compute_rouge(preds, refs):
    return rouge.compute(predictions=preds, references=refs)

t5_score = compute_rouge(t5_summaries, references)
pegasus_score = compute_rouge(pegasus_summaries, references)
bart_score = compute_rouge(bart_summaries, references)
agribert_score = compute_rouge(agribert_summaries, references)

# =========================
# PRINT RESULTS
# =========================
def print_scores(name, score):
    print(f"\n{name} ROUGE Scores:")
    print(f"ROUGE-1: {score['rouge1']:.4f}")
    print(f"ROUGE-2: {score['rouge2']:.4f}")
    print(f"ROUGE-L: {score['rougeL']:.4f}")

print_scores("T5", t5_score)
print_scores("PEGASUS", pegasus_score)
print_scores("BART", bart_score)
print_scores("AgriBERT", agribert_score)

# =========================
# SAVE OUTPUTS
# =========================
results = {
    "T5": t5_summaries,
    "PEGASUS": pegasus_summaries,
    "BART": bart_summaries,
    "AgriBERT": agribert_summaries
}

with open("model_outputs.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("\nResults saved to model_outputs.json")

# =========================
# FIND BEST MODEL
# =========================
scores = {
    "T5": t5_score["rougeL"],
    "PEGASUS": pegasus_score["rougeL"],
    "BART": bart_score["rougeL"],
    "AgriBERT": agribert_score["rougeL"]
}

best_model = max(scores, key=scores.get)

print("\nBEST MODEL BASED ON ROUGE-L:")
print(f"{best_model} with score {scores[best_model]:.4f}")