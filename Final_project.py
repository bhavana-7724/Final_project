import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import pipeline
import evaluate
import os
from sklearn.metrics import confusion_matrix, classification_report

# LOAD DATASET

with open("dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

texts = [item["text"] for item in data]
references = [item["summary"] for item in data]

# LOAD ROUGE

rouge = evaluate.load("rouge")

# LOAD MODELS

print("Loading models...")

t5 = pipeline("summarization", model="t5-small")
pegasus = pipeline("summarization", model="google/pegasus-xsum")
bart = pipeline("summarization", model="facebook/bart-large-cnn")

AGRIBERT_PATH = r"C:\Users\cool\OneDrive\Desktop\Comeback\Internship\2\agribert_model"

if os.path.exists(AGRIBERT_PATH):
    agribert = pipeline("summarization", model=AGRIBERT_PATH)
    print("AgriBERT loaded successfully")
else:
    print("AgriBERT model not found, using T5 as fallback")
    agribert = pipeline("summarization", model="t5-small")

# GENERATE SUMMARIES

def generate_summaries(model, texts, prefix=""):
    outputs = []
    for text in texts:
        if prefix:
            text = prefix + text
        result = model(text, max_length=50, min_length=10, do_sample=False, truncation=True)
        outputs.append(result[0]["summary_text"])
    return outputs

print("Generating summaries...")
t5_summaries      = generate_summaries(t5,      texts, prefix="summarize: ")
pegasus_summaries = generate_summaries(pegasus,  texts)
bart_summaries    = generate_summaries(bart,     texts)
agribert_summaries= generate_summaries(agribert, texts)

# PER-SAMPLE ROUGE-L SCORES

def per_sample_rougeL(predictions, references):
    scores = []
    for pred, ref in zip(predictions, references):
        score = rouge.compute(predictions=[pred], references=[ref])
        scores.append(score["rougeL"])
    return np.array(scores)

print("Computing per-sample ROUGE-L scores...")
t5_scores       = per_sample_rougeL(t5_summaries,       references)
pegasus_scores  = per_sample_rougeL(pegasus_summaries,  references)
bart_scores     = per_sample_rougeL(bart_summaries,     references)
agribert_scores = per_sample_rougeL(agribert_summaries, references)

# BEST MODEL PER SAMPLE

all_scores = np.stack([t5_scores, pegasus_scores, bart_scores, agribert_scores], axis=1)
# 0=T5, 1=PEGASUS, 2=BART, 3=AgriBERT
best_model_per_sample = np.argmax(all_scores, axis=1)

model_names  = ["T5", "PEGASUS", "BART", "AgriBERT"]
model_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

# BINARIZE: GOOD vs BAD

# Threshold: median ROUGE-L across all models and samples
threshold = np.median(all_scores)
print(f"\nROUGE-L threshold (median): {threshold:.4f}")

t5_labels       = (t5_scores       >= threshold).astype(int)
pegasus_labels  = (pegasus_scores  >= threshold).astype(int)
bart_labels     = (bart_labels_arr  := (bart_scores     >= threshold).astype(int))
agribert_labels = (agribert_scores >= threshold).astype(int)

# True labels: all 1s (references are always "good")
true_labels = np.ones(len(references), dtype=int)

model_labels = {
    "T5":       t5_labels,
    "PEGASUS":  pegasus_labels,
    "BART":     bart_labels_arr,
    "AgriBERT": agribert_labels,
}

# PLOT CONFUSION MATRICES

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Confusion Matrix — Each Model vs Reference Quality\n(1 = Good Summary  |  0 = Poor Summary)",
             fontsize=14, fontweight="bold", y=1.01)

for ax, (name, preds), color in zip(axes.flatten(), model_labels.items(), model_colors):
    cm = confusion_matrix(true_labels, preds)

    # Pad to 2x2 if all preds are same class
    if cm.shape != (2, 2):
        cm_full = np.zeros((2, 2), dtype=int)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                cm_full[i][j] = cm[i][j]
        cm = cm_full

    sns.heatmap(
        cm, annot=True, fmt="d", ax=ax,
        cmap=sns.light_palette(color, as_cmap=True),
        linewidths=0.5, linecolor="white",
        xticklabels=["Predicted Poor", "Predicted Good"],
        yticklabels=["Actual Poor",    "Actual Good"],
        cbar=False, annot_kws={"size": 13, "weight": "bold"}
    )

    acc    = np.trace(cm) / np.sum(cm)
    recall = cm[1, 1] / (cm[1, 1] + cm[1, 0]) if (cm[1, 1] + cm[1, 0]) > 0 else 0
    wins   = int(np.sum(best_model_per_sample == list(model_labels).index(name)))

    ax.set_title(
        f"{name}\nAccuracy: {acc:.1%}  |  Recall: {recall:.1%}  |  Best-on: {wins}/{len(texts)} samples",
        fontsize=11, fontweight="bold", pad=10
    )
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("True Label",      fontsize=10)

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()
print("Confusion matrices saved to confusion_matrices.png")

# BEST MODEL PER INPUT

print("BEST MODEL PER INPUT SAMPLE")

sample_results = []
for i, (text, ref) in enumerate(zip(texts, references)):
    best_idx   = best_model_per_sample[i]
    best_name  = model_names[best_idx]
    best_score = all_scores[i, best_idx]

    sample_results.append({
        "sample_index": i,
        "input_preview": text[:80] + "..." if len(text) > 80 else text,
        "best_model":    best_name,
        "rouge_l_score": round(float(best_score), 4),
        "all_scores": {
            "T5":       round(float(t5_scores[i]),       4),
            "PEGASUS":  round(float(pegasus_scores[i]),  4),
            "BART":     round(float(bart_scores[i]),     4),
            "AgriBERT": round(float(agribert_scores[i]), 4),
        }
    })
    print(f"Sample {i+1:>3}: Best → {best_name:<10} (ROUGE-L: {best_score:.4f}) | {text[:60]}...")

# OVERALL WINNER SUMMARY

win_counts = {name: int(np.sum(best_model_per_sample == i)) for i, name in enumerate(model_names)}
overall_best = max(win_counts, key=win_counts.get)

print("WIN COUNT (Best model per sample)")

for name, count in sorted(win_counts.items(), key=lambda x: -x[1]):
    bar = "█" * count + "░" * (len(texts) - count)
    print(f"{name:<10}: {count:>3} wins  [{bar}]")

print(f"\n OVERALL BEST MODEL: {overall_best} ({win_counts[overall_best]}/{len(texts)} samples)")

# SAVE FULL RESULTS

output = {
    "threshold_used": round(float(threshold), 4),
    "overall_best_model": overall_best,
    "win_counts": win_counts,
    "per_sample_results": sample_results
}

with open("confusion_results.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4)

print("\nDetailed results saved to confusion_results.json")