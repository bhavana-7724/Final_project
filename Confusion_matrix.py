from transformers import pipeline
from rouge_score import rouge_scorer
import re

print("Loading models...")

t5 = pipeline("summarization", model="t5-small")
pegasus = pipeline("summarization", model="google/pegasus-xsum")

def load_dataset(filename):
    with open(filename, "r", encoding="utf-8") as f:
        data = f.read()

    # Split using headings like 1.1, 1.2, etc.
    sections = re.split(r"\n\s*\d+\.\d+.*\n", data)

    inputs = []
    for sec in sections:
        sec = sec.strip()
        if len(sec) > 100:  # ignore small junk
            inputs.append(sec)

    return inputs

inputs = load_dataset("1.txt")

if len(inputs) == 0:
    print("No data loaded. Check dataset format.")
    exit()

print(f"Loaded {len(inputs)} samples")

def generate_reference(text):
    return " ".join(text.split()[:40])  # first 40 words

references = [generate_reference(x) for x in inputs]

def summarize(model, text, max_chunk=400):
    words = text.split()

    chunks = []
    for i in range(0, len(words), max_chunk):
        chunk = " ".join(words[i:i + max_chunk])
        chunks.append(chunk)

    summaries = []
    for chunk in chunks:
        try:
            out = model(chunk, max_length=60, min_length=20, do_sample=False)
            summaries.append(out[0]['summary_text'])
        except Exception as e:
            print("Error in chunk:", e)

    return " ".join(summaries)

t5_outputs = []
pegasus_outputs = []

print("\n T5 OUTPUTS:\n")
for text in inputs[:5]:   # change limit if needed
    out = summarize(t5, text)
    t5_outputs.append(out)

    print("INPUT:", text[:120], "...")
    print("SUMMARY:", out)
    print("-" * 60)

print("\n PEGASUS OUTPUTS:\n")
for text in inputs[:5]:
    out = summarize(pegasus, text)
    pegasus_outputs.append(out)

    print("INPUT:", text[:120], "...")
    print("SUMMARY:", out)
    print("-" * 60)

scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)

def evaluate(outputs, refs):
    r1, rL = 0, 0
    count = len(outputs)

    for o, r in zip(outputs, refs):
        scores = scorer.score(r, o)
        r1 += scores['rouge1'].fmeasure
        rL += scores['rougeL'].fmeasure

    return r1 / count, rL / count

t5_r1, t5_rL = evaluate(t5_outputs, references[:len(t5_outputs)])
peg_r1, peg_rL = evaluate(pegasus_outputs, references[:len(pegasus_outputs)])

print("\nROUGE SCORES:")
print(f"T5     → ROUGE-1: {t5_r1:.4f}, ROUGE-L: {t5_rL:.4f}")
print(f"PEGASUS→ ROUGE-1: {peg_r1:.4f}, ROUGE-L: {peg_rL:.4f}")

print("\nFINAL RESULT:")
if t5_r1 > peg_r1:
    print("T5 performs better for this dataset")
else:
    print("PEGASUS performs better for this dataset")