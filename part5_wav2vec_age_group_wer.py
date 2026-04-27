"""
ECE 214B Mini Project 1 – Task 5: Age Group WER Analysis (Wav2Vec2)
====================================================================
Loads Wav2Vec-base checkpoint (step 1500 from wav2vec_1e-5_batch32_acc2/)
and evaluates WER per age group using the same method as the original
notebook (sample-by-sample, with attention_mask, no batching).

Age group → grade mapping (from project PDF Task 5):
    Age 4-6   →  Grade K-1   →  OGI path dir 00, 01
    Age 7-9   →  Grade 2-4   →  OGI path dir 02, 03, 04
    Age 10-14 →  Grade 5-10  →  OGI path dir 05-10

Output:  wav2vec2_age_group_wer.png
"""

import warnings
warnings.filterwarnings("ignore")

SEED = 42
import os, random, re
import numpy as np
import torch
from transformers import set_seed

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED)

import evaluate
import matplotlib.pyplot as plt

from datasets import Dataset, Audio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

# ═════════════════════════════════════════════════════════════════════════════
# 1.  CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

CHECKPOINT_PATH = "./wav2vec2_1e-5_batch32_acc2/checkpoint-1500"
BASE_MODEL      = "facebook/wav2vec2-base-960h"

AGE_GROUPS = {
    "4-6 yrs\n(Grades K-1)":    ["00", "01"],
    "7-9 yrs\n(Grades 2-4)":    ["02", "03", "04"],
    "10-14 yrs\n(Grades 5-10)": ["05", "06", "07", "08", "09", "10"],
}

TEST_SCP  = "data/test/wav.scp"
TEST_TEXT = "data/test/text"

# ═════════════════════════════════════════════════════════════════════════════
# 2.  DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def load_scp(scp_path):
    items = {}
    with open(scp_path) as f:
        for line in f:
            parts = line.strip().split()
            items[parts[0]] = parts[-1].replace("./", "OGI_Kids/")
    return items

def load_text(text_path):
    items = {}
    with open(text_path) as f:
        for line in f:
            parts = line.strip().split()
            items[parts[0]] = " ".join(parts[1:])
    return items

def grade_from_path(audio_path: str) -> str:
    segs = audio_path.replace("OGI_Kids/", "").split("/")
    return segs[2] if len(segs) >= 3 else "??"

def build_dataset(utt_ids, audio_dict, label_dict) -> Dataset:
    paired = {"utt_id": [], "audio": [], "sentence": []}
    for utt in utt_ids:
        paired["utt_id"].append(utt)
        paired["audio"].append(audio_dict[utt])
        paired["sentence"].append(label_dict[utt])
    return Dataset.from_dict(paired).cast_column("audio", Audio())


print("Loading test set …")
audio_dict = load_scp(TEST_SCP)
label_dict = load_text(TEST_TEXT)
all_utts   = list(audio_dict.keys())
print(f"  {len(all_utts)} test utterances.")

utt_to_group = {}
for utt, path in audio_dict.items():
    grade = grade_from_path(path)
    for group_name, grades in AGE_GROUPS.items():
        if grade in grades:
            utt_to_group[utt] = group_name
            break

print("\nTest set distribution by age group:")
for group_name, grades in AGE_GROUPS.items():
    count = sum(1 for u in all_utts if utt_to_group.get(u) == group_name)
    print(f"  {group_name.replace(chr(10),' ')}: {count} samples")

# ═════════════════════════════════════════════════════════════════════════════
# 3.  MODEL & PROCESSOR
# ═════════════════════════════════════════════════════════════════════════════

print(f"\nLoading model from {CHECKPOINT_PATH} …")
try:
    processor = Wav2Vec2Processor.from_pretrained(CHECKPOINT_PATH)
except Exception:
    print("  Processor not in checkpoint, loading from base model …")
    processor = Wav2Vec2Processor.from_pretrained(BASE_MODEL)

model  = Wav2Vec2ForCTC.from_pretrained(CHECKPOINT_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
print(f"  Model on {device}.")

# ═════════════════════════════════════════════════════════════════════════════
# 4.  TEXT NORMALIZATION
# ═════════════════════════════════════════════════════════════════════════════

def normalize_w2v_text(text: str) -> str:
    """Exact normalization from the original notebook."""
    text = text.upper()
    text = re.sub(r"[^A-Z' ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

wer_metric = evaluate.load("wer")

# ═════════════════════════════════════════════════════════════════════════════
# 5.  SAMPLE-BY-SAMPLE EVALUATION  (exact match to original notebook)
# ═════════════════════════════════════════════════════════════════════════════

def compute_wer_for_group(utt_ids) -> float:
    """
    Exact replica of the original notebook evaluation loop:
      - One raw audio sample at a time (no batching)
      - processor(..., return_tensors='pt', padding=True)
      - attention_mask passed to model
      - normalize both pred and reference
      - collect ALL references (no empty-string filtering)
    """
    references     = []
    transcriptions = []

    # Load all audio at once via HuggingFace Audio column (handles resampling)
    raw_ds = build_dataset(utt_ids, audio_dict, label_dict)

    for num_utt in range(len(raw_ds)):
        sample = raw_ds[num_utt]
        audio  = sample["audio"]

        inputs = processor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt",
            padding=True,
        )

        input_values   = inputs.input_values.to(device)
        attention_mask = (
            inputs.attention_mask.to(device)
            if "attention_mask" in inputs else None
        )

        with torch.no_grad():
            logits = model(input_values, attention_mask=attention_mask).logits

        pred_ids   = torch.argmax(logits, dim=-1)
        prediction = processor.batch_decode(pred_ids)[0]

        reference  = normalize_w2v_text(sample["sentence"])
        prediction = normalize_w2v_text(prediction)

        references.append(reference)
        transcriptions.append(prediction)

        if (num_utt + 1) % 200 == 0:
            print(f"  Processed {num_utt + 1} / {len(utt_ids)}", flush=True)

    return wer_metric.compute(references=references, predictions=transcriptions)

# ═════════════════════════════════════════════════════════════════════════════
# 6.  EVALUATE EACH AGE GROUP
# ═════════════════════════════════════════════════════════════════════════════

results = {}

for group_name, grades in AGE_GROUPS.items():
    group_utts = [u for u in all_utts if utt_to_group.get(u) == group_name]
    label_name = group_name.replace("\n", " ")
    print(f"\n{'='*60}")
    print(f"Evaluating: {label_name}  ({len(group_utts)} samples)")

    wer = compute_wer_for_group(group_utts)
    results[group_name] = wer
    print(f"  --> WER: {wer:.4f}  ({wer*100:.2f}%)")

# ═════════════════════════════════════════════════════════════════════════════
# 7.  OVERALL WER
# ═════════════════════════════════════════════════════════════════════════════

print("\nComputing overall test WER (all 2000 samples) …")
overall_wer = compute_wer_for_group(all_utts)

# ═════════════════════════════════════════════════════════════════════════════
# 8.  SUMMARY TABLE
# ═════════════════════════════════════════════════════════════════════════════

print("\n" + "="*55)
print(f"{'Age Group':<30}  {'WER':>8}  {'WER%':>8}")
print("-"*55)
for group_name, wer in results.items():
    label = group_name.replace("\n", " ")
    print(f"{label:<30}  {wer:>8.4f}  {wer*100:>7.2f}%")
print("-"*55)
print(f"{'Overall (all ages)':<30}  {overall_wer:>8.4f}  {overall_wer*100:>7.2f}%")
print("="*55)

# ═════════════════════════════════════════════════════════════════════════════
# 9.  BAR CHART
# ═════════════════════════════════════════════════════════════════════════════

GROUP_COLORS = ["#5C85D6", "#4DB8A4", "#E07850"]
labels       = list(results.keys())
wer_vals     = [results[g] * 100 for g in labels]
tick_labels  = labels  # keep newlines for two-line x-tick labels

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(range(len(labels)), wer_vals, width=0.5,
              color=GROUP_COLORS, edgecolor="white", linewidth=1.2)

for bar, val in zip(bars, wer_vals):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{val:.1f}%",
        ha="center", va="bottom", fontsize=11, fontweight="bold",
    )

ax.axhline(overall_wer * 100, color="#888888", linestyle="--", linewidth=1.5,
           label=f"Overall WER: {overall_wer*100:.1f}%")

ax.set_xticks(range(len(labels)))
ax.set_xticklabels(tick_labels, fontsize=10)
ax.set_ylabel("Word Error Rate (%)", fontsize=12)
ax.set_title(
    "Wav2Vec-base (Step 1500)  -  WER by Age Group\n"
    "OGI Kids Test Set  |  lr=1e-5, bs=32, acc=2",
    fontsize=13,
)
ax.set_ylim(0, max(wer_vals) * 1.20)
ax.legend(fontsize=10)
ax.yaxis.grid(True, linestyle="--", alpha=0.5)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig("wav2vec2_age_group_wer.png", dpi=150)
plt.show()
print("\nSaved wav2vec2_age_group_wer.png")
