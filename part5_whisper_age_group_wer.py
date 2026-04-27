"""
ECE 214B Mini Project 1 – Task 5: Age Group WER Analysis (Whisper)
===================================================================
Loads the best Whisper-base.en checkpoint (step 750 from whisper_best/)
and evaluates WER separately for each age group using the EXACT same method
as the original notebook (sample-by-sample, handling >30s segments).

Age group → grade mapping (from project PDF Task 5):
    Age 4-6   →  Grade K-1   →  OGI path dir 00, 01
    Age 7-9   →  Grade 2-4   →  OGI path dir 02, 03, 04
    Age 10-14 →  Grade 5-10  →  OGI path dir 05-10

Output:  whisper_age_group_wer.png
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
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# ═════════════════════════════════════════════════════════════════════════════
# 1.  CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

CHECKPOINT_PATH = "./whisper_best/checkpoint-750"

AGE_GROUPS = {
    "4-6 yrs\n(Grades K-1)":   ["00", "01"],
    "7-9 yrs\n(Grades 2-4)":   ["02", "03", "04"],
    "10-14 yrs\n(Grades 5-10)":["05", "06", "07", "08", "09", "10"],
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
processor = WhisperProcessor.from_pretrained("openai/whisper-base.en")
model     = WhisperForConditionalGeneration.from_pretrained(CHECKPOINT_PATH)
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
print(f"  Model on {device}.")

wer_metric = evaluate.load("wer")

# ═════════════════════════════════════════════════════════════════════════════
# 4.  SAMPLE-BY-SAMPLE EVALUATION  (exact match to original notebook)
# ═════════════════════════════════════════════════════════════════════════════

def compute_wer_for_group(utt_ids) -> float:
    """
    Exact replica of the original notebook evaluation loop for Whisper:
      - One raw audio sample at a time
      - Handles audio_duration > 30s with special generation flags
      - Normalizes both pred and reference using processor.tokenizer.normalize
    """
    references     = []
    transcriptions = []

    raw_ds = build_dataset(utt_ids, audio_dict, label_dict)

    for num_utt in range(len(raw_ds)):
        sample = raw_ds[num_utt]
        audio  = sample["audio"]
        audio_duration = len(audio["array"]) / audio["sampling_rate"]

        if audio_duration > 30:
            inputs = processor(
                audio["array"],
                return_tensors="pt",
                truncation=False,
                padding="longest",
                return_attention_mask=True,
                sampling_rate=audio["sampling_rate"],
            ).to(device)

            with torch.no_grad():
                # return_segments=True handles long audio
                gen_out = model.generate(**inputs, return_segments=True)
                segments = gen_out["segments"][0]

            sequence = []
            for seg in segments:
                sequence.append(processor.decode(seg["tokens"], skip_special_tokens=True))
            prediction = " ".join(sequence)
        else:
            inputs = processor(
                audio["array"],
                return_tensors="pt",
                sampling_rate=audio["sampling_rate"],
            ).to(device)
            
            with torch.no_grad():
                generated_ids = model.generate(inputs.input_features)
            
            prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # Use Whisper tokenizer's normalize
        reference = processor.tokenizer.normalize(sample["sentence"])
        prediction = processor.tokenizer.normalize(prediction)

        references.append(reference)
        transcriptions.append(prediction)

        if (num_utt + 1) % 200 == 0:
            print(f"  Processed {num_utt + 1} / {len(utt_ids)}", flush=True)

    return wer_metric.compute(references=references, predictions=transcriptions)

# ═════════════════════════════════════════════════════════════════════════════
# 5.  EVALUATE EACH AGE GROUP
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
# 6.  OVERALL WER
# ═════════════════════════════════════════════════════════════════════════════

print("\nComputing overall test WER (all 2000 samples) …")
overall_wer = compute_wer_for_group(all_utts)

# ═════════════════════════════════════════════════════════════════════════════
# 7.  SUMMARY TABLE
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
# 8.  BAR CHART
# ═════════════════════════════════════════════════════════════════════════════

GROUP_COLORS = ["#5C85D6", "#4DB8A4", "#E07850"]
labels       = list(results.keys())
wer_vals     = [results[g] * 100 for g in labels]
tick_labels  = labels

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
    "Whisper-base.en (Step 750)  -  WER by Age Group\n"
    "OGI Kids Test Set",
    fontsize=13,
)
ax.set_ylim(0, max(wer_vals) * 1.20)
ax.legend(fontsize=10)
ax.yaxis.grid(True, linestyle="--", alpha=0.5)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig("whisper_age_group_wer.png", dpi=150)
plt.show()
print("\nSaved whisper_age_group_wer.png")
