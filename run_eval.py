"""Local re-run of the TakeMeter pipeline with more epochs, capturing every
number the README evaluation report needs. Uses the SAME split as the notebook
(random_state=42, stratified 70/15/15) so results stay comparable to the Groq
baseline measured on the same test set.
"""
import os, json, time, re, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding, set_seed)
from datasets import Dataset

set_seed(42)
LABEL_MAP = {"analysis": 0, "hot_take": 1, "reaction": 2}
ID2 = {v: k for k, v in LABEL_MAP.items()}
NAMES = [ID2[i] for i in range(3)]
MODEL_NAME = "distilbert-base-uncased"

# ── data + identical split ────────────────────────────────────────────────
df = pd.read_csv("reviews_raw.csv")
df["label_id"] = df["label"].map(LABEL_MAP)
df = df.dropna(subset=["label_id"]); df["label_id"] = df["label_id"].astype(int)
train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df["label_id"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["label_id"])
train_df, val_df, test_df = (d.reset_index(drop=True) for d in (train_df, val_df, test_df))
print(f"Split -> train {len(train_df)} | val {len(val_df)} | test {len(test_df)}")

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
def mk(d):
    return Dataset.from_pandas(d[["text", "label_id"]].rename(columns={"label_id": "labels"})
           ).map(lambda e: tok(e["text"], truncation=True, max_length=256), batched=True)
trd, vad, ted = mk(train_df), mk(val_df), mk(test_df)
dc = DataCollatorWithPadding(tokenizer=tok)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=3, id2label=ID2, label2id=LABEL_MAP)

# ── KEY HYPERPARAMETER DECISION: the starter default of 3 epochs undertrained
# the model — it collapsed to the majority class (~51%, hot_take F1=0). Raising
# to 8 epochs + lr 3e-5 recovered analysis & reaction (~63%). (We also tried
# inverse-frequency class weighting to rescue hot_take; it lowered accuracy to
# 51% without recovering hot_take, so we kept the simpler unweighted setup —
# see the README reflection on why hot_take is unlearnable here.)
args = TrainingArguments(
    output_dir="./takemeter-model", num_train_epochs=8,
    per_device_train_batch_size=16, per_device_eval_batch_size=32,
    learning_rate=3e-5, weight_decay=0.01, warmup_ratio=0.1,
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="accuracy",
    logging_steps=20, report_to="none", seed=42)
trainer = Trainer(model=model, args=args, train_dataset=trd, eval_dataset=vad,
                  data_collator=dc,
                  compute_metrics=lambda ep: {"accuracy": accuracy_score(ep[1], np.argmax(ep[0], axis=-1))})
print("Training (8 epochs)...")
trainer.train()

# ── evaluate fine-tuned ────────────────────────────────────────────────────
out = trainer.predict(ted)
ft_pred = np.argmax(out.predictions, axis=-1)
ft_true = out.label_ids
ft_prob = torch.nn.functional.softmax(torch.tensor(out.predictions), dim=-1).numpy()
ft_acc = accuracy_score(ft_true, ft_pred)
ft_rep = classification_report(ft_true, ft_pred, target_names=NAMES, zero_division=0, output_dict=True)
cm = confusion_matrix(ft_true, ft_pred)
print(f"\nFINE-TUNED accuracy: {ft_acc:.4f}")
print(classification_report(ft_true, ft_pred, target_names=NAMES, zero_division=0))
print("Confusion matrix (rows=true, cols=pred):\n", cm)

ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=NAMES).plot(cmap="Blues", colorbar=False)
plt.title("Fine-Tuned Model — Confusion Matrix (Test Set)")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

# wrong predictions + sample classifications
wrong = []
for i in np.where(ft_pred != ft_true)[0]:
    wrong.append({"text": test_df.iloc[i]["text"], "true": ID2[ft_true[i]],
                  "pred": ID2[ft_pred[i]], "conf": float(ft_prob[i][ft_pred[i]])})
samples = []
for i in range(min(5, len(test_df))):
    samples.append({"text": test_df.iloc[i]["text"], "true": ID2[ft_true[i]],
                    "pred": ID2[ft_pred[i]], "conf": float(ft_prob[i][ft_pred[i]]),
                    "correct": bool(ft_pred[i] == ft_true[i])})

# ── Groq baseline on the SAME test set ─────────────────────────────────────
from dotenv import load_dotenv
load_dotenv(override=True)
bl_acc = bl_rep = None; bl_pred = []
try:
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    SYSTEM_PROMPT = open("groq_prompt.txt").read() if os.path.exists("groq_prompt.txt") else """
You are classifying short film reviews written by users on Letterboxd.
Assign each review to exactly one of: analysis, hot_take, reaction.
analysis: structured argument about specific craft WITH a reason that survives removing the opinion framing.
hot_take: a bold verdict stated WITHOUT supporting reasoning.
reaction: an in-the-moment emotional response, about feeling rather than craft.
Respond with ONLY the label name."""
    def classify(text, tries=4):
        for a in range(tries):
            try:
                r = client.chat.completions.create(model="llama-3.3-70b-versatile",
                    messages=[{"role": "system", "content": SYSTEM_PROMPT},
                              {"role": "user", "content": f"Classify this review:\n\n{text}"}],
                    temperature=0, max_tokens=10)
                raw = r.choices[0].message.content.strip().lower()
                for lab in sorted(LABEL_MAP, key=len, reverse=True):
                    if lab in raw: return lab
                return None
            except Exception as e:
                m = re.search(r"try again in ([\d.]+)s", str(e))
                if m and float(m.group(1)) < 90:
                    time.sleep(float(m.group(1)) + 1); continue
                print("  baseline API error:", str(e)[:120]); return "ERR"
        return None
    print("\nRunning Groq baseline on test set...")
    raw_preds = [classify(t) for t in test_df["text"]]
    pairs = [(p, ID2[t]) for p, t in zip(raw_preds, ft_true) if p in LABEL_MAP]
    if pairs:
        bp = [p for p, _ in pairs]; bt = [t for _, t in pairs]
        bl_acc = accuracy_score(bt, bp)
        bl_rep = classification_report(bt, bp, labels=NAMES, target_names=NAMES, zero_division=0, output_dict=True)
        bl_pred = raw_preds
        print(f"BASELINE accuracy: {bl_acc:.4f} (on {len(pairs)}/{len(test_df)} parseable)")
        print(classification_report(bt, bp, labels=NAMES, target_names=NAMES, zero_division=0))
except Exception as e:
    print("Baseline skipped:", str(e)[:160])

# ── persist everything ─────────────────────────────────────────────────────
results = {"baseline_accuracy": round(bl_acc, 4) if bl_acc is not None else None,
           "finetuned_accuracy": round(ft_acc, 4),
           "improvement": round(ft_acc - bl_acc, 4) if bl_acc is not None else None,
           "test_set_size": len(test_df), "label_map": LABEL_MAP, "model": MODEL_NAME,
           "hyperparameters": {"epochs": 8, "learning_rate": 3e-5, "batch_size": 16,
                               "max_length": 256, "class_weighted_loss": False}}
json.dump(results, open("evaluation_results.json", "w"), indent=2)

report = {"results": results, "ft_report": ft_rep, "bl_report": bl_rep,
          "confusion_matrix": cm.tolist(), "labels": NAMES,
          "wrong": wrong, "samples": samples,
          "train_dist": train_df["label"].value_counts().to_dict(),
          "test_dist": test_df["label"].value_counts().to_dict()}
json.dump(report, open("report_data.json", "w"), indent=2)
print("\n✅ wrote evaluation_results.json, confusion_matrix.png, report_data.json")
print(f"#wrong predictions: {len(wrong)}")
