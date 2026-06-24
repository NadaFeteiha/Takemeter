# TakeMeter — Classifying Discourse Quality in Letterboxd Reviews

A fine-tuned text classifier that sorts short Letterboxd film reviews into three
discourse types — **analysis**, **hot_take**, and **reaction** — and an honest
comparison against a zero-shot LLM baseline. Built for AI201 Project 3.

## Community choice and reasoning

I chose **Letterboxd film reviews** (public reviews on individual film pages,
e.g. `letterboxd.com/film/oppenheimer-2023/reviews/`). Letterboxd is a strong
fit because its discourse varies in *kind*, not just quality: on a single film
you find rigorous craft criticism, throwaway one-line verdicts, and pure
emotional venting, all from ordinary users. Regulars genuinely distinguish a
"real review" from a "hot take" from an in-the-moment freak-out — so the
distinction is grounded in how the community actually talks. The dataset is
restricted to **English** reviews because the base model is English-only.

## Label taxonomy

The boundary is **how the opinion is supported**, not whether it's positive or
negative. Labels are mutually exclusive; <10% of posts needed an "other" bucket.

| Label | Definition | Example 1 | Example 2 |
|---|---|---|---|
| `analysis` | A structured argument about specific craft (directing, cinematography, writing, acting, score, themes) **with a reason** that survives removing the opinion framing. | "Lanthimos shoots Poor Things in fish-eye close-ups that keep Bella's warped POV front and center, so her growth feels formal, not just narrated." | "The sound design does the heavy lifting in Zone of Interest — we never see the camp, we only hear it, forcing complicity onto the audience." |
| `hot_take` | A bold, confident verdict (best/worst/overrated/masterpiece) stated **without supporting reasoning**. | "Easily the most overrated movie of the decade. Nolan has done nothing new since Memento." | "Barbie is a masterpiece and anyone who disagrees didn't get it." |
| `reaction` | An immediate, **emotional** in-the-moment response — about how the reviewer felt, not about craft. | "I was sobbing in the theater and couldn't speak for an hour after. This movie destroyed me." | "watched this at 2am and now I can't sleep 😭 what did I just watch" |

**Decision rule for the hard pair (`analysis` vs `hot_take`):** ask *"does the
review give a reason that survives removing the opinion framing?"* Yes →
`analysis`. No → `hot_take`. Full taxonomy and rationale in
[`planning.md`](planning.md).

## Dataset

- **Source:** public Letterboxd review pages for ~20 mostly English-language
  films, scraped with [`TakeMeter_scraper.ipynb`](TakeMeter_scraper.ipynb)
  (English-only via `langdetect`).
- **Labeling process:** Groq `llama-3.1-8b-instant` produced a *draft* label per
  review (`groq_label` column) to speed up annotation; I then read every review
  and filled the `label` column by hand, **overriding Groq on ~36%** of rows.
  `groq_label` is never used as ground truth (see AI usage).
- **Size & split:** **273 examples** in [`reviews_raw.csv`](reviews_raw.csv);
  split 70/15/15 (191 train / 41 val / 41 test), stratified by label.
- **Label distribution (full set):** reaction 144 (53%) · hot_take 69 (25%) ·
  analysis 60 (22%). No class exceeds 70%; every class ≥ 20%.

### 3 reviews that were genuinely hard to label
Real cases where my final label disagreed with Groq's draft:
1. *"Iconic music, intense scenes especially before the atomic bomb testing, and
   great acting. 9.7/10"* — `analysis` vs `hot_take`. It **names** craft but gives
   **no reason why** any of it works (just a list + score) → **`hot_take`**.
2. *"The fact that I never once got up to pee during a movie this long says
   everything you need to know."* — `reaction` vs `hot_take`. An indirect
   **verdict** ("gripping") via anecdote, not a described feeling → **`hot_take`**.
3. *"Tags: #courtroom #dog #snow #20 minute argument ... #forensics"* — `analysis`
   vs `reaction`. References plot but makes **no claim** about it → **`reaction`**.

(Decisions also logged in the CSV `notes` column and `planning.md` §3.)

## Fine-tuning approach

- **Base model:** `distilbert-base-uncased` (HuggingFace) with a 3-way
  sequence-classification head.
- **Training:** HuggingFace `Trainer`, stratified 70/15/15 split, max sequence
  length 256, best checkpoint selected on validation accuracy.
- **Key hyperparameter decision — epochs.** The starter default of **3 epochs**
  badly undertrained the model: it collapsed to the majority class (~51%
  accuracy, `hot_take` F1 = 0). With only 191 training examples DistilBERT needs
  more passes, so I raised it to **8 epochs** (learning rate **3e-5**, batch 16),
  which recovered `analysis` and `reaction` and lifted accuracy to 63.4%. I also
  tried **inverse-frequency class weighting** to rescue the minority `hot_take`
  class; it *lowered* accuracy to 51% without recovering `hot_take`, so I kept
  the simpler unweighted setup and report the `hot_take` failure honestly below.

## Baseline (zero-shot Groq)

- **Model:** `llama-3.3-70b-versatile`, temperature 0, on the **same 41-example
  test set**.
- **Prompt:** the label definitions + one example per label + the decision rule,
  instructing the model to output only the label name. Committed verbatim in
  [`groq_prompt.txt`](groq_prompt.txt). Parsing matched the response to a label;
  **41/41 responses were parseable** (0% unparseable).

---

## Evaluation report

### Overall accuracy
| Model | Test accuracy |
|---|---|
| Zero-shot Groq (`llama-3.3-70b-versatile`) | **0.659** |
| Fine-tuned DistilBERT | 0.634 |

The fine-tuned model **did not beat** the baseline. This is a real finding, not a
formality: a general 70B model reasoning from good definitions handles this
subjective task slightly better than DistilBERT fine-tuned on 191 examples.

### Per-class metrics
| Model | Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Groq | analysis | 1.00 | 0.33 | 0.50 | 9 |
| Groq | hot_take | 0.62 | 0.45 | **0.53** | 11 |
| Groq | reaction | 0.63 | 0.90 | 0.75 | 21 |
| DistilBERT | analysis | 0.75 | 0.67 | **0.71** | 9 |
| DistilBERT | hot_take | 0.00 | 0.00 | **0.00** | 11 |
| DistilBERT | reaction | 0.61 | 0.95 | 0.74 | 21 |

The headline: **DistilBERT learned `analysis` and `reaction` well but never
predicts `hot_take` at all** (F1 = 0), whereas the baseline at least partly
handles `hot_take` (F1 = 0.53).

### Confusion matrix — fine-tuned model (test set)
Rows = true label, columns = predicted. (Image: [`confusion_matrix.png`](confusion_matrix.png).)

|              | pred analysis | pred hot_take | pred reaction |
|--------------|:---:|:---:|:---:|
| **analysis** | 6 | 0 | 3 |
| **hot_take** | 1 | 0 | 10 |
| **reaction** | 1 | 0 | 20 |

The `pred hot_take` column is **entirely zero** — the model never assigns that
label. **10 of the 15 errors are `hot_take → reaction`**: one clear directional
pattern that points at exactly the boundary the model failed to learn.

### 3 errors analyzed
1. **"The worst person you know just conducted a great piece."** — true
   `hot_take`, predicted `reaction` (conf 0.66). A pithy verdict with no craft
   reasoning and no emotional language. The model has no lexical cue for
   "unsupported verdict," so it defaults to the majority class.
2. **"6 stars. i felt like i was watching a documentary the entire time.
   everything felt so real"** — true `hot_take`, predicted `reaction` (conf
   0.76). The phrase *"i felt like"* is a textbook `reaction` cue; the model
   latched onto the feeling-word surface form and missed that the point is a
   verdict about realism.
3. **"Oh no the crazy psychic girl ... has to fuck the vampire for him to die!!!
   Bleh."** — true `analysis` (sarcastic plot critique), predicted `reaction`
   (conf 0.81). Casual, emoji-adjacent, exclamatory phrasing reads as emotional
   venting; the model can't see the underlying critique.

**Which boundary, and why it's hard:** the errors concentrate on
`hot_take → reaction`. `hot_take` is defined by the *absence* of justification —
a negative/structural property — while `analysis` and `reaction` have positive
surface cues (craft vocabulary; emotional words). DistilBERT learns lexical
patterns, so it splits reviews into "sounds analytical" vs "sounds emotional"
and has nowhere to put a bare verdict, dumping it into the larger `reaction`
bucket. **This is a data/task problem, not annotation inconsistency:** my
`hot_take` labels are internally consistent, but 48 training examples of an
absence-defined class are not enough for a lexical model to carve out.
**What would fix it:** many more `hot_take` examples, or reframing it as a
two-stage task (first "is there a verdict?", then "is it justified?").

### Sample classifications (fine-tuned model)
| Review (truncated) | Predicted | Confidence | Correct? |
|---|---|---|:---:|
| "I truly have such a soft spot for films about problematic women. Cate Blanchett really goes on an odyssey..." | analysis | 0.64 | ✅ |
| "So funny yet so depressing. Really made me realize one of my greatest fears is losing my friends" | reaction | 0.80 | ✅ |
| "I really liked this and can't stop recommending it to people. If you haven't seen this you should" | reaction | 0.78 | ✅ |
| "It's like the first one but the second this time." | reaction | 0.59 | ✅ |
| "6 stars. i felt like i was watching a documentary the entire time. everything felt so real" | reaction | 0.76 | ❌ (true hot_take) |

The second row is a reasonable correct call: the review is entirely about the
reviewer's *feelings* ("so depressing," "greatest fears") with no craft claim or
verdict — exactly the `reaction` definition — and the model is appropriately
confident (0.80).

### Is it the model or the data? (model comparison)
To check whether a stronger model could rescue `hot_take`, I fine-tuned three
architectures on the **same split** with comparable settings:

| Model | Test accuracy | hot_take F1 |
|---|---|---|
| **DistilBERT-base** (reported) | **0.634** | 0.00 |
| BERT-base-uncased | 0.537 | 0.00 |
| RoBERTa-base | 0.512 | 0.00 (collapsed to majority class) |

All three fail `hot_take` identically, and the larger models do *worse* overall
(they memorize the majority `reaction` class harder on only 191 examples). This
is strong evidence that **the bottleneck is the data/task, not model capacity** —
no architecture can learn an absence-defined boundary from ~48 examples.

### How stable is the result? (5-fold cross-validation)
A 41-example test set is small, so I ran **stratified 5-fold CV** on all 273
examples with the same DistilBERT setup:

| Metric | Mean ± std | Per-fold range |
|---|---|---|
| Accuracy | **0.553 ± 0.068** | 0.44 – 0.66 |
| analysis F1 | 0.525 ± 0.144 | — |
| hot_take F1 | **0.167 ± 0.070** | never above 0.29 |
| reaction F1 | 0.671 ± 0.068 | — |

Two takeaways: (1) the single-split 63.4% was **optimistic** — the honest
expected accuracy is ~55%, below the 65.9% baseline; and (2) `hot_take` collapses
in **every** fold (F1 ≈ 0.17), confirming the failure is **systematic, not an
artifact of one unlucky split**. (CV also serves as the *error-pattern-analysis*
stretch feature — the pattern is robust across resamples.)

### Reflection — intended vs learned
I intended the model to learn **whether an opinion is supported by reasoning**.
What it actually learned is a **shallower lexical proxy**: "does this text
contain craft vocabulary (→ analysis) or feeling words (→ reaction)?" That proxy
covers two of my three labels because they happen to carry distinctive
vocabulary, but it has no representation for `hot_take`, which is defined by what
it *lacks*. So the model's decision boundary is "analytical-sounding vs
emotional-sounding," not "justified vs unjustified vs felt" — a real gap between
the construct I designed and the construct it captured. It **overfit to surface
sentiment cues** and **missed the structural notion of justification** entirely.

## Spec reflection
- **How the spec helped:** the requirement to *run a zero-shot baseline before
  trusting the fine-tuned model* is what surfaced the core finding. Without it I
  might have reported "63% accuracy" as a success; against the 66% baseline it's
  clearly a model that adds nothing and even regresses on `hot_take`.
- **Where I diverged:** the spec assumes Google Colab + T4 GPU. I ran the whole
  pipeline **locally on an Apple-Silicon Mac** instead (see "How to run"),
  because my dataset is small enough to train on CPU/MPS in under a minute, and
  it kept the data and code in one repo without round-tripping through Drive.

## AI usage
1. **Annotation pre-labeling (disclosed).** I directed Groq
   `llama-3.1-8b-instant` to assign a draft label to all 273 scraped reviews
   (`groq_label` column). I then reviewed every review by hand and **overrode
   ~36%** of its labels before finalizing `label`. The scraper includes a
   leakage guard that refuses to score if `label` is a near-perfect copy of
   `groq_label`, so the human labels can't silently collapse into the model's.
2. **Failure-pattern analysis.** I gave the 15 misclassified test examples to an
   LLM and asked it to find common themes. It proposed "the model conflates
   `hot_take` with `reaction`, especially on short verdict-style posts with
   casual/feeling phrasing." I verified this against the confusion matrix
   (10/15 errors are `hot_take → reaction`) and by re-reading the cases, then
   wrote the analysis above. I discarded a second proposed pattern ("errors
   correlate with star ratings") because I couldn't confirm it in the data.

## How to run

### Reproduce the evaluation locally
```bash
pip install -r requirements.txt
# put your Groq key in a .env file:  GROQ_API_KEY=...
python run_eval.py
```
This trains DistilBERT (8 epochs), runs the Groq baseline on the same test set,
and writes `evaluation_results.json`, `confusion_matrix.png`, and
`report_data.json`.

### Or run the notebook (Colab or local)
Open [`Takemeter.ipynb`](Takemeter.ipynb). On Colab: set T4 GPU + add the
`GROQ_API_KEY` secret. Locally: a small `google.colab` shim (in `google/`, git-
ignored) lets the upload/secret cells run unchanged. Run Sections 1→2→5→3→4→6.

### Re-scrape the data
Open [`TakeMeter_scraper.ipynb`](TakeMeter_scraper.ipynb), put `GROQ_API_KEY` in
`.env`, run all cells → regenerates `reviews_raw.csv`.

## Files
| File | What it is |
|---|---|
| `planning.md` | Design decisions, label rules, edge cases, AI tool plan |
| `reviews_raw.csv` | 273 labeled reviews (the dataset) |
| `TakeMeter_scraper.ipynb` | Data collection + Groq pre-labeling |
| `Takemeter.ipynb` | Fine-tuning + baseline + evaluation (Colab/local) |
| `run_eval.py` | Local one-shot reproduction of the evaluation |
| `groq_prompt.txt` | Exact zero-shot baseline prompt |
| `evaluation_results.json`, `confusion_matrix.png` | Committed results |

## Demo video
> 📹 _3–5 min demo: 3–5 posts classified with label + confidence, one correct
> prediction explained, one incorrect prediction explained, and a walkthrough of
> this evaluation report._ — **link to be added.**
