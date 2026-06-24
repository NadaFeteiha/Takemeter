# TakeMeter — Planning

## 1. Community

I chose **Letterboxd film reviews** (public reviews on individual film pages,
e.g. `letterboxd.com/film/oppenheimer-2023/reviews/`). Letterboxd is a good fit
because its discourse is unusually varied in *kind*, not just quality: on the
same film you find rigorous craft criticism, throwaway one-line verdicts, and
pure emotional venting, all written by ordinary users rather than professional
critics. That spread of registers is exactly what makes a discourse-quality
classifier meaningful here — regulars genuinely distinguish a "real review"
from a "hot take" from a "freak-out in the comments."

I restrict the dataset to **English-language reviews only**, because the model
(`distilbert-base-uncased`) is English. The scraper filters with `langdetect`.

## 2. Labels (2–4, mutually exclusive)

Three labels. The boundary is **how the opinion is supported**, not whether the
review is positive or negative.

### `analysis`
The review makes a structured argument about specific craft elements (directing,
cinematography, editing, writing, acting, score, themes) **and explains why** —
the reason would still stand if you stripped out the opinion framing.
- *Ex 1:* "Lanthimos shoots Poor Things in fish-eye close-ups that keep Bella's
  warped POV front and center, so her growth feels formal rather than just
  narrated."
- *Ex 2:* "The sound design does the heavy lifting in Zone of Interest — we
  never see the camp, we only hear it, which forces complicity onto the
  audience instead of the characters."

### `hot_take`
A bold, confident verdict (best/worst/overrated/masterpiece) stated **without
supporting reasoning**. The claim may be true, but the review asserts rather
than argues.
- *Ex 1:* "Easily the most overrated movie of the decade. Nolan hasn't done
  anything new since Memento."
- *Ex 2:* "Barbie is a masterpiece and anyone who disagrees didn't get it."

### `reaction`
An immediate, emotional, in-the-moment response. The review is about how the
reviewer **felt**, with little to no argument or verdict about craft.
- *Ex 1:* "I was sobbing in the theater and couldn't speak for an hour. This
  movie destroyed me."
- *Ex 2:* "watched this at 2am and now I can't sleep 😭 what did I just watch"

**Decision rule (the hard pair, analysis vs hot_take):** ask *"does the review
give a reason that survives removing the opinion framing?"* Yes → `analysis`.
No → `hot_take`.

## 3. Hard edge cases

These are three **real reviews from the dataset** that genuinely gave me pause
during annotation (Groq's draft `groq_label` disagreed with my final `label` on
all three — they sit on a label boundary).

1. **Craft list with no reasoning — `analysis` vs `hot_take`.**
   *"Iconic music, intense scenes especially before the atomic bomb testing, and
   great acting. 9.7/10"* (Oppenheimer).
   It *names* craft elements (music, acting, scenes), which looks like analysis,
   but it never explains **why** any of them work — it's a list plus a score.
   Groq guessed `analysis`. **Decision rule:** naming a craft element only counts
   as `analysis` if a *reason* accompanies it that survives removing the praise.
   Here there's no reason. → **`hot_take`**.

2. **Indirect verdict via personal anecdote — `reaction` vs `hot_take`.**
   *"The fact that I never once got up to pee during a movie this long says
   everything you need to know."*
   Sounds like an in-the-moment feeling (→ Groq said `reaction`), but it's
   actually asserting a *verdict* ("this film is gripping") through an anecdote,
   with no craft reasoning. **Decision rule:** if the post's point is a
   quality judgment rather than a described feeling, it's a `hot_take` even when
   the wording is casual. → **`hot_take`**.

3. **Meta / joke-tag format — `reaction` vs `analysis`.**
   *"Tags: #courtroom #dog #snow #20 minute argument between protagonist(s) that
   serves as the big climax of the film #forensics ..."* (Anatomy of a Fall).
   The hashtags reference real plot/structure, so Groq read it as `analysis`,
   but there is no argument at all — it's a playful vibe-dump. **Decision rule:**
   referencing plot elements without making a claim about them is not analysis;
   a low-information, expressive post defaults to → **`reaction`**.

These (and other borderline calls) are flagged in the `notes` column of the CSV
and summarized in the README.

## 4. Data collection plan

- **Source:** public Letterboxd review pages for ~20 well-known, mostly
  English-language films (`TakeMeter_scraper.ipynb`).
- **Volume:** scrape ~4 pages/film, filter to English, target **≥ 250 raw**
  reviews so we keep **≥ 200** after dedup and dropping unusable rows.
- **Per-label target:** at least **20% per label** (no label above 70%).
  `reaction` is naturally the largest class on Letterboxd, so if it exceeds 70%
  I will scrape more "discussion-heavy" / prestige titles (TÁR, Zone of Interest,
  The Brutalist) which skew toward `analysis`, and drop the easiest `reaction`
  examples until the distribution is balanced.
- **Storage:** one CSV (`reviews_raw.csv`) with `text, film, rating, label,
  notes`. NOT pre-split — the Colab notebook does the 70/15/15 split.

## 5. Evaluation metrics

- **Overall accuracy** — headline number, and the only fair way to compare to
  the zero-shot baseline. Not sufficient alone because the classes are
  imbalanced (a model that always says `reaction` could score deceptively high).
- **Per-class precision / recall / F1** — required because the whole point is
  distinguishing classes; I specifically watch `analysis` vs `hot_take` F1,
  since that's the subtle boundary.
- **Confusion matrix** — to see the *direction* of errors (is the model calling
  `analysis` "hot_take" or vice versa?). A directional pattern is diagnosable.
- **Baseline vs fine-tuned on the same locked test set** — to show whether
  fine-tuning actually helped.

## 6. Definition of success

- **Minimum useful:** fine-tuned model beats the zero-shot Groq baseline on
  overall accuracy, AND every class has F1 ≥ 0.55 (no class effectively unlearned).
- **Good enough to deploy** as a community tool: overall accuracy ≥ 0.75 and
  `analysis` recall ≥ 0.65 (the class a "good takes" filter most cares about
  surfacing).
- A suspiciously high score (>0.95) on this subjective task is treated as a
  **red flag** for leakage or trivial labels, not a success.

---

## AI Tool Plan

- **Label stress-testing.** Before annotating, I give the label definitions +
  edge cases to an LLM and ask for 5–10 reviews that sit on the
  `analysis`/`hot_take` boundary. If I can't classify its outputs cleanly, I
  tighten the definitions first.
- **Annotation assistance (disclosed).** `TakeMeter_scraper.ipynb` uses Groq
  (`llama-3.1-8b-instant`) to pre-fill a **`groq_label`** column. This is a
  draft only. I read every review and fill the separate **`label`** column
  myself, correcting Groq. The scraper has a leakage guard that refuses to score
  if `label` is a near-perfect copy of `groq_label` (the bug that produced a
  fake 95% baseline in the first attempt).
- **Failure analysis.** After fine-tuning, I paste the misclassified test
  examples into an LLM and ask it to surface patterns (label pair confused,
  sarcasm, short posts), then verify each pattern by re-reading the examples
  before writing it up.

## Stretch features attempted

- **Error-pattern analysis via cross-validation.** Rather than trust a single
  41-example test split, I ran stratified 5-fold CV (`cv.py`). It confirmed the
  `hot_take → reaction` failure is systematic (hot_take F1 ≈ 0.17 in every fold)
  and that the single-split 63% was optimistic (CV mean ~55%). See README.
- **Model comparison.** Fine-tuned DistilBERT vs BERT-base vs RoBERTa-base on the
  same split to test whether model capacity (not data) was the limit. All three
  failed `hot_take` identically and larger models scored lower — evidence the
  bottleneck is the data/task. See README.
