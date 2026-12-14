# Foundations of ML Systems in Production

> **ML System Design · Class 1 · production cheatsheet.** How to decide what an ML system should be before anyone builds it. Use it when you scope a new system or review someone else's design.
> Builds on: [Introduction to MLOps](../Machine%20Learning/Production%20ML%20Systems/Introduction%20to%20MLOps.md)
> *Diagrams are from the Scaler ML System Design, Class 1 lecture notebook. Numbers marked **(demo)** come from its synthetic support-ticket example. They illustrate a rule; they are not benchmarks.*

**Contents:** [Core rules](#core-rules) · [1. ML or not](#1-should-this-be-ml-at-all) · [2. Anatomy](#2-anatomy-of-a-production-ml-system) · [3. Framing](#3-framing-checklist) · [4. Requirements](#4-requirements--slos) · [5. Metrics](#5-metrics) · [6. Competing objectives](#6-competing-objectives) · [7. Failure modes](#7-failure-modes--monitoring) · [8. Capacity](#8-capacity-estimation) · [9. Design framework](#9-the-6-step-design-framework) · [10. Reference design](#10-reference-design) · [Pre-launch checklist](#pre-launch-checklist)

---

## Core rules

1. **Cheapest tool first:** lookup → rule → model → buy → person.
2. **Never let a rule or a model take an irreversible action alone.** Understanding a request and having permission to act on it are separate decisions.
3. **The model outputs probabilities. A separate decision layer turns them into actions,** so thresholds can change without retraining.
4. **Inputs are only what exists at the moment of prediction.** Anything written later is either a label or a leak.
5. **ML fails silently.** Ship every model with a fast signal (needs no labels), a slow signal (needs labels), and a named owner.
6. **Every requirement gets a number.** Latency is a percentile, never an average.
7. **Choose metrics by what errors cost, and add guardrails.** Accuracy treats every mistake the same. The business doesn't.
8. **Keep business priorities out of model weights.** Predict each objective, then combine them with a weight the business owns.
9. **Estimate the scale before you design.** It decides batch vs online, and one stage vs several.
10. **Your logs are shaped by your own system.** They are noisy, late and biased by past decisions. Keep a hand-checked eval set.

---

## 1. Should this be ML at all?

![Decision ladder: stored fact → lookup; stable pattern → rule; data and cheap errors → model (or buy one); otherwise a person decides](attachments/d2_lookup_rule_model.png)

| Tool | Use when | Cost / risk |
|---|---|---|
| **Lookup** | The answer is a stored fact ("has my refund gone through?") | Cheapest and exact. A model that guesses a stored fact is worse *and* costs more. |
| **Rule** | The pattern is short and stable | Someone must own it. Widening it is where it breaks. |
| **Model** | The pattern is too complex to write down, labelled data exists, errors are cheap to undo, and the task repeats at scale | Training, serving, monitoring, labels |
| **Buy** | Many companies have the same problem (translation, speech-to-text) | Per-call fee, data leaves the company, and the vendor can change the model without notice. **Test it on your real data and pin the version.** |
| **Person** | Errors are costly or irreversible, cases are rare, or no labels exist yet | Slow, but their decisions become your future training data |

**Don't use ML when** it is unethical, a simpler solution works, or it doesn't pay for itself.

**Tests to apply:**
- **Reversibility.** Who undoes a wrong answer, and how long does it take? A wrong tracking message takes minutes to fix. A wrongly closed account takes days of appeals.
- **Precision × volume.** 99% precision on 2,000 automatic closures a week means 20 innocent customers locked out every week. For irreversible actions, **the model ranks, a person decides, and there is an appeal path.**
- **No labels yet?** Start with a rule plus human review. The reviewed flags become labels, and you can compare a model later.

**How rules behave (demo):** a narrow rule has high precision and low reach. Widening it raises reach but lowers precision, and **the worst errors grow fastest**: a password-reset keyword rule fired on 14 fraud tickets when narrow and 373 when wide, which means sending reset links to attackers. Once a rule needs many exceptions, Google's Rules of ML (rule 3) says to switch to a model.

---

## 2. Anatomy of a production ML system

![Online path: customer → ticket service (features) → routing model (probabilities) → decision → agent. Offline loop: ticket log → labels → weekly retrain → model registry → deploy](attachments/d1_system_around_model.png)

- **Online path (latency-bound):** request → gather features → model → **decision layer** → action. It needs a **fallback**, such as a human or a default action, for when the model is slow or down.
- **Offline loop:** outcomes are logged → labels → retrain → eval gate → registry → **only approved versions are deployed**.

| The hard decisions live in | The question to answer |
|---|---|
| **Data** | Which inputs exist at prediction time? Where do labels come from, and how good are they? |
| **Serving** | Latency, cost per prediction, and behaviour when the model is slow or down |
| **Feedback loop** | What does the system learn from its own decisions? (If agents quietly fix misroutes without re-filing them, the log calls the wrong queue correct, and the next model learns the mistake.) |

Swapping in an LLM removes none of these. It still needs inputs available in time, a decision step, a fallback, and labels to check it against.

**Log every prediction** with the model version, the features *as seen at prediction time*, the scores, and the decision taken. You need this to debug, to retrain without leakage, and to tell model errors apart from policy errors.

| | Research ML | Production ML |
|---|---|---|
| Goal | Best benchmark score | Several stakeholders whose goals conflict |
| Data | Fixed, cleaned once | Shifting, late, sometimes wrong |
| What must be fast | Training (many experiments) | Inference (one request, often in under a second) |
| Fairness and explainability | Nice to have | Required, because real people are affected |

*Netflix Prize:* the 10% accuracy gain won $1M and still wasn't shipped. The engineering cost outweighed the gain.

---

## 3. Framing checklist

```
Business objective   cut cost per ticket 15% without hurting CSAT
      ↓  the bet: does better routing actually lower cost? Check it before building.
Decision             which queue gets each ticket, or does a person triage it
      ↓
ML objective         per ticket, predict P(each queue is the one that resolves it)
```

- [ ] **Business objective**, measurable
- [ ] **Decision** the system changes, and **who acts on it.** Ask: "Who does what differently on Monday because of this score?"
- [ ] **The bet** between objective and decision. Measure it first: if agents spend their time writing replies rather than re-routing, suggest replies instead. *Uber COTA* suggests issue types and replies to agents and cut handling time by about 10% in an A/B test.
- [ ] **Moment of prediction.** Name it *before* you list inputs.
- [ ] **Inputs** that exist at that moment
- [ ] **Label:** its source, delay and noise
- [ ] **Output** (probabilities) and the **decision rule** on top of it
- [ ] **Formulation**
- [ ] **Baseline to beat:** what is done today, not a strawman

![The moment of prediction splits the data: inputs known at arrival vs fields written days later (agent notes, resolution code, handle time), which leak if used as inputs; the label is used only in training](attachments/d8_moment_of_prediction.png)

**Labels from your own logs ("natural labels") are free, but they have three flaws:**

| Flaw | Why | Mitigation |
|---|---|---|
| Noisy | Humans misfile (demo: about 1 in 20) | A hand-checked eval set spread across classes and segments, not only the easy ones |
| Late | Outcomes take days to arrive | Fast label-free signals (§7) |
| Shaped by the system | They partly record what the model decided | Log decisions; keep a human-reviewed or randomised slice |

**Choosing a formulation:**

| Formulation | Output | Use when |
|---|---|---|
| Classification | A category | "Which queue?" |
| Regression | A number | "How many minutes will it take?" |
| Ranking | An order | **Capacity is fixed:** 200 retention calls a day means you score everyone and call the top 200. A 0.5 threshold ignores capacity: it could flag 3,000 on a bad day and 40 on a quiet one. |
| Multi-label | Several categories | One input has several true answers (demo: 1 ticket in 5 raises two issues). This changes the label and the metric. |

- **A fixed class set can't add a new class without a retrain.** Scoring each *(input, class description)* pair avoids that, at the cost of one score per class.
- **Slow labels mean stale training data.** If churn means "no order for 60 days", only examples older than 60 days are trainable. Recent data contains the early stayers but none of the leavers, which makes churn look rarer than it is.
- **Propensity is not uplift.** "Likely to leave" is not the same as "would stay if we called". Only a randomised test (call some customers, not others) measures the effect of acting.
- **A label definition is a choice.** Under "no order in 60 days", a customer who orders twice a year looks like a churner.

---

## 4. Requirements & SLOs

| Requirement | The ML twist | Testable target (example) |
|---|---|---|
| **Reliability** | "Working" includes **answer quality**, not just a response | Catches ≥ 85% of fraud; unsure cases go to a human |
| **Scalability** | Growth in traffic **and** in the number of models (one per language) and model size | Routes within 2 s at 3× average traffic, and in a second language |
| **Maintainability** | Others can understand, change and rerun it | Another engineer can retrain from versioned code and data |
| **Adaptability** | It follows changing data and business needs without a rebuild | A new class goes live within a week through normal review |

**Three numbers in every design:** latency, cost per prediction, availability.

- **Latency is a percentile.** "p95 = 300 ms" means 95 of every 100 requests finish within 300 ms. *Why not the average:* if 90 requests take 40 ms and 10 take 2,000 ms, the average is 236 ms (looks fine) but p95 is 2,000 ms (one user in ten waits 2 s).
- **Availability and quality are separate targets.** A model can be 100% up and quietly wrong (§7).
- **The fallback needs capacity too.** If 1 in 5 tickets goes to a human, that is 2,400 tickets a day someone must staff.
- **Low traffic doesn't prove you meet the latency target.** Measure end to end, and measure vendor LLM latency at peak hours.

---

## 5. Metrics

```
Offline  ──bet──▶  Online  ──bet──▶  Business
accuracy,          re-route rate,    cost per ticket,
per-class recall   time to 1st reply CSAT
(minutes)          (days–weeks)      (quarterly)
```

You tune the metric on the left hoping it moves the one on the right. Both bets can fail: *Netflix* used rating accuracy as a stand-in for retention, and *YouTube* optimised clicks, which rewarded clickbait, before moving to watch time.

**Give every level a main metric and a guardrail** (a metric that must not get worse whatever the main one does):

| Level | Main | Guardrail |
|---|---|---|
| Offline | Cost-weighted error on hand-checked data | Fraud recall ≥ 85% |
| Online | Hours until a fraud ticket reaches the fraud team | Queue wait at the fraud and triage desks |
| Business | Cost per resolved ticket | CSAT |

**Price the errors (demo):** a misroute costs $2 and a missed fraud ticket $150. Same model, two decision rules:

| Decision rule | Accuracy | Fraud recall | Cost |
|---|---|---|---|
| Top queue | 98.1% | 75% | **$12,954** |
| `fraud if P(fraud) ≥ 0.2`, else top queue | lower | 98% | **$1,792** |

- **The most accurate option isn't the cheapest.** Here it cost 7× more.
- The fix was a **threshold in the decision layer, with no retraining.** Pick thresholds from error costs on a **separate validation set**.
- **Check downstream capacity.** The threshold sends 2.5× more tickets to the fraud team, and about half of them aren't fraud. If the team can't absorb that, real fraud waits longer.
- **Noisy labels understate a good model.** It scored 93.2% against the log and 98.1% against the true queues. Only a hand-checked set shows the difference.
- **Some metrics get worse on purpose** (re-route rate 2% → 6% once agents fix every misroute). Agree those limits before launch.
- To prove the online effect, compare on live traffic with an **A/B test or a pilot vs a control group**.

---

## 6. Competing objectives

There are two ways to handle conflicting goals (for example, clear short tickets fast vs reach urgent tickets fast):

| | Blended label (one model) | Decoupled (one score per objective) |
|---|---|---|
| How | Train on `0.6·urgency + 0.4·quickness` | Predict urgency and handle time separately, combine at serving time |
| Business changes priorities | New labels, retrain, re-evaluate | **Change one number** |
| Debugging and explainability | Only the combined score | Each objective can be checked on its own |
| Cost | One pipeline | Two pipelines; scores must stay calibrated |
| Use when | Priorities will never change | The business will rebalance (almost always) |

![Urgency model and handle-time model run separately; a combine step computes w × urgency + (1 − w) × quickness, with w owned by the support lead and changed without retraining](attachments/d5_decoupled.png)

`score = w · urgency + (1 − w) · quickness`, with `quickness = 1 / (1 + minutes / 15)`. Use a **fixed** scale so a score means the same thing every day, whatever the backlog.

- **Show the trade-off curve and let the owner pick `w`.** (Demo: going from w = 0 to w = 0.5 cut the average wait for urgent tickets from about 11 hours to about 1 hour. Above 0.5 there was nothing left to gain.)
- **Calibration risk.** If a retrained urgency model scores everything higher, `w = 0.4` quietly behaves like 0.5. Re-check calibration on every retrain.
- Separate scores don't need separate models: one multi-head model works if the weight stays outside it.
- **Safety limits are hard constraints, not weights** ("no account-takeover ticket waits > 30 min").

> **The model predicts what is likely to happen. The business decides which outcomes matter more.**

---

## 7. Failure modes & monitoring

**Silent failure:** the system keeps answering, quickly and without errors, while its answers get worse. Ordinary software fails loudly. A wrong prediction looks exactly like a right one.

*Demo:* a new product line launches in week 4. Errors stay at 0 and latency stays flat, so the dashboard is green. Accuracy falls from 93% to 81.5%, but **labels arrive 2 weeks late**. The **low-confidence share doubled in the launch week itself** (1.4% → 2.8%) without a single label.

| What changed | Example | Will a scheduled retrain fix it? |
|---|---|---|
| **Data drift:** the inputs shift | New product, new vocabulary | Mostly, once enough new labelled data arrives |
| **New output:** a class the model can't predict | The business adds a "devices" queue | **No.** Update the label set, collect labels, review |
| **Concept drift:** same inputs, new right answer | Policy moves late-delivery refunds to another queue | Only after the labels catch up. The business must tell the model owner. |
| **Feedback loop:** the model's decisions become its labels | Misroutes that agents handle in place train the next model to repeat them | **No.** Fix the label source |
| **Censored labels:** you log the outcome, not the truth | Shelves sell out, so "sold 40" is logged when 70 were wanted | **No.** Log the censoring and treat it as "≥ 40" |

![Fast signal: read model outputs the same day with no labels (low-confidence share, predicted-class mix). Slow signal: accuracy against final labels, filled in as they arrive](attachments/d7_two_signals.png)

| Signal | Examples | Latency |
|---|---|---|
| **Fast** (no labels) | Low-confidence share, predicted-class mix, input distribution | Same day |
| **Middle** | A small hand-checked sample each week | Weekly |
| **Slow** (needs labels) | Accuracy and per-class recall | As labels arrive |

- ⚠️ **Confidence is only a clue; it doesn't measure quality.** (Demo: 42% of the new-product tickets scored **≥ 0.7 on a wrong existing class**. The model has no slot for them, so it confidently forces them into one.) A confidence threshold alone won't catch a new kind of input.
- **To break feedback loops,** keep a small human-reviewed or randomised slice so your labels aren't fully decided by your own model.
- **Have a fallback:** route to humans, or revert to the previous baseline, when the data feed or the model breaks.

---

## 8. Capacity estimation

You need the **order of magnitude**, accurate to within 2–3×. Being off by 10× changes the design.

```
users × actions/day          = requests/day
÷ 86,400 (≈ 10^5)            = avg requests/sec
× peak factor (2–3, consumer; can be burstier)  = peak requests/sec
× items scored per request   = model scores/sec   ← the real compute driver
requests × bytes logged      = storage/day
```

| | Ticket router | Home feed (40M daily users, 10 opens/day) |
|---|---|---|
| Requests/day | 12,000 | 400 M |
| Peak requests/sec | 0.42 | ~14,000 |
| Scores/sec | 0.42 | **6.9 M** (500 candidates per request) |
| Log/day | 24 MB | 800 GB (≈ 290 TB/yr) |
| **What it tells you** | Compute isn't the constraint. Spend the effort on labels, error costs and drift. | Compute **is** the constraint. Scoring all 100 M items would mean 1.4 *trillion* scores/sec, so the design needs **multiple stages**: cheap candidate retrieval, then an expensive ranker. |

**Habits:** write each assumption next to its number, and sanity-check the result in another unit (GB/day → TB/year → retention cost).

---

## 9. The 6-step design framework

![Six steps: 1 Clarify → 2 Estimate → 3 Outline → 4 Deep dive → 5 Trade-offs → 6 Failure modes](attachments/d6_design_framework.png)

| Step | What you produce |
|---|---|
| 1. **Clarify** | Users, the decision, today's baseline, latency, label source, error cost, plus written assumptions |
| 2. **Estimate** | Requests/sec, data/day, cost/prediction (§8) |
| 3. **Outline** | Online path and offline loop. Start simple, with lookups and rules in front of the model. |
| 4. **Deep dive** | The 2 hardest parts, where the numbers are tight |
| 5. **Trade-offs** | For each big choice: the alternative, and what you gave up |
| 6. **Failure modes** | What breaks quietly, how you'd notice (fast and slow signals), and the fallback |

**Spend steps 1–3 in the first third of the time and most of the rest on the deep dive.** If a later step breaks an assumption, go back and change it.

**Driving a vague brief:**
- Ask only questions whose answers **change the design**: *How many? What's done today? When must the decision be made? What does a mistake cost? Do we ever learn whether we were right?*
- If no one knows an answer, **state an assumption, write it down, and move on.**
- **Narrow early:** pick one decision, and say what you're leaving out.

**Example: "We waste too much fresh food. Use ML."** (50 warehouses × 3,000 fresh items)
- **Scale:** 150,000 forecasts a night, run as an overnight batch with no latency pressure. The effort goes into forecast quality and the ordering policy.
- **Formulation:** regress tomorrow's units per item per warehouse, and beat **the buyers' current order**. Prefer a forecast range to a point estimate.
- **Trade-off:** the cheapest way to cut waste is to order less, which empties shelves. Put the waste-vs-stockout trade in an **ordering policy the business owns** ("cover demand on 90% of days", set per category), not in the model.
- ⚠️ **The trap: the log records sales, not demand.** Sell-outs make demand look smaller than it is, so the model keeps under-ordering while the waste figure looks great. Log sell-out times and treat sold-out days as lower bounds.
- **Signals:** fast = share of items that sold out early; slow = gross margin. **Rollout:** pilot warehouses vs control warehouses.

---

## 10. Reference design

![Complete ticket system: lookups and rules → routing model → fraud check (P ≥ 0.2 → fraud team) → confidence check (≥ 0.7 → team queue ordered by urgency and handle time, else a person triages) → everything logged → weekly retrain of approved versions; two signals watch it](attachments/d9_final_design.png)

Request flow: **lookups and rules** (no account actions) → **model** → **high-risk check first** (`P(fraud) ≥ 0.2` → human) → **confidence check** (≥ 0.7 → auto-route, else human triage, which is also the model-down fallback) → **ordering inside the queue** with an owned weight → **log everything** → weekly retrain behind an approval gate → fast and slow signals.

| Design choice | What it buys | What it costs |
|---|---|---|
| Rules in front of the model | Cheap, explainable answers for easy cases | Need an owner; wide rules fail on the worst cases |
| A low fraud threshold (0.2) | 98% of fraud caught vs 75%, with no retraining | 2.5× more tickets for the fraud team |
| Two scores and a weight | Priorities change without retraining | Two pipelines; calibration must hold |
| Labels from logs | Free and plentiful | Noisy, about 2 weeks late, shaped by the router |

Every threshold is a starting point. **Test the whole chain end to end on held-out data before a pilot**, not each piece on its own.

---

## Pre-launch checklist

- [ ] The simplest tool handles what it can (lookups, narrow rules), and nothing automated takes an irreversible action
- [ ] The moment of prediction is named, and features are point-in-time correct (no leakage)
- [ ] Label source, delay and noise are documented, and a hand-checked eval set exists
- [ ] Output and decision are separate, and thresholds were set from error costs on validation data
- [ ] There is a main metric and a guardrail at the offline, online and business levels
- [ ] p95 latency, cost per prediction and availability have targets, and the fallback path is staffed
- [ ] There is a fast signal and a slow signal, each with a named owner
- [ ] Downstream teams can absorb the volume each threshold sends them
- [ ] There is a process for new classes and policy changes (who tells the model owner?)
- [ ] Every prediction is logged with model version, features, scores and decision
- [ ] The full chain has been tested end to end, and the rollout is a pilot vs control or an A/B test

---

**Further reading:** [Chip Huyen, *Designing ML Systems*, chapter summaries](https://github.com/chiphuyen/dmls-book/blob/main/summary.md) · [Google, Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) (rules 1–4, 38–39) · [Google SRE book, SLOs](https://sre.google/sre-book/service-level-objectives/) · [Uber COTA](https://www.uber.com/blog/cota/) · [Sculley et al., Hidden Technical Debt in ML Systems](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)
