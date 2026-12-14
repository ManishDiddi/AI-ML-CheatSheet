# Personalised Recommendation and Feed Ranking

> **ML System Design · Class 2 (Hands-on Case Study 1) · design playbook.** A home feed designed from scratch: 100 M items, 40 M daily users, 200 ms at p99. After this note you should be able to design *any* feed or recommender (shopping, news, jobs, reels) the same way. New to this? Read [Key words](#key-words-in-plain-english), then [the design on one page](#0-the-design-on-one-page). Every section opens with an *In plain words* line, and every decision has a **Why?** box.
> Builds on: [Foundations of ML Systems in Production](Foundations%20of%20ML%20Systems%20in%20Production.md) (framework, metric ladder, decoupled objectives) · [Data Pipelines, Training Data and Feature Design](Data%20Pipelines,%20Training%20Data%20and%20Feature%20Design.md) (Kafka, Redis, freshness, point-in-time joins) · [Recommendation Systems](../Machine%20Learning/Recommendation%20Systems/Recommendation%20Systems.md) (collaborative filtering, matrix factorisation) · [Introduction to MLOps](../Machine%20Learning/Production%20ML%20Systems/Introduction%20to%20MLOps.md) (feature store, registry, release gates)
> **Interactive companion: [Feed Ranking Lab](https://claude.ai/artifact/Ev2RmaaLWF81XpubwGrvhF)**: sliders and simulations for every "why" in this note (cores, latency tail, IVF recall, value weights, variety, label windows, exploration, IPS, shallow tower, hashing). Private link; offline copy at `ML System Design/Lecture Materials/Class 2 - Feed Ranking/Feed_Ranking_Lab.html` (local only, not on GitHub).
> *Sources: the Scaler Class 2 lecture notebook and post-read, the Session 2 and Session 4 handwritten pages, the in-class notebook, and a class Q&A worked over the lecture notebook. Diagrams marked **(Scaler)** are from the lecture notebook; the rest were drawn for this note. Numbers marked **(demo)** come from the made-up **GupShup** brief or a 20,000-row sample of **KuaiRand** (real Kuaishou logs). They illustrate a rule; they are not benchmarks. Items marked **(beyond lecture)** were added because a real design needs them, and checked against the primary source.*

**Contents:** [Core rules](#core-rules) · [Key words](#key-words-in-plain-english) · [0. One page](#0-the-design-on-one-page) · [1. Brief](#1-clarify-the-brief) · [2. Objective](#2-what-to-optimise-the-value-model) · [3. Data](#3-the-data-in-hand-and-its-blind-spots) · [4. Size it](#4-size-it-before-you-design-it) · [5. Funnel](#5-baseline-then-a-funnel) · [6. Retrieval](#6-candidate-generation) · [7. Ranking](#7-ranking-value-model-and-re-ranking) · [8. Freshness](#8-freshness-the-next-page-knows-the-last-one) · [9. Cold start](#9-cold-start) · [10. Bias & loops](#10-bias-and-feedback-loops) · [11. Embedding tables](#11-embedding-tables-at-scale) · [12. Metrics & tests](#12-metrics-tests-and-retraining-cadence) · [13. Failures](#13-serving-failures-and-monitoring) · [14. Decision log](#14-decision-log-and-open-risks) · [15. Why-chain](#15-the-why-chain-rebuild-the-design-from-memory) · [16. Template](#16-design-any-feed-template)

---

## Core rules

1. **Size the load before you pick a model.** The estimate (13,889 req/s × 100 M items) rules out "score everything" and forces a funnel. You don't choose the funnel. The arithmetic does.
2. **Retrieval sets the ceiling.** An item no candidate source returns can never be ranked, however good the ranker is.
3. **Predict several behaviours, then combine them with product-owned weights.** The model owns the probabilities. The product team owns the weights. Clicks alone breed clickbait.
4. **The weights are the product.** Changing one changes every user's feed at once, without retraining. A weight only means something while its head stays calibrated.
5. **Every logged row is biased.** The log contains only what the old system chose to show (selection), where it showed it (position), and what was already popular (popularity). Keep a small random slice to measure the bias.
6. **"No positive yet" is not a negative.** Each label needs its own window. Closing it early punishes long videos.
7. **A feed must react in seconds and must explore.** Session features through a stream make the next page react. Exploration stops the feed collapsing onto what it already knows.
8. **Coverage, not click rate, shows a stuck feed.** A degenerate feedback loop keeps CTR flat and "healthy".
9. **Offline metrics choose what to test. A/B tests choose what ships.** Split users by ID, use one decision metric plus guardrails, run at least a week.
10. **Every hop gets a deadline and a fallback, and you alert on the fallback rate.** The worst failures serve a full page with no error.
11. **Deploy the user tower and its item index as a pair.** A mismatched pair returns fast, error-free, near-random candidates.
12. **Write a decision log:** decision · instead of · what it costs. A design review reads that, not the diagram.

---

## Key words in plain English

| Word | Plain meaning | In this design |
|---|---|---|
| **Impression** | An item was *shown* to a user, whether or not they acted | One row in the impression log; the source of every label |
| **Natural label** | A label the product produces for free by logging what users did | click, long view, like, hide |
| **Candidate generation / retrieval** | Cheaply find a few thousand plausible items out of millions | 100 M → ~2,000 in 30 ms |
| **Ranking** | Carefully score the few thousand with an expensive model | 2,000 → 500 → 20 |
| **Two-tower model** | Two small networks turn a user and an item into same-length vectors; a good match = big dot product | User vector once per request; item vectors precomputed |
| **ANN (approximate nearest neighbour)** | Find the vectors closest to a query without checking all of them; may miss a few | Faiss IVF over 100 M item vectors |
| **Recall@k (ANN)** | Share of the true top-k the index actually returns | Returns 92 of the exact top 100 → 0.92 |
| **Multi-task ranker** | One model, shared body, several output heads | Heads: P(click), P(long view), P(like), P(hide) |
| **Value model** | A formula that turns the heads into one score | `1·P(click) + 2·P(long) + 20·P(like) − 50·P(hide)` |
| **Re-ranker** | Arranges the final page using rules that look across items | Variety, freshness boost, exploration slot |
| **Calibration** | Predicted probabilities match observed frequencies | Predicts 0.3 → about 30% really happen |
| **Session / near-real-time features** | What the user did seconds ago | "hid 3 cooking videos this session" |
| **Cold start** | Too little history for a new user or a new item | Popular list for users; content-based item vector for items |
| **Degenerate feedback loop** | The system's choices shape its own training data until it can't see anything else | Shows 50 items forever with a healthy CTR |
| **Exploration** | Deliberately show items the system is unsure about | 1 slot in 20 ≈ 5% of impressions |
| **Selection / position / popularity bias** | The log reflects what was shown, where, and how often, not only what users like | Every row of every feed log |
| **p99 latency** | 99 of 100 requests finish within this time | 200 ms for the ranking service |
| **OEC (overall evaluation criterion)** | The one metric an A/B test is decided on | Sessions per user per week |

---

## 0. The design on one page

*In plain words: a request asks five cheap sources for ~2,000 candidates, two rankers cut them to 500 and score four behaviours each, a formula turns those into one value, a re-ranker arranges 20, and everything shown is logged to become tomorrow's training data.*

![The feed end to end (Scaler). Online, p99 under 200 ms: a request is assigned an A/B arm, candidate sources (two-tower and others) read the index, rankers (light, then multi-task) read batch and session features, value and re-rank (weights, variety, exploration slot) build the page of 20, which is logged. A cached popular list is the fallback if retrieval or rankers fail. Offline: the impression log becomes labels with a window per signal, training runs (ranker daily, towers and index every few hours), the registry keeps model versions paired with their index and deploys them, and monitoring watches coverage, latency, recall, fallback share and stream backlog.](attachments/c2_final_architecture.png)
*Diagram: Scaler ML System Design, Class 2 lecture notebook.*

Follow one request through it (demo numbers):

1. **Request** for user 42 arrives. Hash the user ID → A/B arm. Read user + session features from Redis (15 ms).
2. **Five candidate sources run in parallel** (30 ms): two-tower ANN search, followed creators, trending, new uploads, "more like the last long view". Merge, dedupe, drop seen and blocked → ~2,000.
3. **Light ranker** scores 2,000 with cheap features, keeps 500 (15 ms).
4. **Multi-task ranker** scores 500 with rich features → 4 probabilities each (60 ms).
5. **Value model** → one score each. **Re-ranker** → page of 20 with variety, a freshness boost and 1 exploration slot (10 ms).
6. **Log** every item shown + the arm. The user's taps go to Kafka → a stream worker updates the session hash in Redis within seconds → the *next* page reacts.
7. **Offline**, labels mature in their windows, models retrain on each part's cadence, the registry ships the tower+index pair.

The tensor shapes make the funnel concrete (Session 2 board, toy feature counts):

```
candidates    (2000,)                       ← 5 sources, merged + filtered
light ranker  (2000, 12)  → (2000, 1)       ← user emb + item emb + cosine + creator affinity, age, like rate…
top-500       (500,)
heavy ranker  (500, 24)   → (500, 4)        ← 4 heads: click, long view, like, hide
value model   (500, 4)    → (500, 1)        ← weighted sum, product-owned weights
re-rank       (500, 1)    → 20 items        ← variety · freshness · exploration slot
```

*In the live class the instructor's realistic light-ranker input was ~200 features (64-d user emb + 64-d item emb + their dot product + user, item and context features).*

---

## 1. Clarify the brief

*In plain words: the brief gives you three numbers. You need about six more before you can design anything, so you ask, and you write each answer down as an assumption.*

**The brief (demo):** "We run a content app with short videos and articles from creators. The home feed is the first screen people see. We have 100 million items, and about 40 million people open the app every day. Build the feed. Ranking must answer within 200 milliseconds at p99."

Ask about five things, because each one changes the design:

| Ask about | GupShup's answer (assumed) | What it changes |
|---|---|---|
| **Size**: items, arrival rate | 100 M items, ~1 M new per day | New items need a fast path into the feed |
| **Traffic**: users, frequency, peak | 40 M/day × 10 opens, peak = 3× average | 13,889 requests/s at peak |
| **The screen**: what one request returns | A page of 20, more on scroll | How many items each stage passes on |
| **Speed** | 200 ms p99 for the *ranking service* | Each hop's time budget |
| **Data**: what is logged | Every item shown + what the user did next: click, long watch, like, hide | Which labels exist |
| **Goal** | People who come back; creators who find an audience | The objective |

Questions the class added: *What's the mix of videos vs articles? Do users follow creators?* (yes, so "following" becomes a candidate source). *How quickly must the feed react to behaviour?* (within a page, so you need session features). In class the instructor said "let's say a hundred" items per screen. The notebook uses 20, and so does this note.

**Scope it.** A separate moderation system removes rule-breaking items before the feed sees them. Name the service boundary: the 200 ms covers ranking only, not video download or playback.

**Requirements with numbers:** latency 200 ms p99 · availability 99.9% with a fallback feed (the screen is never empty) · a new upload can appear within 1 hour · what a user does on one page changes the next page · a bounded number of machines at peak (§4).

**The metric ladder** (Class 1 [§5](Foundations%20of%20ML%20Systems%20in%20Production.md#5-metrics)):

| Level | Metrics |
|---|---|
| Business (slow, weeks) | DAU, week-1 retention, share of creators who get seen |
| Online (A/B-testable) | Time per session, sessions per user per week, hide rate |
| Offline (model) | Per-head AUC / log loss / calibration; NDCG@k, Recall@k for the page |
| ML objective | For each (user, item), predict several actions |

> **Why ask before designing?** Every number becomes a decision. "10 opens/day × 3 peak" becomes 13,889 req/s, which becomes "funnel". "Logs hides" becomes a negative label you can subtract. Skip the questions and you design for a feed that doesn't exist.

---

## 2. What to optimise: the value model

*In plain words: don't predict "will they click". Predict several things the user might do, then add them up with weights that say how much the business cares about each.*

![Value = 1·P(click) + 2·P(long view) + 20·P(like) − 50·P(hide). Video A (flashy thumbnail): +0.60 click, +0.20 long view, +0.40 like, −0.20 hide = 1.00. Video B (good video): +0.30, +0.50, +2.00, −0.05 = 2.75. B wins with half the clicks.](attachments/c2_value_model.png)

```
Value = 1 × P(click) + 2 × P(long view) + 20 × P(like) − 50 × P(hide)        (demo weights)

Video A (flashy):  0.60 + 2×0.10 + 20×0.02 − 50×0.004 = 0.60 + 0.20 + 0.40 − 0.20 = 1.00
Video B (good):    0.30 + 2×0.25 + 20×0.10 − 50×0.001 = 0.30 + 0.50 + 2.00 − 0.05 = 2.75
```

- **long view** = watched ≥ 18 s, or the whole video if shorter. **hide** = "show me less of this".
- Instagram writes theirs as `Expected Value = W_click·P(click) + W_like·P(like) − W_see_less·P(see less) + …`. YouTube moved off pure CTR because it "often promotes deceptive videos… ('clickbait')" (Covington 2016).
- This is **decoupling objectives** from Class 1 [§6](Foundations%20of%20ML%20Systems%20in%20Production.md#6-competing-objectives): the model owns the `P`s, the product team owns the `W`s.

**Read weights as exchange rates.** Divide one weight by another:

| Rate | Demo weights | Twitter's published weights (Apr 2023) |
|---|---|---|
| 1 like = | 10 long views (20 ÷ 2) | like 0.5 · reply 13.5 · negative feedback −74 · report −369 |
| 1 hide cancels | 50 clicks, or 2.5 likes | 1 report outweighs 738 likes |

> **Why several heads instead of one "engagement" label?** A single label bakes one fixed trade-off into the model. With separate heads you change the trade-off by editing a weight, with no retraining.
>
> **Why isn't more watch time always better?** (Checkpoint 6.1) Users said the feed "wastes their time". *Trap:* raising the long-view weight rewards exactly the watching they regret. *Right move:* raise the hide penalty or lower the click weight, and ideally add a head trained on a "did you regret this?" survey, then A/B test it. *Common wrong turn:* raising the hide penalty so far that the feed only shows safe popular items, which brings back the rich-get-richer baseline.
>
> **Why does retraining a head change the product?** If the retrained hide head predicts 2× higher for the same items, `−50` now acts like `−100`. A weight means something only while its head's scale is stable. So add a **calibration check to the release gate**.

**Decision:** predict 4 signals and combine them with product-owned weights · **instead of** ranking by P(click) · **cost:** more labels to collect and more heads to keep calibrated.

---

## 3. The data in hand, and its blind spots

*In plain words: your training data is just "what we showed, and what they did". That's free and plentiful, but it only covers what the old system chose to show, and some labels take minutes to arrive.*

**Three tables:** the **catalogue** (item, creator, upload date, duration, tags) · **users** (activity, signup age, follows) · the **impression log** (one row per item shown + what happened). The KuaiRand sample (demo): 7,583 videos, 1,000 users, 20,000 impressions. Half were chosen by Kuaishou's live recommender, half were **picked at random**. Kuaishou randomly swapped ~0.37% of real traffic to collect unbiased data. That random half is what makes this dataset rare.

**Labels per 1,000 impressions (demo):**

| shown by | click (≥7 s play) | long view (≥18 s) | like | hate (hide) |
|---|---|---|---|---|
| recommender | 438.1 | 313.6 | 16.2 | 1.0 |
| random | 172.6 | 83.8 | 4.2 | 0.9 |

The recommender gets ~2.5× the clicks of random, so it works. But hides are rare: **19 in 20,000, about 1 in 1,053**. A hide head has almost nothing to learn from on its own. That is the reason for the multi-task model in §7.

### The three biases

| Bias | How it gets in | What it does | Fix |
|---|---|---|---|
| **Selection** | The log has outcomes only for items the old system showed | A new model learns the old model's taste; offline eval flatters the old system | Keep a small random slice (§10); exploration |
| **Position** | Items at the top get looked at more | Clicks mix relevance with visibility | Shallow tower (§10); IPS |
| **Popularity** | Popular items get more impressions, so more labels, so confident scores | Niche and new items get timid scores and stay invisible | Exploration slot; new-item source; logQ correction (§6) |

Popularity in numbers (demo): the recommender reached **2,898** of 7,583 videos (38% coverage); random reached **5,472** (72%). The top 1% of videos took **19%** of the recommender's impressions (random: 4%); the top 10% took **66%** (random: 27%).

### Labels arrive late: use a label window per head

![Share of eventual positives already known after a 10 s, 1 min and 10 min window. Click: 100% at all three. Long view: 5% at 10 s, 100% at 1 min. Finish: 19% at 10 s, 75% at 1 min, 100% at 10 min. The missed 25% are all long videos, so the model learns that long videos don't get finished.](attachments/c2_label_windows.png)

- A click is knowable in ≤7 s, a long view in ≤18 s, a finish only after the whole video (median 25.9 s, max 407.6 s in the sample). Likes can come later still; "came back tomorrow" takes a day.
- **Label window** = how long you wait before treating "no positive" as a final 0. A 1-minute window turns 25% of finishes into false negatives, *all on long videos*, so the error is **systematic, not random noise**. The model would learn "long videos don't get finished", which penalises long videos and the users who like them.
- **How to set it (Session 4):** from *mature* logs, measure the delay `event_time − impression_time` for each label's positives and take a high percentile, e.g. `np.percentile(delay_s, 95)`. Illustrative P95s: click 7 s · long view 18 s · finish ~4 min · like ~6 min · follow ~hours. *Estimate from logs old enough to include late events, never from an already-censored log.*
- **While a label is pending, mask that head's loss** for that row rather than writing a 0 (see §7).

> **Why not hand labels?** Slow, few and expensive. The feed produces millions of natural labels a day for free. The price is bias and delay, which you manage with a random slice and label windows.

**Decision:** train on natural labels with a window per head (10 min catches every finish here) · **instead of** hand labels or one short window for all heads · **cost:** the newest training example is minutes to hours old.

---

## 4. Size it before you design it

*In plain words: multiply requests per second by the items scored per request by the time per item. That tells you how many CPU cores you'd need. Then split the 200 ms between the steps.*

### Cores (Class 1 [§8](Foundations%20of%20ML%20Systems%20in%20Production.md#8-capacity-estimation))

```
cores = requests/s × items scored per request × seconds per item

Tiny example: 4 req/s × 5 videos × 0.1 s = 2 CPU-seconds of work every second → 2 cores
GupShup peak: 40 M × 10 opens / 86,400 s × 3 peak = 13,889 req/s
```

![Busy CPU cores at peak, log scale: full ranker on all 100M items 27,777,778 cores; one dot product per item (exact search) 69,444 cores; funnel (ANN over 5M + light ranker over 2,000 + full ranker over 500) 3,639 cores. Funnel split: search 3,472, light 28, full 139, so even in the funnel the cheap search is the biggest cost.](attachments/c2_cores_funnel.png)

| Design | Items / request | µs / item | Busy cores at peak |
|---|---|---|---|
| Full ranker on everything | 100 M | 20 | **27,777,778** |
| One dot product per item (exact search) | 100 M | 0.05 | **69,444** |
| Funnel: ANN search | 5 M (5%) | 0.05 | 3,472 |
| Funnel: light ranker | 2,000 | 1 | 28 |
| Funnel: full ranker | 500 | 20 | 139 |
| **Funnel total** | | | **≈ 3,639** (≈ 7,600× less) |

- **Throughput ≠ latency.** 5 M vectors × 0.05 µs = 250 ms on *one* core. To fit 30 ms the search must be split across ≥ 9 cores in parallel (sharding).
- These count model compute only: no network, memory, batching, headroom or replicas. They are for comparing designs, not ordering hardware.

### Latency budget

![The p99 budget as a waterfall: network and parse 10 ms, user features 15, candidate search (parallel) 30, item features 20, light ranker 15, full ranker 60, value and re-rank 10, build response 15; total 175 ms with 25 ms spare under the 200 ms SLO. Right: if each parallel call is slow 1% of the time, the share of requests hitting at least one slow call is 1% for 1 call, 5% for 5, 10% for 10, 18% for 20.](attachments/c2_latency_budget.png)

- The full ranker gets the biggest slice (60 ms), because **that's where accuracy is bought**.
- The 25 ms spare covers retries and pauses no hop plans for. It is not permission for unbounded retries.

> **Why don't per-hop p99s add up to the request's p99?** Slow events land on different requests, and a fan-out waits for its *slowest* branch. With 10 parallel searches each slow 1% of the time, ~10% of requests hit a slow one: `1 − 0.99¹⁰ ≈ 9.6%`. The budget is a plan. Measure the whole request under peak load, and pass the remaining time down as each call's deadline.

**Memory:** one 64-float vector per item = `100 M × 64 × 4 B = 25.6 GB`. That fits one large machine or a few small ones.

**Decision:** a funnel with a p99 target per hop · **instead of** scoring every item · **cost:** ~3,600 cores instead of 28 million, but every stage can drop a good item.

---

## 5. Baseline, then a funnel

*In plain words: first build the dumbest feed that works (popular items), keep it forever as a fallback, then build the real thing as stages that each pass fewer items to a costlier model.*

![Baseline (Scaler): the app opens the feed, the feed service filters what the user has seen and reads a popular list (top 500 in the country, refreshed every 5 min) to return a page of 20, most popular first, the same for everyone in a country. Ruled out by the estimate: scoring every item for every request, 100M items × 13,889 requests a second, about 28 million CPU cores at peak.](attachments/c2_baseline.png)
*Diagram: Scaler ML System Design, Class 2 lecture notebook.*

**Baseline:** the most popular items in the user's country over the last day, minus the ones they've seen, precomputed every few minutes. Fast, cheap, hard to break. It's also the same for everyone, and it makes popularity bias worse over time. The in-class variant was a hand-mixed page: 5 from followed channels + 5 trending + 5 similar to recent watches + 5 random. That is already "several sources" in miniature.

**Keep the baseline twice:** as the **fallback** when models fail, and as a **candidate source** for new users.

![Two stages (Scaler): a feed request (user id, context) goes to candidate generation (cheap, high recall, about 30 ms), which searches an item index of 100 million items and passes 2,000 items to ranking (expensive, precise, about 85 ms), which returns a page of 20, best first. An item that is not retrieved can never be ranked. Each stage trades recall for time; recall lost early is lost for good.](attachments/c2_two_stage.png)
*Diagram: Scaler ML System Design, Class 2 lecture notebook.*

> **Why two stages and not one great model?** §4's arithmetic: one model over 100 M items is 28 M cores. A cheap high-recall stage plus an expensive precise stage is ~3,600. YouTube does millions → hundreds → dozens. Instagram Explore runs four stages (retrieval → first-stage ranking → second-stage ranking → final re-ranking).

**Decision:** retrieval then ranking, and keep the popular list · **instead of** one model over the catalogue, or the popular list alone · **cost:** two systems to build and tune.

---

## 6. Candidate generation

*In plain words: in 30 ms, find about 2,000 decent items out of 100 million. No single trick does that for every user, so run several cheap ones in parallel and merge them.*

| Source | Finds | Why it's there |
|---|---|---|
| **Personal** (two-tower + ANN) | Items whose vector is close to the user's | The main personalisation |
| **Following** | Recent posts from followed creators | Explicit intent; creators' audience |
| **Trending** | The baseline's popular list | Covers new users; safety net |
| **New items** | Recent uploads, searched separately | Index rebuilds every few hours; new items need a path (§9) |
| **More like the last one** | Items close to the last *long-viewed* item | Instant reaction to the current session |

Merge → drop duplicates, already-seen items, blocked creators → ~2,000.

### 6.1 The two-tower model

![Two towers (Scaler). Online, once per request: user features (recent items, topics, device, time of day) go through the user tower (a small network) to a user vector; nearest-neighbour search finds the largest dot products approximately and returns the top 1,000 candidates. Offline, every few hours: item features (text, image, creator, topic, age) go through the item tower to item vectors, stored in an index of 100 million vectors with 64 numbers each.](attachments/c2_two_tower.png)
*Diagram: Scaler ML System Design, Class 2 lecture notebook.*

- `match(u, i) = u · i = Σⱼ uⱼ·iⱼ` with d = 64.
- **It works because the item side doesn't depend on the user**, so all 100 M item vectors are computed ahead of time and only the user tower runs per request.
- **Its limit:** user and item meet only in the final dot product. A cross feature like "how often has *this user* finished *this creator's* videos?" can't be used. That's the ranker's job.
- Same split as **bi-encoder vs cross-encoder** in retrieval for LLMs ([Embeddings §4](../AI%20Engineering/Embeddings.md#4-bi-encoder-vs-cross-encoder--the-two-architectures)).

### 6.2 How the two towers are trained (beyond lecture)

*Your class question: how do a user vector built from history and an item vector built from content end up comparable at all? They're trained together, CLIP-style, so they share one space. (The instructor drew the CLIP picture on the Session 2 board for this.)*

![Two-tower training as CLIP-style contrastive learning: a batch of (user, item they engaged with) pairs forms a matrix of user-item dot products; the diagonal cells are positives and every off-diagonal cell is a free negative; each row is a softmax over all items in the batch. Popular items appear as negatives too often, so subtract log Q(item) from each logit (logQ correction).](attachments/c2_two_tower_training.png)

- **Training rows** are (user, item, engaged?) from the log, like the board's `U1,V1,1 · U1,V3,1 · U2,V4,1 · U1,V5,−1`.
- **In-batch softmax:** each user's positive item competes against every other item in the same batch, which act as free negatives. No extra sampling is needed.
- **logQ correction** (Yi et al. 2019, YouTube): popular items show up as in-batch negatives far more often than their share of the catalogue, so the model learns to push them down. Fix: `logit(u, i) − log Q(i)`, where `Q(i)` is item i's sampling probability, estimated from the stream.
- **Hard negatives** (Facebook EBR 2020): random negatives are too easy. Mixing in *hard* ones (close but not engaged) raised recall 5–8%. Training on hard negatives *alone* did worse than random; mix them, with easy ≫ hard.
- **Not matrix factorisation** ([Recommendation Systems §6](../Machine%20Learning/Recommendation%20Systems/Recommendation%20Systems.md#6-matrix-factorization)): MF learns one vector *per ID* from history, so it can't place a brand-new item. The item tower runs on content features, so a new upload gets a vector in minutes.

### 6.3 Searching 100 M vectors in 30 ms: ANN

Exact search is 69,444 cores (§4), so the search must be approximate: look at a small part of the catalogue and accept that the true best match may be in the part you skipped.

![IVF with nprobe = 2: item vectors are grouped into clusters by k-means, each with a centre. The search compares the user vector with the centres and scores only items in the 2 nearest clusters. Seven of the true top-10 neighbours are found; three are missed because they sit in a cluster that wasn't visited, giving recall@10 = 7/10. Raising nprobe raises recall and time.](attachments/c2_ivf_nprobe.png)

| | **IVF** (inverted file) | **HNSW** (graph) |
|---|---|---|
| Idea | k-means clusters offline; online, search only the nearest clusters | Each vector linked to a few neighbours; greedy walk toward the query |
| Dial | **nprobe** = clusters visited | **efSearch** = candidate paths kept open |
| Memory @ 100 M × 64-d | `4d` = 256 B/vector → **25.6 GB** | `4d + 8M` = 512 B/vector (M = 32 links) → **~51 GB** |
| Build / update | Fast rebuild; easy add | Slow to build; Faiss HNSW **can't remove vectors** |
| Failure built in | A match in an unvisited cluster is never returned | Walk can stop at a local optimum |

**The 5% in numbers (demo):** 40,000 clusters × ~2,500 items. nprobe = 2,000 → `2,000 × 2,500 = 5 M` vectors scored (5%) + 40,000 centroid comparisons.

**Recall@k** = exact top-k items returned ÷ k. Measure it before launch against exact search on a sample of real queries, then pick nprobe from the recall-latency curve.

> **Why IVF over HNSW here?** HNSW is often faster at equal recall, but it costs ~2× the memory and is slow and awkward to rebuild. That matters for an index rebuilt every few hours. Choose IVF as a trade-off for *this* rebuild cadence, not as a universal winner.
>
> **Why not chase the last few % of recall?** The ranker reorders whatever comes back, and other sources fill gaps. YouTube reported its A/B results "were not particularly sensitive to the choice of nearest neighbor search algorithm".
>
> **Why deploy tower + index as a pair?** The towers are trained together, so their vectors share one space. A new user tower against old item vectors returns candidates that are fast, error-free and close to random. The registry must version them together.

Deeper ANN internals (HNSW layers, vector DBs): [RAG §6](../AI%20Engineering/RAG.md#6-vector-databases--ann-indexing-hnsw).

**Decision:** several sources, led by a two-tower model with a Faiss IVF index, nprobe set from a measured recall curve · **instead of** HNSW (2× memory, slow rebuild), exact search, or matrix factorisation (can't place new items) · **cost:** a few % of the true best matches.

---

## 7. Ranking, value model and re-ranking

*In plain words: a small model trims 2,000 to 500. A big model scores each of the 500 four ways. A formula turns four numbers into one. Then a final pass arranges the page so it isn't 20 copies of the same thing.*

![Ranking (Scaler): 2,000 candidates from all sources go to a first-stage light ranker that keeps 500; a multi-task ranker predicts P(click), expected minutes, P(like) and P(hide); a value model combines the weighted heads into one score using weights owned by product; a re-ranker applies variety, freshness and creator rules and outputs the page of 20. The heads say what a user might do; the weights say what the business wants.](attachments/c2_ranking.png)
*Diagram: Scaler ML System Design, Class 2 lecture notebook. It labels one head "expected minutes"; the notebook and this note use P(long view).*

### 7.1 Light ranker: 2,000 → 500

- Cheap features only: user + item embeddings, their cosine, creator affinity, item age, like rate, completion rate, duration. The board example has 12 inputs, a small MLP and one relevance score (0.91).
- **How it's trained (beyond lecture, Instagram 2023):** train it to predict the *heavy ranker's* choice. The label is "is this item in the heavy ranker's top-K?", which **distils** the big model into a small one. The light ranker's job is to not drop what the heavy ranker would have picked.

### 7.2 Multi-task ranker: 500 × 4 heads

**A multi-task ranker** = one shared body, several heads (click, long view, like, hide). It sees user and item *together*, so cross features work.

> **Why one model with 4 heads, not 4 models?** Features are fetched once and the body runs once, which matters at 500 items × 13,889 req/s. Rare heads borrow strength: the hide head (1 in 1,053 impressions) learns from a body that clicks train. The cost is that heads can pull against each other. YouTube uses Multi-gate Mixture-of-Experts (MMoE) to soften that (Zhao 2019).

**Training it (from the class Q&A):** loss = sum of per-head binary cross-entropy. Each head has its own label window, and a head whose label is still pending gets its loss **masked** for that row instead of being trained on a fake 0.

### 7.3 Features and where they live

| Feature | Comes from | Freshness |
|---|---|---|
| User · item vector dot product | The two towers | Per request |
| User's taste for the item's topic | Batch job over history | Daily |
| Engaged / hidden **this session**, on that topic | Event stream (§8) | Seconds |
| Item click rate so far, popularity, age | Batch job over the log | Hours |
| Skip rate (plays abandoned within seconds) | Batch job over the log | Hours |

All of it must be read inside the 20 ms "fetch item features" hop, so it lives in the **online feature store** on **Redis** (in-memory, sub-ms reads, one batched call for ~1,730 item records). Example keys: `u:42` user taste · `i:401777` item features · `s:505` session hash · `seen:505` set of shown items. *Batch the reads.* One network call per candidate would blow the budget whatever the store. Redis and Kafka basics: [Class 3 §4–6](Data%20Pipelines,%20Training%20Data%20and%20Feature%20Design.md#4-kafka).

### 7.4 The weights decide the feed (real videos)

Same 500 real KuaiRand candidates and the same predictions (each video's real rates under random exposure stand in for the heads); only the weights or the page rule change (demo):

| Page of 20 ranked by | exp. clicks | exp. long views | exp. likes | distinct tags | value (balanced formula) |
|---|---|---|---|---|---|
| clicks only | **8.47** | 4.25 | 0.164 | 7 | 20.26 |
| balanced value model | 7.58 | 4.52 | **0.282** | 10 | **22.26** (100%) |
| + light variety rule (λ = 0.05) | 7.44 | 4.54 | 0.272 | 14 | 21.95 (98.6%) |
| + strong variety rule (λ = 0.15) | 6.96 | 4.34 | 0.293 | 16 | 21.49 (96.5%) |

- **Same candidates, same predictions: the weights alone decide what the feed rewards.** Balanced gives up ~0.9 clicks for **72% more likes**. What people press play on is not what they like.
- Expected hides are 0.000 for every page because hides are so rare. That is not evidence of zero risk.

### 7.5 Re-ranker: optimise the page, not each item

Ranking scores each item alone, but users see a page. The re-ranker applies cross-item rules:

- **Variety** (MMR-style, greedy): `adjusted = value − λ × (same-tag items already on the page)`. The light rule buys 10 → 14 tags for 1.4% of value. It's cheap insurance that earns its place when retrieval crowds one topic.
- **Freshness boost:** a small bonus for recent items that decays over a few hours.
- **Creator / fatigue rules** (Twitter's home-mixer: author diversity, feedback fatigue).
- **Hard rules** (a class question: *"if a user says not interested, never show similar?"*): yes, as a re-ranker/filter rule, e.g. suppress that creator or topic for the session. It complements the soft `−50·P(hide)` penalty. A hard rule is predictable but blunt; the penalty is graded but can lose to a big like score.
- **Exploration slot:** 1 in 20 for new or uncertain items (§10).

> **Why can't the table tell you the right λ?** Variety may bring people back next week while costing value today. Only an online test on sessions per user per week can show that.

**Decision:** light ranker → 4-head multi-task ranker → value model with product weights → re-ranker with a light variety rule; features from Redis · **instead of** one model per signal, or a page ranked by one score · **cost:** a little value on every page, and weights to keep on scale.

---

## 8. Freshness: the next page knows the last one

*In plain words: if a user hides three cooking videos and pulls to refresh, the next page must already know. So user actions flow through a stream into the feature store within seconds, and the same model reads the new inputs.*

![Two fresh paths (Scaler). User path: the app's actions (clicks, hides, watch time) go into an event stream; a worker updates session features (last 50 actions, updated in seconds), which the rankers read on the next request. Item path: when a new item is uploaded the item tower runs on upload, and its vector goes into a new-item source of recent uploads with no index rebuild needed. The re-ranker keeps 1 slot in 20 for exploration. A hide on this page changes the next one, and a new item can be shown minutes after upload.](attachments/c2_fresh_paths.png)
*Diagram: Scaler ML System Design, Class 2 lecture notebook.*

**Pipeline:** app → **Kafka** topics `events` (actions) and `impressions` (every page served, which is where labels come from) → **stream worker** → session hash `s:<user>` in **Redis** with a **30-min TTL**, so the session ends on its own → read by the rankers on the next request. Facebook: "We also need to know if Juan liked a lot of other content a minute ago." Pinterest's TransAct feeds the latest 100 actions to the ranker, combined with a daily user representation.

> **Why Kafka in the middle instead of writing straight to Redis?** A durable log lets several jobs read the same actions (session features, labels, archive), absorbs bursts, and can be **replayed** to rebuild features or labels. Reading doesn't delete; each consumer tracks its own offset. Ordering is guaranteed *within a partition*, not globally (Class 3 [§4](Data%20Pipelines,%20Training%20Data%20and%20Feature%20Design.md#4-kafka)).

**Worked example: the weights stay fixed and only the inputs change (class Q&A).** A user's history is programming. This session they skip a Python video (10% watched), then fully watch and like a paneer recipe and a dal makhani recipe.

| Session feature (Redis) | Value now |
|---|---|
| last category | cooking |
| cooking in last 3 / programming in last 3 | 2 / 1 |
| avg completion: cooking / programming | 97.5% / 10% |
| cooking liked this session / programming skipped | 2 / 1 |

The next request feeds these into the **same trained ranker**, and the garlic-naan video now outranks the Python one. **No optimizer ran.** The model's parameters didn't change; its input vector did.

> **Trap (a misconception from the class Q&A).** The correct picture: *within a session nothing is trained*. Recomputing the session features (or re-encoding the user from recent item IDs with a frozen encoder) adapts the feed with zero weight updates. **Embedding-only fine-tuning** is a separate, optional optimisation that runs on *accumulated, mature* interactions across many users. Updating shared item embeddings from one user's session would be risky. Session features adapt *within* what the model already learned; retraining (§12) teaches it new relationships. The misconception it corrects was that for short-session data "we don't train the MLP or heads, we just fine-tune the user and video embeddings".

> **Why do you still need embeddings if real-time features are so useful?** Two cricket fans, one into batting and one into bowling, can have identical coarse features: `[cricket watched 3, liked 1, skipped 1, 120 s]`. No downstream model can separate identical inputs. Learned embeddings capture the sub-genre from engagement patterns without anyone enumerating it. You can make session features richer, but in practice you combine both.

**Cost and risk:** a streaming pipeline to run, and **training-serving skew** if the session feature is computed one way online and another in training (one definition, Class 3 [§5](Data%20Pipelines,%20Training%20Data%20and%20Feature%20Design.md#5-feature-freshness-real-time-vs-batch)).

---

## 9. Cold start

*In plain words: new users have no history, so start them on what's popular plus context, and let session features take over fast. New items have no engagement, so give them a content-based vector at upload and their own retrieval path.*

| | New user | New item |
|---|---|---|
| Problem | No history → no user vector worth searching with | No engagement → ranker's strongest features (CTR, popularity) are empty |
| Retrieval fix | Regional popular list; context (language, device, time of day); interest picker at sign-up (Netflix: "an algorithmically populated set") | Item tower runs **on upload** from content (text, image, creator, topic) → vector in minutes; the **new-item source** searches recent uploads because the main index rebuilds only every few hours |
| Ranking fix | Session features personalise within a few taps | Still hard: Pinterest found new items "tend to receive lower prediction scores"; their fixes raised fresh-content engagement ~10%. Give them the exploration slot (§10) |

> **Why does a new item need both a vector *and* a slot?** The vector makes it *retrievable*. But the ranker still scores it low because its engagement features are empty. Without a reserved slot it is retrieved and then ranked out. Classic CF can't solve this at all ([Recommendation Systems §5](../Machine%20Learning/Recommendation%20Systems/Recommendation%20Systems.md#5-the-cold-start-problem)).

---

## 10. Bias and feedback loops

*In plain words: the system learns from what it showed, and shows what it learned. Left alone, that circle shrinks until it only shows a few items, and the click rate still looks fine. Explore on purpose, and correct for where things were shown.*

### 10.1 The degenerate feedback loop and the exploration budget

**Simulation (demo, real KuaiRand click rates):** 1,000 videos, only 50 had launch-week exposure, 2,000 impressions per round, 50 new videos in round 16 (five of them the best left in the catalogue).

![Left: with no exploration, the true click rate wanders between 26% and 29% for 30 rounds and items ever shown stays at 50; with 10% of impressions to random items, the click rate climbs from 28.3% to 37.3% and items shown grows from 230 to 1,048. Right, averaged over 5 runs: exploration share 0% gives 25.1% click rate, 2% gives 30.9%, 5% gives 33.0%, 10% gives 36.0%, 20% gives 36.5%. The first 2% buys half the gain; GupShup chose 1 slot in 20, about 5%.](attachments/c2_feedback_loop.png)

- **No exploration:** the system never shows anything outside the original 50. Its own CTR estimate (~28%) *matches* the true rate, so **a CTR dashboard calls it healthy**. Only coverage (stuck at 50) gives it away.
- **10% random exploration:** costs a little at first (28.3% vs 29.2% in round 1), then wins (37.3% by round 30, 1,048 items seen).
- **Sizing:** half the gain comes from the first 2%. Even 20% found only 1.6 of the 5 excellent new videos, which is **why new items get their own source** and don't rely on random exploration.
- Research agrees: such loops homogenise behaviour "without increasing utility" (Chaney 2018); the remedies are continuous random exploration and growing the candidate pool (Jiang 2019).

> **Why 5% when Kuaishou used 0.37%?** Different jobs. Kuaishou's random slice collects *unbiased evaluation data*, and a tiny slice is enough for that. GupShup's slot is for *discovery*: getting new and uncertain items enough impressions to be judged. Fill it from the new-item source plus items the ranker is unsure about. 5% is a policy to A/B test, not a proven optimum.

### 10.2 Position bias: the shallow tower

Clicks at the top mix "relevant" with "visible". Simpson's paradox shows how badly raw CTR can mislead (illustrative):

| Video | Position | Impressions | Clicks | CTR |
|---|---|---|---|---|
| A | 1 | 1,080 | 540 | 50% |
| A | 5 | 120 | 24 | 20% |
| B | 1 | 120 | 80 | 66.7% |
| B | 5 | 1,080 | 360 | 33.3% |

B beats A at *every* position, yet A's overall CTR is higher (564/1,200 = 47% vs 440/1,200 = 36.7%), only because A was mostly shown on top.

![Shallow tower (Zhao et al. 2019, YouTube): relevance features (user, video, user×video) feed the main tower, which outputs utility logit u = −1.046. Bias features (position × device) feed a tiny shallow tower, which outputs bias logit b = +1.206 at position 1 on mobile. In training they are added before the sigmoid, σ(u + b) = σ(0.160) = 54%, compared with the real click by binary cross-entropy, and backprop updates both towers. At serving the shallow tower is off (position is treated as missing) and items are ranked by σ(u) = σ(−1.046) = 26%.](attachments/c2_shallow_tower.png)

- **Training:** `P(click) = σ(u + b)`. Both towers are trained jointly on the real click label, and there is no separate "bias label". Position gets a **10% feature drop-out** so the model doesn't lean on it, and position is **crossed with device** because the bias differs by screen (Zhao 2019).
- **Serving:** "position feature is treated as missing", so you rank by `σ(u)`.

> **Trap (a misconception from the class Q&A).** The correct picture: backprop pulls `σ(u + b)` toward the **observed click label** (gradient `0.54 − 1 = −0.46` if clicked, `+0.54` if not). Nothing ever compares the training prediction with the serving one. Across millions of rows at varied positions, `b` soaks up "clicked because it was on top" and `u` keeps relevance. The 26% is a bias-adjusted score, not a guaranteed-calibrated unbiased probability, and if relevance and position are heavily confounded the split isn't clean. The misconception was that backprop pulls the 54% training prediction toward the 26% serving one.

The KuaiRand sample has no slot positions, so the lecture covers this conceptually; fuller corrections come in the search-ranking case study.

### 10.3 IPS: undo your own downsampling

Likes are ~1% of impressions, so you keep all positives and only 1% of negatives to save compute. That changes the label distribution.

![Inverse propensity scoring. Full log: 100 positives, 9,900 negatives, like rate 1.00%. Keep 1% of negatives (train on 199 rows): 100 positives, 99 negatives, like rate 50.25%. Same 199 rows with IPS weights 1 and 100: positives 100 × 1, negatives 99 × 100 = 9,900, like rate back to 1.00%.](attachments/c2_ips.png)

```
w_i = 1 / P(row i was kept)          → positives: 1/1 = 1, negatives: 1/0.01 = 100
loss = Σ w_i · BCE(ŷ_i, y_i) / Σ w_i   (weight the loss; don't duplicate rows)
```

```python
weights = torch.where(labels == 1, 1.0, 100.0)
loss = (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * weights).sum() / weights.sum()
```

> **Why does this matter for a feed specifically?** The value model multiplies `P(like)` by 20. Train on downsampled data without IPS and `P(like)` comes out ~50× too high, so the like weight silently acts like ~1,000 and wrecks the exchange rates from §2. *Caveat:* the propensity in the weight must be the probability of the selection you're correcting. Here that's your own sampling; for exposure or position bias it's the chance the item was shown or examined.

| | IPS | Shallow tower |
|---|---|---|
| Mechanism | Re-weight rows by `1/propensity` | Add a learned bias logit |
| Propensity | Must be known or estimated separately | Learned jointly, no random data needed |
| At serving | Use the corrected model as is | Drop the bias tower (position = missing) |

### 10.4 Popularity bias, closed loop

Popular → more impressions → more labels → confident high scores → more impressions. The counter-measures are all elsewhere in the design: exploration slot (§10.1), new-item source (§9), logQ correction in retrieval training (§6.2), variety rule (§7.5), and **creator-exposure share as an A/B guardrail** (§12).

---

## 11. Embedding tables at scale

*In plain words: one 64-number vector per user, item or creator ID adds up to tens of GB. Give popular IDs their own row and let the long tail share rows through a hash.* (Session 4 Q&A; beyond the main notebook.)

![Frequency-based embedding hashing: creators sorted by interaction count; the top three (creator 7, 3, 12) get their own dedicated embedding rows; long-tail creators (104, 108, 112, 205, 301) are mapped by hash(ID) mod B into shared buckets, so creators 104 and 112 share a row and a gradient for 104 also moves 112. 100M IDs × 64 × 4 B = 25.6 GB versus 1M dedicated + 1M buckets = 2M rows = 512 MB, 50× smaller, parameters only.](attachments/c2_embedding_hashing.png)

```
Full table:   100 M IDs × 64 × 4 B = 25.6 GB
Hybrid:       (1 M dedicated + 1 M hash buckets) × 64 × 4 B = 512 MB   → 50× smaller (parameters only; optimizer state extra)
```

- **Win:** far less memory, and tail IDs that would get almost no gradient share a row that gets trained more often.
- **Cost:** collisions. Unrelated IDs share a row, so their gradients interfere and you lose precision. A shared ID row doesn't make two users identical, though: their other features and histories still differ.
- **Counterpoint (beyond lecture):** ByteDance's **Monolith** went the other way, with a *collisionless* hash table plus frequency filtering and expiring stale embeddings, because collisions hurt quality as new IDs keep arriving. Choose hashing for memory; choose collisionless when ID-level precision is the product.

---

## 12. Metrics, tests and retraining cadence

*In plain words: offline numbers tell you what's worth testing. A user-split A/B test tells you what ships. Each part retrains as often as its data goes stale.*

### 12.1 Offline checks per stage

| Stage | Offline metric | What it misses |
|---|---|---|
| ANN search | Recall@k vs exact search | Whether the exact top-k was any good |
| Retrieval | Did candidates include the item engaged with next? | Items the old system never showed |
| Ranker heads | AUC, log loss, calibration per head | How heads combine on a page |
| Page | NDCG@k (graded relevance, top-weighted) | Long-term effects like variety |

All of these run on logs the *old* system produced, so they carry §3's biases: a new ranker that would show different items is judged on a log that never tried them. YouTube: live A/B results "are not always correlated with offline experiments". Netflix said the same. **Offline checks are the release gate and a filter for what to test.** Metric definitions: [Embeddings §7](../AI%20Engineering/Embeddings.md#7-evaluating-retrieval--precision-recall-mrr-ndcg).

### 12.2 A/B testing a ranking change

| Choice | GupShup's answer | Why |
|---|---|---|
| **Unit** | Split by **user** (hash of user ID), never by request | Each person sees one consistent feed |
| **Decision metric (OEC)** | Sessions per user per week | Measurable in weeks, tied to "people come back" |
| **Guardrails** | p99 latency · hide rate · share of creators seen | Protect speed, experience, creator side |
| **Duration** | ≥ 1 week, longer if novelty may wear off | Covers the weekly cycle |
| **Logging** | Arm on every impression | Attribute outcomes to a version |

- Expect most ideas to fail: "Only one third of the ideas tested at Microsoft improved the metric(s) they were designed to improve."
- **The feed-specific trap: shared logs.** Both arms' clicks go into one log, and the *next* model for both trains on it, so treatment leaks into control. For long tests, train each arm's model on its own traffic.
- Sample size: later in the course.

### 12.3 Retraining cadence: one clock per part

| Part | Cadence | Why |
|---|---|---|
| Session features | Seconds | They describe the current visit |
| New-item vectors | On upload | A new item needs a vector to be found |
| Two towers + main index | Every few hours | Rebuilding 100 M vectors takes time; ship as a pair |
| Multi-task ranker | Daily, + hourly fine-tuning | Trends move within a day (Instagram fine-tunes "every hour as soon as we have new data") |
| Value-model weights | When product decides | A choice, not a fit |

- Evidence that freshness pays: Facebook ads saw ~1% better prediction loss going weekly → daily. ByteDance's Monolith pushes some updates at minute level.
- **Choose empirically:** train on day 1, test on days 2, 3, 4… and watch how fast quality decays.
- **Pause retraining when labels stop arriving.** Re-running a job doesn't make stale data fresh.

> **Why does the ranker need to retrain so fast?** (a Session 4 question) Trends, new creators and new items change *what* engages within hours. Session features adapt the inputs, but only retraining teaches the ranker new relationships, e.g. that a new meme format now gets likes.

---

## 13. Serving, failures and monitoring

*In plain words: give every step a deadline and a plan B, and watch how often plan B is used, because a fallback hides failure from users and from error-rate charts.*

- **Deadline per hop** from §4's budget. The full ranker's p99 target is 60 ms, so give it an 80 ms hard deadline, then **serve the light ranker's order**. Retrieval misses its deadline → **serve the trending list**. A local deadline must still fit the request's remaining budget.
- **A dependency fails two ways:** dead (refused at once) or **hung** (every call waits its full deadline). *A hung dependency costs more than a dead one, and its deadline sets your latency.* Never use library default timeouts.

| Failure | How you notice | What the system does |
|---|---|---|
| Multi-task ranker slow / down | p99 per hop, **fallback share** | Light ranker's order |
| Feature store slow / down | Error rate, fetch latency | Default features, or popular list |
| Index rebuild failed | **Index age**, new-item exposure share | Keep the old compatible index, alert |
| **User tower ≠ index version** (silent) | Retrieval recall drops, **no errors** | Deploy / roll back only as a pair |
| Feed narrows | Distinct items & creators shown per day | Raise exploration, check retrieval coverage |
| Labels stop arriving | Age of newest training example | Pause retraining, fix ingestion |
| Event stream falls behind | Kafka consumer **backlog**, feature age | Rank on batch features until it catches up |

**Tools:** **Prometheus** scrapes service metrics every few seconds as time series; **Grafana** draws dashboards. Core panels: p99 per hop · fallback share · stream backlog · index age · coverage. Every panel needs a threshold, an owner and an action. Alerting design comes in the monitoring class; also see Class 1 [§7](Foundations%20of%20ML%20Systems%20in%20Production.md#7-failure-modes--monitoring).

---

## 14. Decision log and open risks

| Decision | Instead of | What it costs |
|---|---|---|
| A funnel with a p99 target per hop | Scoring every item | Good items dropped early are lost |
| Several sources; two towers; IVF in Faiss | Exact search, HNSW, MF | A few % of the true best matches; index upkeep |
| Multi-task ranker + value model | Ranking by clicks; one model per signal | Weights to choose and keep on scale |
| Re-ranker with variety + an exploration slot | A page of top scores | A little value on every page |
| Session features via Kafka → Redis | Batch-only features | A streaming pipeline; skew risk |
| A user-split A/B test per change, ≥ 1 week | Shipping on offline wins | Weeks per change; most fail |
| A deadline and a fallback per hop | Default timeouts | A degraded page; alerts to tune |

**Open risks (write them down too):** label bias flatters the old system offline · incomplete label windows · training-serving skew on session features · A/B arms training on each other's clicks · silent failures (a stale stream, a fallback, a mismatched index all serve full pages).

> **Lecture's closing question: "Which decision would you revisit first if the catalogue grew 10×?"** My answer, not the lecture's: the search. It is already 95% of compute, the index goes from 25.6 GB to 256 GB (sharding, maybe compressed vectors), and rebuild time grows, so revisit IVF's nprobe, the index type and the rebuild cadence before touching the rankers.

---

## 15. The why-chain: rebuild the design from memory

*Read top to bottom. Each line is the number or fact that forces the next decision.*

1. **40 M × 10 / 86,400 × 3 = 13,889 req/s**, and 100 M items → scoring everything = 28 M cores → **funnel**.
2. Funnel needs cheap recall over 100 M → **item vectors precomputed** → **two-tower** (item side doesn't depend on the user).
3. Exact dot product over 100 M = 69,444 cores → **ANN**; rebuilt every few hours + memory → **IVF**, nprobe from a measured recall curve.
4. One method can't serve everyone → **5 sources** (personal, following, trending, new, more-like-last) → ~2,000.
5. 2,000 × heavy model too slow → **light ranker** distilled from the heavy one → 500.
6. Clicks breed clickbait (A 1.00 vs B 2.75) → **4 heads + value model**; rare hides (1 in 1,053) → **one shared body**.
7. Weights are exchange rates (1 like = 10 long views) → **product owns them**; scale drift → **calibration in the release gate**.
8. A page is seen as a whole → **re-ranker** (variety 10 → 14 tags for 1.4% value, freshness, hard rules).
9. Hide 3 cooking videos → next page must know → **Kafka → worker → Redis session hash (TTL 30 min)**.
10. Labels arrive late (75% of finishes at 1 min) → **window per head; mask pending labels**.
11. Log = what we showed → **selection / position / popularity bias** → random slice, shallow tower, IPS, logQ.
12. No exploration = 50 items forever with a healthy CTR → **5% exploration slot + new-item source**; watch **coverage**.
13. Offline evals run on biased logs → **user-split A/B test**, OEC = sessions/user/week, guardrails, ≥ 1 week.
14. Data goes stale at different speeds → **one cadence per part** (seconds → on upload → hours → daily → product).
15. Parts fail, some silently → **deadline + fallback per hop**, alert on fallback share; **tower + index ship as a pair**.

---

## 16. Design-any-feed template

*Use this to design a new recommender (shopping, news, jobs, music) from a blank page. Fill each blank with a number or a decision, then write the decision log.*

**1. Clarify** (write every answer as an assumption)
- [ ] Catalogue size ___ · new items/day ___ · how fast must a new item be findable? ___
- [ ] Users/day ___ · requests per user ___ · peak factor ___ → peak req/s = ___
- [ ] One response = ___ items · p99 budget ___ ms for which service boundary? ___
- [ ] What's logged per impression? → which positive and negative labels exist?
- [ ] Business goal → online metric (OEC) → per-head offline metrics. Guardrails?
- [ ] Out of scope (moderation, ads, payments)?

**2. Objective**
- [ ] Heads to predict (≥ 1 negative signal) ___ · value formula ___ · who owns the weights?
- [ ] Label window per head (P95 delay from mature logs) ___

**3. Size it**
- [ ] `cores = req/s × items × time/item` for "score everything" vs each funnel stage
- [ ] Per-hop p99 budget; leave 10–15% headroom; fan-out tail check
- [ ] Index memory = `N × d × 4 B` (× ~2 for HNSW)

**4. Funnel**
- [ ] Baseline (popular / rules): keep it as fallback + cold-start source
- [ ] Candidate sources (personal ANN, social, trending, fresh, item-to-item) → target count ___
- [ ] Two-tower training: in-batch negatives, logQ correction, hard-negative mix
- [ ] ANN type + dial from a recall@k vs latency curve; rebuild cadence; tower+index versioned together
- [ ] Light ranker (distilled) → ___ ; heavy multi-task ranker → heads; features + freshness + store
- [ ] Re-ranker rules: variety, freshness, business/hard rules, exploration slot ___ %

**5. Freshness, cold start, bias**
- [ ] Session features: event log → stream worker → online store, TTL ___
- [ ] New user path · new item path (content vector on upload + own source + slot)
- [ ] Random/exploration slice for unbiased eval; position correction (shallow tower / IPS); IPS for any downsampling
- [ ] Coverage + creator-exposure metrics on the dashboard

**6. Test and run**
- [ ] Offline release gate per stage (recall@k, AUC / log loss / calibration, NDCG)
- [ ] A/B: user split, OEC, guardrails, ≥ 1 week, arms train on their own traffic
- [ ] Retraining cadence per part
- [ ] Deadline + fallback per hop; dashboards: p99 per hop, fallback share, backlog, index age, coverage
- [ ] Decision log + open risks

---

## Sources

Lecture: Scaler ML System Design, Class 2 "Personalised Recommendation and Feed Ranking" notebook and post-read; Session 2 (30 Nov 2026) and Session 4 (7 Dec 2026) handwritten pages; class Q&A. Data: [KuaiRand](https://kuairand.com/) (Gao et al., CIKM 2022, CC BY-SA 4.0).

Primary sources behind the design:
- Covington et al., [Deep Neural Networks for YouTube Recommendations](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) (2016): two stages, watch time over clicks
- Yi et al., [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/) (2019): two towers, in-batch negatives, logQ correction
- Zhao et al., [Recommending What Video to Watch Next](https://doi.org/10.1145/3298689.3346997) (2019): multi-task (MMoE) ranking, shallow tower
- Meta, [Scaling the Instagram Explore recommendations system](https://engineering.fb.com/2023/08/09/ml-applications/scaling-instagram-explore-recommendations-system/) (2023): 4-stage funnel, first-stage distillation, value model, hourly fine-tuning
- Huang et al., [Embedding-based Retrieval in Facebook Search](https://arxiv.org/abs/2006.11632) (2020): hard-negative mining
- [Faiss: Guidelines to choose an index](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index): IVF nprobe, HNSW efSearch and memory
- Twitter, [the-algorithm-ml heavy ranker](https://github.com/twitter/the-algorithm-ml/blob/main/projects/home/recap/README.md): published value-model weights (Apr 2023)
- Chaney et al. [(2018)](https://arxiv.org/abs/1710.11214) and Jiang et al. [(2019)](https://arxiv.org/abs/1902.10730): feedback loops
- Liu et al., [Monolith](https://arxiv.org/abs/2209.07663) (2022): collisionless embeddings, minute-level updates
- Kohavi, Tang and Xu, [Trustworthy Online Controlled Experiments, ch. 1](https://experimentguide.com/wp-content/uploads/TrustworthyOnlineControlledExperiments_PracticalGuideToABTesting_Chapter1.pdf): OEC and guardrails
