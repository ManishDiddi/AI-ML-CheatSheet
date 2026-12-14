# Data Pipelines, Training Data and Feature Design

> **ML System Design · Class 3 · production cheatsheet, written for a first pass.** How data gets from a user's tap to a model's input, and how to turn it into training rows and features without fooling yourself. New to this? Read [Key words](#key-words-in-plain-english) first, then [the big picture](#0-the-big-picture). Every section opens with an *In plain words* line.
> Builds on: [Foundations of ML Systems in Production](Foundations%20of%20ML%20Systems%20in%20Production.md) (moment of prediction, labels, competing objectives)
> *Sources: the Class 3 handwritten notes, the two Kafka notebooks, and a class Q&A worked over the lecture notebook. Numbers marked **(demo)** come from the lecture notebook's examples: **GupShup**, a made-up short-video app (40 M users, 100 M videos), and **KuaiRand**, a public short-video feed dataset. They illustrate a rule; they are not benchmarks. The diagrams were drawn for this note.*

**Contents:** [Core rules](#core-rules) · [Key words](#key-words-in-plain-english) · [0. Big picture](#0-the-big-picture) · [1. Metric trees](#1-start-from-the-metric) · [2. Client vs server data](#2-where-the-data-comes-from) · [3. Batch vs streaming](#3-moving-data-batch-vs-streaming) · [4. Kafka](#4-kafka) · [5. Feature freshness](#5-feature-freshness-real-time-vs-batch) · [6. Storage tiers](#6-storage-tiers) · [7. Training data](#7-building-training-data) · [8. Feature design](#8-feature-design) · [9. Ranking weights & bandits](#9-combining-predictions-and-tuning-the-weights) · [Checklist](#pipeline-checklist)

---

## Core rules

1. **Decide the metric first, then log every event it needs.** You can't compute a metric, or train on a label, that you never logged.
2. **Log impressions, not just clicks.** A click rate needs the "shown but not clicked" rows. Without them you have no negatives.
3. **Client events say what the user tried. Server events say what actually happened.** Join them on a shared request ID and keep the unmatched rows.
4. **Put a durable log (Kafka) between the services that create events and the jobs that use them.** Each side can then change, fail or replay without breaking the other.
5. **Choose each feature's freshness by measuring it.** Real-time costs more. Pay for it only where staleness measurably hurts. (Demo: a 5-minute batch kept most of the gain of a live stream.)
6. **Store data in the cheapest tier its reader can tolerate, and never throw away raw events.** They are how you fix a bad feature and rebuild training data.
7. **Build training rows with point-in-time joins.** Use each feature as it was at the moment of prediction. Anything later is leakage.
8. **One feature definition for training and serving.** Two implementations of the "same" feature means training-serving skew.
9. **Split train and validation by time, not at random.**
10. **Keep business priorities out of the model.** Predict each outcome, combine them with weights the business owns, and test weight settings on live traffic.

---

## Key words in plain English

| Word | Plain meaning | Example |
|---|---|---|
| **Event** | A record that something happened, with a timestamp and IDs | `{user: 644, video: 2051, like: 1, ts: 10:30:00}` |
| **Impression** | An item was *shown* to a user, whether or not they acted on it | Video 2051 appeared in user 644's feed at position 3 |
| **Data pipeline** | Automated steps that move and reshape data from where it is created to where it is used | App → Kafka → feature job → feature store → model |
| **Batch processing** | Process a large pile of stored data on a schedule | A nightly job computes each user's 30-day favourite topics |
| **Stream processing** | Process each event as it arrives | "Clicks in the last 10 minutes" is updated within seconds |
| **Feature** | One input the model uses | A user's click rate over their last 20 impressions |
| **Label** | The answer the model learns to predict | Did the user click? (1 or 0) |
| **Freshness / staleness** | How old a feature value is when the model reads it | Refreshed nightly, so up to 24 h stale |
| **Feature store** | A system that computes each feature once and serves the same values to training and to live predictions | Feast; SageMaker Feature Store (MLOps course, lectures 15–16) |
| **Online / offline store** | The latest value for fast lookups (Redis) vs. the full history for training (S3, a warehouse) | |
| **Kafka** | A durable, ordered log of events that many programs write to and read from independently | §4 |
| **Training-serving skew** | The model sees a feature computed one way in training and another way in production | [The two-cooks bug](../Machine%20Learning/Production%20ML%20Systems/The%20Model%20Is%20Only%205%25.md) |
| **Leakage** | Training uses information that wouldn't exist at prediction time | A feature that already counts the click you're predicting |
| **Parquet** | A compressed file format that stores data column by column, so it's cheap to keep and fast to scan | `events/year=2026/month=12/day=02/part-0001.parquet` |
| **Redis** | An in-memory key-value database. Very fast reads, expensive per GB | `user:644 → {click_rate_last_20: 0.40}` |
| **S3** | Amazon's object storage. Very cheap per GB, built for large bulk reads | |
| **North Star metric** | The one number that best tracks the value users get from the product | Instagram: daily active users |

---

## 0. The big picture

*In plain words: a user's tap becomes an event, the event goes into a shared log, and two paths read it. A fast path keeps the latest features fresh for the live model. A slow path keeps everything cheaply so you can train and fix things later.*

![Pipeline overview: the phone app and backend services produce events into Kafka. A stream processor updates Redis (hot online features) within seconds, and model serving reads Redis to rank the feed. An archiver writes every raw event to S3 (cold), where nightly batch jobs build long-window features (loaded into Redis) and training datasets (train, then deploy). The ranked feed produces new events, closing the loop.](attachments/c3_pipeline_overview.png)

Follow one "like" from user 644 through the GupShup feed (demo):

1. The **app** emits a client event (`liked video 2051`). The **backend** emits server events (`video 2051 served`).
2. Both are **produced** into **Kafka**, which keeps them in order and holds them for days.
3. The **stream processor** reads the event and updates `click_rate_last_20` for user 644 in **Redis** within seconds.
4. Separately, the **archiver** reads the same event and appends it to Parquet files in **S3**.
5. **Nightly batch jobs** read months of S3 data. They compute slow features (30-day favourite topics), load them into Redis, and build **training datasets**.
6. **Model serving** reads all of user 644's features from Redis in milliseconds and ranks the next feed. The user reacts, which creates new events.

Each section below zooms into one box.

---

## 1. Start from the metric

*In plain words: before you build any pipeline, decide which numbers you will judge the product by. Those numbers decide which events you must log.*

![Two metric trees. Instagram's North Star, daily active users, splits into content consumption (watch time, reels watched, session duration, completion rate), engagement (likes, comments, shares, saves, DMs), content creation (posts, reels and stories created, active creators) and retention (D1, D7, D30 retention, sessions per user). Uber's North Star, weekly successful completed rides, splits into rider demand, driver availability, matching efficiency and ride completion.](attachments/c3_metric_trees.png)

- **North Star (level 1):** one number that tracks the value users get. Instagram uses daily active users (DAU). Uber uses weekly successful completed rides.
- **Drivers (level 2):** numbers a single team can move directly, and that push the North Star. Uber's are rider demand, driver availability, matching efficiency and ride completion. Rider demand is tracked **per area**, because a city-wide average hides empty neighbourhoods.
- **Why this belongs in a data lecture:** every leaf is an event your pipeline must capture, with a timestamp and IDs. Completion rate needs a "video finished" event. D7 retention needs each user's active dates. Pickup ETA needs both the predicted and the actual pickup time.
- **Model labels come from the same leaves.** A feed model predicts P(click), P(long view), P(like) and P(hide), which are level-2 behaviours. The North Star is what you hope they move. (Class 1 §5 covers that chain of bets.)
- **Pair every main metric with a guardrail** that the model could hurt: hides, reports, cancellations. A feed tuned only for clicks fills up with clickbait (§9).

*Fixed from the handwritten page: rider demand is measured with active **riders**. The page lists "active drivers" under both rider demand and driver availability.*

---

## 2. Where the data comes from

*In plain words: the app records what the user did on screen. The servers record what the business actually did. You need both, glued together by shared IDs.*

![A client event (add_to_cart_clicked, user U101, product P204, request_id R101, 10:30:00.100) and a server event (cart_updated, same user, product and request_id, price 2999, status success, 10:30:00.280) meet in a full outer join on request_id, producing one combined record: clicked, cart updated, price 2999, 180 ms from tap to confirmation.](attachments/c3_client_server_join.png)

| | Client-side events | Server-side events |
|---|---|---|
| Recorded by | The phone app or browser | Backend services and databases |
| Captures | Behaviour and intent: searches, scrolls, dwell time, clicks, what was on screen | Outcomes: cart updated, payment authorised, order created, which items were served |
| Reliability | **Lossy and late.** Events are dropped when the app is killed, offline or blocked, uploaded in batches, and stamped by device clocks that can be wrong | **Authoritative,** but blind to anything that happened only on screen |
| Typical use | **Features** (what the user is interested in right now) | **Labels** (a confirmed purchase) and the source of truth for money |

Clicking "Place order" is a client event (intent). The order being created is a server event (outcome).

**Rules:**
- **Every event carries the same IDs:** `user_id`, `session_id` and a `request_id` that is created once and passed through every service.
- **Join with a full outer join, so unmatched rows survive.** A client row with no server match means the action failed. A server row with no client match means the client event was lost. Both are worth counting.
- **Record two timestamps:** the device time and the time the server received the event. Order events by server time.
- **Log every impression:** what was shown, at which position, by which model version. Impressions are your negatives (shown, not clicked), the denominator of every rate, and the only way to correct for **position bias** (items at the top get clicked more just because they are at the top).
- **Before vs after:** behaviour recorded *before* the moment of prediction can be a feature. A confirmed outcome *after* it is the label.

---

## 3. Moving data: batch vs streaming

*In plain words: batch is doing the laundry once a week. Streaming is washing each item the moment it gets dirty. Most companies do both.*

| | Batch | Streaming |
|---|---|---|
| How | Process stored data on a schedule (hourly, nightly) | Process each event within seconds of it arriving |
| Freshness | As old as the time since the last run | Seconds |
| Cost and effort | Cheaper and simpler. A failed run can just be rerun | Always-on jobs, on-call support, harder to backfill and test |
| Typical tools | SQL in a warehouse, Spark, scheduled by Airflow | Kafka plus Flink, Spark Structured Streaming or Kafka Streams |
| Use for | Long windows: 30-day habits, lifetime value, embeddings, training sets | Short windows: this session's clicks, transactions in the last 10 minutes |

- **Most production systems run both paths** and give the model both kinds of feature. That is the design in §0. It is often called a **lambda architecture**. Running everything as streams, and replaying the log when you need history, is the **kappa architecture**.
- **Start with batch.** Move a feature to streaming only when a staleness test (§5) shows it is worth it.

---

## 4. Kafka

*In plain words: Kafka is a shared notebook that is only ever appended to. Producers write new lines at the end. Each reader keeps their own bookmark and reads at their own speed. Reading doesn't erase anything. The notebook is split into several parts (partitions), so many people can write and read at once.*

![Kafka anatomy: a producer sends an event with key U101. The partitioner computes hash of the key mod 3 and picks partition 1, where the event is appended at offset 4. The topic click-events has three partitions, each on its own broker, with numbered offsets. Consumer group A (recommendations) has three consumers, one per partition. Consumer group B (archiver) has one consumer that reads all three partitions.](attachments/c3_kafka_anatomy.png)

| Term | What it is |
|---|---|
| **Event (record)** | A key (optional, e.g. `U101`), a value (the payload as bytes, often JSON) and a timestamp |
| **Topic** | A named stream of related events, e.g. `click-events`, `orders` |
| **Partition** | One ordered, append-only slice of a topic. A topic has several so that reads and writes run in parallel |
| **Offset** | An event's position inside its partition: 0, 1, 2, … It is unique only within that partition |
| **Broker** | One Kafka server that stores partitions and answers requests. A **cluster** is several brokers |
| **Replication factor** | How many brokers hold a copy of each partition. Use 3 in production. The demo used 1 because it had a single broker |
| **Producer** | Any program that writes events, e.g. the app's backend |
| **Partitioner** | The logic in the producer that picks the partition for each event |
| **Consumer** | A program that reads events, e.g. the recommendation feature job |
| **Consumer group** | Consumers that share the work of reading a topic. They are named by a `group.id` |
| **Committed offset** | A group's bookmark: the **next** offset it will read in each partition |
| **Retention** | How long Kafka keeps events (7 days by default, configurable). Events are deleted by age or size, never by being read |

**Why put Kafka in the middle** instead of having services call each other directly:
- **Decoupling.** Producers don't know who reads. You can add a new consumer, such as a fraud model, without touching the app.
- **Buffering.** A traffic spike or a slow consumer doesn't drop events. They wait in the log.
- **Replay.** A new or fixed job can re-read days of history from offset 0.
- **Many readers, one copy.** Recommendations, analytics and the archiver all read every event independently.

**Partitioning:**
- **With a key:** `partition = hash(key) mod number_of_partitions`, so the same key always lands in the same partition. That keeps **one user's events in order**.
- **Without a key:** events are spread across partitions for balance. The exact method depends on the client library.
- ⚠️ **Order is guaranteed only within a partition,** never across the whole topic.
- ⚠️ **Hot keys:** a celebrity account or a bot sends one key's traffic to one partition, which then falls behind while the others sit idle.
- ⚠️ **Adding partitions later changes `mod N`.** Keys then move to different partitions, and per-key order breaks at that moment. Choose the partition count up front with room to grow.

**Consumer groups:**
- **Within a group, each partition goes to exactly one consumer.** The demo had 2 partitions and 2 consumers, and each consumer got one partition.
- **The number of partitions caps a group's parallelism.** Add a 3rd consumer to a 2-partition topic and it sits idle.
- **Different groups are independent.** Each keeps its own offsets, so both get every event.
- When consumers join or leave, Kafka **rebalances** (reassigns partitions). Reading pauses briefly while it does.

**Offsets and commits (where data gets lost or duplicated):**

| Commit when | If the consumer crashes in between | Called |
|---|---|---|
| **After** processing (what the demo does) | The event is processed **again** on restart | At-least-once |
| **Before** processing | The event is **lost** | At-most-once |

- **Use at-least-once, and make the processing idempotent** (safe to repeat). For example, write results keyed by the event ID so a duplicate overwrites itself instead of being counted twice. True exactly-once needs Kafka transactions.
- `enable.auto.commit=False` + `consumer.commit(message)` after processing gives you control of the timing. The commit stores **offset + 1**: after processing offset 2, the group's bookmark is 3.
- `auto.offset.reset="earliest"`: a **new** group with no bookmark starts from the oldest retained event. `"latest"` would skip the history.

**The class demo** (single local broker in Docker, Python `confluent-kafka` client):

```bash
docker run -d --name kafka-demo -p 127.0.0.1:9092:9092 confluentinc/confluent-local:8.4.1
pip install confluent-kafka
```

```python
from confluent_kafka import Producer, Consumer
import json

conf = {"bootstrap.servers": "localhost:9092", "broker.address.family": "v4"}  # v4: skips the IPv6 "connection refused" noise

producer = Producer(conf)
event = {"event_type": "video_published", "video_id": "jNQXAC9IVRw", "title": "Me at the zoo"}
producer.produce("video-events", key="CAM-001", value=json.dumps(event))   # value goes over the wire as bytes
producer.flush()                       # wait until delivered; returns how many are still queued (0 = all sent)

consumer = Consumer({**conf, "group.id": "video-processing-group",
                     "auto.offset.reset": "earliest", "enable.auto.commit": False})
consumer.subscribe(["video-events"])   # Kafka assigns partitions when you poll
msg = consumer.poll(1.0)               # None = nothing arrived within 1 s
if msg is not None and not msg.error():
    print(json.loads(msg.value()), msg.partition(), msg.offset())
    consumer.commit(message=msg, asynchronous=False)   # commit AFTER processing
consumer.close()                       # leaves the group; the topic keeps its events
```

The demo's first run: 6 orders sent to 2 partitions came back as offsets 0, 1, 2 in **each** partition, so after the commits the group's bookmark is 3 in both. Modern Kafka runs in **KRaft mode** with no ZooKeeper (Kafka 4.0 removed ZooKeeper entirely), which is why one container is enough. In production, use a schema format such as Avro or Protobuf with a schema registry instead of free-form JSON, so a renamed field can't silently break every consumer.

---

## 5. Feature freshness: real-time vs batch

*In plain words: a feature computed last night describes who the user was last night. Whether that matters depends on how fast the thing it measures changes.*

**The question is never "is real-time faster?" It is "do fresher features improve predictions enough to pay for the streaming system?"**

**Three cases from class:**

| Case | Feature | What staleness does | Verdict |
|---|---|---|---|
| **Fraud** | Transactions in the last 10 minutes | With a 10-minute batch, a burst starting just after a run is invisible until the next run: a **missed** fraud. Later, the stale count can still be high after the burst has ended: a **false alarm** | Real-time, per event |
| **Recommendations** | Share of electronics in the user's last 10 clicks | A reader who suddenly starts shopping for headphones keeps getting books until the next batch run | Real-time or near it |
| **Average rating** | Mean rating over all reviews | 10,000 reviews at 4.5, then 20 new 1-star reviews: the mean moves to **4.493**. Batch is fine | Daily batch |

The rating case has a twist: give the same 20 one-star reviews to a **new** product with 10 reviews at 4.5, and its mean falls to `(10×4.5 + 20×1) / 30 = 2.17`. **Freshness needs can differ by entity, not just by feature.** New items and new users need fresher values than established ones.

**Measured on real data (demo, KuaiRand, evaluated on the last 4 days):**

![Bar chart of ranking AUC for the same click-rate feature refreshed at different speeds: fresh stream 0.716, stream 1 minute behind 0.709, batch every 5 minutes 0.710, stream 5 minutes behind 0.694, hourly batch 0.667, daily batch 0.640.](attachments/c3_freshness_auc.png)

| Feature | Fresh stream | 5-min batch | Daily batch |
|---|---|---|---|
| Click rate, **last 20 impressions** (short-term) | 0.716 | 0.710 | 0.640 |
| **Combined:** yesterday's all-history click rate + recent click rate | 0.731 | 0.726 | ≈ 0.70 (implied by the 83% below) |

- **Short-term features lose much of their value when stale:** −0.076 AUC from fresh to daily. That is a large drop for ranking.
- **A 5-minute batch kept about 83% of the improvement** that the fresh stream had over the daily batch (combined feature). Near-real-time was close to real-time at a fraction of the effort.
- A stream that runs 5 minutes behind (0.694) did *worse* than a batch every 5 minutes (0.710). This is likely because a 5-minute batch is 0–5 minutes stale (2.5 on average), while a lagging stream is always 5 minutes stale. **Lag in a streaming job costs as much as a slower schedule.**
- **Long-term + short-term beat either alone** (0.731 > 0.716).
- **How to choose:** plot your metric against staleness for each important feature, then pick the cheapest refresh rate that is still on the flat part of the curve.

**Typical cadences** (examples, not rules; measure your own):

| Update in real time (seconds, per event) | Update in batch (daily, weekly) |
|---|---|
| This session's clicks and hides | Average historical rating |
| Transactions in the last 10 minutes | Favourite categories over 30 days |
| Items added to the cart today | Average order value over 90 days |
| Product views in the last 5 minutes (trends) | Customer lifetime value |
| Recent failed logins | Content embeddings (recompute when the item or the model changes) |
| | Customer segments |

**Real-time features capture what the user wants right now. Batch features capture who they are.** The model uses both, and batch values are loaded into the same online store, so serving reads everything from one place.

---

## 6. Storage tiers

*In plain words: like a kitchen. The counter holds what you need this second (small, expensive space). The fridge holds this week's food. The freezer in the basement holds everything else, cheaply.*

![Three storage tiers. Hot is Redis in memory: the latest feature values, read by the model in milliseconds, 360 GB at 11.29 dollars per GB-month, 4,064 dollars a month. Warm is Kafka or a warehouse: 90 days of raw events, read by stream jobs and analytics, 28.8 TB at 0.023 dollars per GB-month, 662 dollars a month. Cold is S3: 2 years of raw events in Parquet, read by training jobs, 233.6 TB at 0.004 dollars per GB-month, 934 dollars a month.](attachments/c3_storage_tiers.png)

| | Hot | Warm | Cold |
|---|---|---|---|
| Holds | **Latest** feature values per user and item | Recent raw events | **All** raw events |
| Example | Redis | Kafka, a data warehouse | S3, Glacier |
| Main reader | Live model (one key at a time, milliseconds) | Stream jobs, analytics, replays | Training and backfills (huge bulk scans) |
| Kept for | Only the current value | Days to months | Years |
| Cost per GB | Highest | Medium | Lowest |

**The tier is chosen by who reads the data and how,** not just by how old it is.

**The GupShup numbers (demo; the prices are the notebook's assumptions, per GB-month):** Redis $11.29, S3 Standard $0.023, S3 Glacier Instant Retrieval $0.004. That makes Redis **491×** pricier than S3 Standard and **2,823×** pricier than Glacier.

```
Hot   40M users × 2 KB + 100M items × 1 KB = 180 GB, × 2 copies = 360 GB     → $4,064/month
Raw   8B events/day × 200 B = 1.6 TB/day  → 320 GB/day after 5:1 compression
Warm  90 days × 320 GB  = 28.8 TB  (priced at S3 Standard)                    →   $662/month
Cold  730 days × 320 GB = 233.6 TB (Glacier Instant Retrieval)                →   $934/month
                                                                         total ≈ $5,661/month
Same 233.6 TB in Redis: ≈ $2.6M/month
```

- The cold tier holds **650×** the data of the hot tier for **a quarter** of its bill.
- Two copies of the hot data mean one Redis node can fail without the feed losing its features.
- These figures cover storage only. Kafka brokers, warehouse compute and retrieval fees are extra.

**Never keep only the derived features.** Suppose you discover your click-rate feature has been computed wrongly for six months:
- **Raw events deleted:** you have only the wrong numbers (`0.65`) and can't reconstruct the truth.
- **Raw events kept:** fix the code, recompute six months of the feature, rebuild the training set, retrain.

Raw history also lets you build features nobody thought of yet, and reproduce what a feature's value was on any past date (needed for §7).

**Lay out cold data by date:** `events/year=2026/month=12/day=02/part-0001.parquet`. A training job that needs only November reads only November's folders. Parquet stores data by column, so reading 3 of 40 columns reads only those 3.

⚠️ **Redis holds only the latest value, so you can't build training data from it.** Training needs each feature's value at many past moments. That comes from the raw history or the feature store's offline side.

---

## 7. Building training data

*In plain words: a training row is "what we knew at the moment we showed the item" plus "what the user did afterwards". The hard part is keeping those two times apart.*

**Assemble rows in this order:**

1. **Start from the impression log.** One row per item shown, with user, item, timestamp, position and model version. This is the backbone of the dataset.
2. **Attach the label** from events after the impression: clicked, long view, liked, hidden. Give each label a **window** ("clicked within 1 hour") and use a row only after its window has closed, or slow positives will look like negatives.
3. **Attach features with a point-in-time join** (below).
4. **Split by time.** Train on earlier days and validate on later days, as the lecture did with its last 4 days. A random split puts a user's future behaviour in the training set, so validation scores look better than production will.
5. **Check the class balance.** Clicks are a small share of impressions and likes are rarer still. Judge the model with AUC, PR-AUC or log loss, not accuracy. If you downsample negatives to save compute, correct the predicted probabilities afterwards.

![Point-in-time join on a timeline for user U7. The stored clicks_7d feature is 3 from Monday, 5 from Wednesday 09:00, 6 from Wednesday 14:01 and 9 from Friday. A video is shown to U7 at Wednesday 14:00 (the moment of prediction) and clicked at 14:01 (the label). The point-in-time join takes 5, the value before 14:00. A naive join on user_id takes today's value, 9, which includes later clicks and even the click being predicted.](attachments/c3_point_in_time.png)

- **Point-in-time join:** for each row, take each feature's **last value before the impression timestamp**. Feature stores (Feast, SageMaker Feature Store) do this for you from their offline store.
- **The simplest way to avoid both leakage and skew is to log the features at serving time.** Save exactly the values the model saw with each prediction, and train on those. (Class 1: log every prediction with its features, scores and decision.) The cost is that a brand-new feature has no history until you've logged it for a while. Backfilling it from raw events needs a point-in-time join.
- **Training-serving skew:** if training computes `click_rate` in a SQL batch job and serving computes it in a Java service, the two *will* drift apart. Compute each feature from one definition: a feature store, or one shared code path. See [The Model Is Only 5%](../Machine%20Learning/Production%20ML%20Systems/The%20Model%20Is%20Only%205%25.md), "the two-cooks bug".

---

## 8. Feature design

*In plain words: features are how you describe the user, the item and the moment to the model. Good ones are available in time, mean the same thing in training and serving, and don't secretly contain the answer.*

**Feature families for a feed ranker:**

| Family | Examples | Usual freshness |
|---|---|---|
| **User, long-term** | Favourite topics over 30 days, average watch time | Daily batch |
| **User, short-term** | Click rate over the last 20 impressions, likes and hides this session | Stream |
| **Item** | Historical click and like rates, video length, topic, content embedding | Batch, plus stream for new items |
| **User × item** | Has the user watched this creator before? Similarity of user and item embeddings | Mixed |
| **Context** | Time of day, device, network, position in the feed | At request time |

**Design rules:**
- **Every rate needs a denominator and smoothing.** A new video with 1 impression and 1 click has a 100% click rate. Pull small samples towards the average: `smoothed = (clicks + k × global_rate) / (impressions + k)`. With a 5% global rate and `k = 20`, that video scores `(1 + 1) / 21 = 0.095`, not 1.0. (It's the same lesson as the 10-review product in §5.)
- **Choose windows on purpose.** "Last N events" adapts to how active the user is. "Last T minutes" is easier to reason about. Combining a short and a long window beat either one alone in the demo.
- **Huge ID spaces** (100 M videos): use learned **embeddings** or **hashing**. One-hot encoding them would create 100 M columns.
- **Missing isn't zero.** A new user has no click history, which is different from "0 clicks". Add an explicit `has_history` flag and a sensible default.
- **Write down each feature's contract:** owner, definition, source events, freshness, and the default when it's missing.

**Leakage checklist.** These make offline scores look great and production disappointing:
- [ ] A feature computed from data written **after** the prediction moment (the naive join in §7)
- [ ] A feature that is the label in disguise (`watch_seconds` when predicting "long view")
- [ ] A random train/validation split on time-ordered data
- [ ] Normalisation or encoding statistics computed on all data, including the validation days

---

## 9. Combining predictions and tuning the weights

*In plain words: the model predicts several things about each video. A formula combines them into one ranking score. The weights in that formula are a business choice, and a bandit can find good weights by testing them on real users.*

A YouTube-like feed model predicts four probabilities per candidate video and combines them:

```
score = w_c·P(click) − w_h·P(hide) + w_v·P(long view) + w_l·P(like)
```

This is the decoupled pattern from [Class 1 §6](Foundations%20of%20ML%20Systems%20in%20Production.md#6-competing-objectives): separate predictions, combined by weights the model doesn't own. **How do you choose the four weights?** Write down a few candidate weight sets, called **arms**, and test them on live traffic.

| Arm | Focus | Click | Hide | Long view | Like |
|---|---|---|---|---|---|
| A | Click-first | 0.75 | 0.08 | 0.10 | 0.07 |
| B | Watch-time-first | 0.10 | 0.10 | 0.70 | 0.10 |
| C | Like-first | | | | mostly (0.70) |
| D | Hide prevention | | mostly (0.92) | | |
| E | Engagement | 0.45 | 0.15 | 0.25 | 0.15 |
| F | Satisfaction | 0.20 | 0.45 | 0.20 | 0.15 |

**Weights decide what wins (demo).** Under Arm A, a "viral clickbait" video (click 0.92, hide 0.28, long view 0.22, like 0.06) ranks first with `0.75×0.92 − 0.08×0.28 + 0.10×0.22 + 0.07×0.06 = 0.694`. A calm documentary ranks last. Arm B promotes long-watch videos instead.

**The reward is a separate formula.** The business defines what a good outcome is, for example:

```
reward = 1·clicked − 4·hid + 2·long_view + 3·liked
```

The reward weights (what the business values) and the ranking weights (inside each arm) are different numbers. The bandit's job is to find which arm earns the most reward.

![Bandit loop: 1. pick an arm (with probability epsilon a random one, otherwise the best average so far); 2. rank the feed with that arm's weights; 3. the user reacts (clicked 1, hid 0, long view 1, liked 1); 4. reward = 1 − 0 + 2 + 3 = 6; 5. update only that arm's average, for example Arm F going from 2.0 to (8 + 6) / 5 = 2.8; repeat.](attachments/c3_bandit_loop.png)

**Epsilon-greedy, the simplest bandit:**
- First, try every arm once.
- Then, for each user: with probability **ε** (say 10–20%) pick a **random** arm (explore). Otherwise pick the arm with the **best average reward so far** (exploit).
- After the user reacts, update **only that arm's** average: `new_avg = old_avg + (reward − old_avg) / n`. Arm F, with rewards 2, 3, 0, 3 (average 2.0), gets a 6: `(8 + 6) / 5 = 2.8`.
- *Demo:* after 120 users with ε = 15%, Arm F (satisfaction) led and was getting 51% of the traffic. The click-first Arm A had the lowest average reward (0.75), because the reward punishes the hides its clickbait causes.

**Traps:**
- ⚠️ **ε = 0** locks onto whichever arm got lucky early. **ε = 100%** never uses what it learned.
- The bandit **chooses between arms. It doesn't fine-tune the weights inside them.** For finer weights, add more arms or use a continuous optimiser.
- **Rewards arrive late.** A long view is known after minutes and retention after days. Score each arm on the reward you can observe in time, and keep the slow metrics as guardrails.
- Users change over time. Keep ε above zero, or weight recent rewards more heavily.

**Bandit or A/B test?**

| | A/B test | Bandit |
|---|---|---|
| Traffic | Fixed, even split for a set period | Moves towards the winner while it is still testing |
| Users who see the worse option | More | Fewer |
| Strength of the conclusion | A clean comparison with confidence intervals | Weaker statistics, since the arms got unequal traffic |
| Use when | You need a decision you can defend, or one that is costly to reverse | Many options, cheap mistakes, and you want results while you learn |

UCB and Thompson sampling are smarter ways to explore than a fixed ε. They explore the arms they are least sure about.

---

## Pipeline checklist

- [ ] North Star and level-2 metrics are named, and every metric and label maps to a logged event
- [ ] Impressions are logged with position, model version and request ID
- [ ] Client and server events share user, session and request IDs, and record both device and server time
- [ ] Events flow through a durable log (Kafka) with replication ≥ 3 and enough retention to replay an outage
- [ ] The partition key keeps each entity's events in order, and no single key is hot
- [ ] Consumers commit after processing, and their writes are idempotent
- [ ] Each important feature's refresh rate was chosen from a staleness-vs-metric test
- [ ] Raw events are archived in cold storage (Parquet, partitioned by date), not just the derived features
- [ ] Training rows use point-in-time joins, and train/validation are split by time
- [ ] Training and serving share one definition of each feature (a feature store or logged features)
- [ ] The leakage checklist (§8) has been run
- [ ] Ranking weights are owned by the business and tested online (A/B test or bandit) against a reward that includes guardrails

---

**Further reading:** [Apache Kafka, introduction](https://kafka.apache.org/intro) · [Confluent Python client](https://docs.confluent.io/kafka-clients/python/current/overview.html) · [Chip Huyen, *Designing ML Systems*, chapter summaries](https://github.com/chiphuyen/dmls-book/blob/main/summary.md) (ch. 3 data engineering, ch. 4 training data, ch. 5 feature engineering) · [Feast docs](https://docs.feast.dev/) · [Sutton & Barto, *Reinforcement Learning*, ch. 2 on bandits](http://incompleteideas.net/book/the-book-2nd.html)

*Lecture files (local only, not committed): `ML System Design/Lecture Materials/Class 3 - Data Pipelines/`.*
