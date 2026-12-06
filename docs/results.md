# Results

All runs: Qwen2.5-0.5B-Instruct on SGLang v0.5.23, NVIDIA L4 per replica, k6 open-model load from a single client.
Every response was checked (one normalized Yes/No row per job). Times are end-to-end from the client.

## Workload

Mixed re-ranking shortlists: 70% narrow (10 jobs), 25% medium (25), 5% broad (100), variable description length.
Roughly 18 jobs per search on average. Two replicas saturate at about 16 searches/s with this mix.

## Scaling (fixed 3-job searches, 200/s offered, 100 VUs)

| Replicas | Throughput |
|---|---|
| 1 | ~43 searches/s |
| 2 | ~75 searches/s (1.76x) |

Raising client concurrency to 300 VUs lowered throughput and tripled p95, so these were measured at 100 VUs.

## Routing (mixed workload, 10 searches/s, 60-120 s, 2 replicas)

| Policy | Runs | p50 | p95 | p95, narrow searches |
|---|---|---|---|---|
| random | 3 | 0.95-1.38 s | 1.6-3.1 s | 1.5-2.5 s |
| least_work | 3 | 0.50-0.57 s | 0.8-1.1 s | 0.64-0.79 s |

Same throughput in all runs. In one random run the two replicas received almost identical total work
(5150 vs 5350 jobs) and p50 was still ~2x worse: the cost of random routing is short-term imbalance,
which shows up as queueing.

## Replica failure (one replica's container stopped 30 s into a 10/s run)

| Router | Failed requests | p50 | p95 | Max |
|---|---|---|---|---|
| least_work, health off | 13.8% | 1.70 s | 11.9 s | 60 s |
| least_work, health on (2 runs) | 0% | 0.52-0.71 s | 0.96-1.25 s | ~6 s |

On Modal a stopped replica's URL holds requests until a replacement container starts (~2-3 min) instead of
refusing them, so failures appear as hangs. The router therefore treats a 5 s timeout as a failure, ejects a
replica after 3 consecutive failures, retries the request once on the other replica, and re-admits the replica
once `/health` passes. The replacement rejoined automatically in both runs.

## Other findings

- SGLang versions before v0.5.23 froze under sustained load (~64 req/s); upgrading resolved it.
- SGLang's queue counts sequences (one per job), not searches: a queue of 200+ coexisted with ~1.2 s p95.
- Client-side network drops (laptop Wi-Fi) caused a separate 6% error burst that never reached the router.

## Limitations

Small number of runs per configuration; one load level and one workload mix; load generated from a laptop
over the public internet; single router instance; only container-stop failures tested.
