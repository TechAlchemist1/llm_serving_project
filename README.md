# LLM Serving: Load-Aware Routing and Failure Recovery

Serving a language model to real users is mostly a systems problem. The model is the same for everyone;
what decides how many users you can reach, and how fast they get answers, is how requests are queued,
balanced across GPUs and kept flowing when a machine fails.

This project serves an LLM-based job-search ranker on GPUs and measures what it takes to make it fast and
reliable under load: how much traffic one GPU can handle, what a second GPU adds, how routing affects tail
latency, and what users see when a replica dies.

## Why it matters

- **Reach more users per GPU.** GPUs are expensive. Better scheduling and routing serve more traffic on the
  same hardware instead of buying more of it.
- **Keep latency predictable.** Users notice the slowest responses, not the average, so the focus is p95 latency.
- **Survive failures.** Machines fail in production. A good serving layer routes around them so users don't see errors.

## Results

Two NVIDIA L4 replicas, 10 searches/s, a realistic mix of small and large searches:

| | Random routing | Least-work routing (this project) |
|---|---|---|
| Median latency | 0.95 – 1.38 s | **0.50 – 0.57 s** |
| p95 latency | 1.6 – 3.1 s | **0.8 – 1.1 s** |
| Failed requests when one replica dies | 13.8% (no health checks) | **0%** |

- About **2x lower latency on the same hardware**, from routing alone.
- A second GPU added **1.76x** throughput.
- Full numbers and methodology: [docs/results.md](docs/results.md).

## How it works

```
                    ┌─► replica A  (SGLang on an L4 GPU)
users ──► router ───┤
                    └─► replica B  (SGLang on an L4 GPU)
```

1. A request is a search query plus 10–100 job descriptions.
2. The model (Qwen2.5-0.5B-Instruct, served by [SGLang](https://github.com/sgl-project/sglang)) scores each job
   with the probability that it matches the query.
3. The **router** sends each search to the replica with the least work in flight.
4. If a replica stops responding, the router **retries the request on the other replica**, removes the failed one,
   and adds it back once its health check passes.

## Design decisions

| Decision | Why |
|---|---|
| Balance by **jobs in flight**, not request count | Searches vary 10x in size, so equal request counts can still mean very unequal work. |
| Update load **when responses return**, not on a timer | Estimates of how long a request takes are often wrong; real completions keep the counts accurate. |
| Treat a **5 s timeout as a failure** | On Modal, a dead replica holds requests instead of rejecting them, so error-based checks alone never fire. |
| **Retry** failed requests once | Scoring has no side effects, so repeating a request is safe. |
| **Open-model** load tests (fixed arrival rate) | Real users don't wait for each other; a slow server must show up as latency, not be hidden by test clients waiting. |

## Tech stack

SGLang · Modal (serverless GPUs) · FastAPI + httpx (router) · k6 (load testing) · Prometheus + Grafana (monitoring)

## Project layout

```
serving/common.py       SGLang image, model download, server startup
serving/server.py       single endpoint behind Modal's load balancer
serving/router_app.py   two replicas + custom router (routing, health checks, retries)
load_test/load_test.js  k6 load test with a realistic search-size mix
monitoring/             Prometheus + Grafana (Docker Compose)
docs/results.md         measurements and methodology
```

## Run it yourself

You need a [Modal](https://modal.com) account, [k6](https://k6.io) and Docker.

```sh
pip install -r requirements.txt
export SGLANG_API_KEY=<any secret>   # clients send this as a bearer token

# start two GPU replicas and the router
ROUTING_POLICY=least_work ROUTER_HEALTH=on modal serve -m serving.router_app

# send load to the router URL printed by the command above
k6 run -e BASE_URL=<router-url> -e RATE=10 -e DURATION=60s load_test/load_test.js
```

Router state (traffic per replica, errors, retries, ejections) is available at `GET <router-url>/router/stats`.

<details>
<summary>Monitoring with Prometheus and Grafana</summary>

1. Save the API key to `monitoring/secrets/sglang_api_key`.
2. Set the replica URLs in `monitoring/prometheus/prometheus.yml`.
3. Start the stack and send k6 metrics to it:

```sh
docker compose -f monitoring/compose.yaml up -d

export K6_PROMETHEUS_RW_SERVER_URL=http://localhost:9090/api/v1/write
export K6_PROMETHEUS_RW_TREND_STATS="p(50),p(95),p(99),max"
k6 run -o experimental-prometheus-rw --tag testid=run1 -e BASE_URL=<router-url> -e RATE=10 load_test/load_test.js
```

Dashboard: http://localhost:3000

</details>

## Limitations

- A few runs per configuration, at one load level.
- Load was generated from a single laptop over the public internet.
- The router is a single instance, so it is itself a single point of failure.
- Only one failure type was tested (a stopped container).
