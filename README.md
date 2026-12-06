# llm_serving_project

LLM-based job re-ranking served with SGLang on GPUs, with a custom load-aware router, failure handling,
k6 load tests and Prometheus/Grafana monitoring.

```
k6 ──► router ──► replica A (SGLang, L4)
              └─► replica B (SGLang, L4)
```

Each request is a search query plus 10-100 job descriptions. The model (Qwen2.5-0.5B-Instruct) returns
P(Yes) / P(No) for each job via SGLang's `/v1/score`.

## Results

| | Random routing | Least-work routing |
|---|---|---|
| p50 | 0.95-1.38 s | 0.50-0.57 s |
| p95 | 1.6-3.1 s | 0.8-1.1 s |
| Failed requests when a replica dies | 13.8% (no health checks) | 0% |

Two replicas, 10 searches/s, mixed workload. Details in [docs/results.md](docs/results.md).

## Design notes

- **Cost = jobs in flight, not requests.** Search sizes range from 10 to 100 jobs, so counting requests
  balances poorly. In-flight cost is added on send and removed when the response returns, so estimates never drift.
- **Timeouts as failures.** A stopped Modal replica holds requests until a replacement starts instead of
  refusing them, so error-only health checks never fire. A 5 s deadline turns hangs into detectable failures.
- **Retries are safe** because scoring is idempotent.
- **Load is open-model** (fixed arrival rate), so a slow server shows up as latency and dropped arrivals
  rather than being hidden by clients waiting.

## Layout

```
serving/common.py      SGLang image, model download, server startup
serving/server.py      single endpoint behind Modal's load balancer (REPLICAS=1|2)
serving/router_app.py  two replicas + custom router (routing policy, health checks, retries)
load_test/load_test.js k6 open-model load test
monitoring/            Prometheus + Grafana (docker compose)
```

## Running

Requires a [Modal](https://modal.com) account, [k6](https://k6.io) and Docker.

```sh
pip install -r requirements.txt
export SGLANG_API_KEY=...            # any secret; clients must send it as a bearer token

# two replicas + router
ROUTING_POLICY=least_work ROUTER_HEALTH=on modal serve -m serving.router_app

# load test against the router URL printed above
k6 run -e BASE_URL=<router-url> -e RATE=10 -e DURATION=60s load_test/load_test.js
```

Monitoring: put the API key in `monitoring/secrets/sglang_api_key`, set the replica URLs in
`monitoring/prometheus/prometheus.yml`, then

```sh
docker compose -f monitoring/compose.yaml up -d

export K6_PROMETHEUS_RW_SERVER_URL=http://localhost:9090/api/v1/write
export K6_PROMETHEUS_RW_TREND_STATS="p(50),p(95),p(99),max"
k6 run -o experimental-prometheus-rw --tag testid=run1 -e BASE_URL=<router-url> -e RATE=10 load_test/load_test.js
```

Grafana: http://localhost:3000

## Router

- `least_work`: send each search to the replica with the fewest jobs in flight.
- Health handling: >5 s or 5xx counts as a failure; 3 in a row ejects the replica; the request is retried once
  on the other replica; ejected replicas are re-admitted after `/health` succeeds.
- `GET /router/stats` shows per-replica traffic, errors, retries and ejection events.
