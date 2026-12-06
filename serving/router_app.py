"""Two SGLang replicas behind a custom router.

    k6 -> router (CPU) -> replica_a | replica_b (one L4 each)

    ROUTING_POLICY=least_work ROUTER_HEALTH=on modal serve -m serving.router_app

ROUTING_POLICY
    random      pick a replica uniformly at random
    least_work  pick the replica with the fewest candidates currently in flight
                (cost added on send, removed when the response returns)

ROUTER_HEALTH=on
    a request that errors or takes longer than ATTEMPT_TIMEOUT_S counts as a failure;
    FAIL_THRESHOLD consecutive failures eject the replica; the failed request is retried
    once on the other replica (scoring is idempotent); ejected replicas are probed on
    /health every PROBE_INTERVAL_S and re-admitted when healthy.

Endpoints: POST /v1/score, GET /router/stats, POST /router/reset
"""

import json
import os
import random

import modal

from serving.common import GPU_FUNCTION, PORT, auth, start_sglang

POLICY = os.environ.get("ROUTING_POLICY", "least_work")
HEALTH = os.environ.get("ROUTER_HEALTH", "on")
if POLICY not in ("random", "least_work") or HEALTH not in ("on", "off"):
    raise ValueError("ROUTING_POLICY must be random|least_work and ROUTER_HEALTH on|off")

FAIL_THRESHOLD = 3
ATTEMPT_TIMEOUT_S = 5.0
PROBE_INTERVAL_S = 10

app = modal.App("llm-serving-router")
REPLICA = dict(**GPU_FUNCTION, min_containers=1, max_containers=1, scaledown_window=180)


@app.function(**REPLICA)
@modal.concurrent(max_inputs=32)
@modal.web_server(PORT, startup_timeout=450)
def replica_a():
    start_sglang()


@app.function(**REPLICA)
@modal.concurrent(max_inputs=32)
@modal.web_server(PORT, startup_timeout=450)
def replica_b():
    start_sglang()


router_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]==0.115.12", "httpx==0.28.1")
    .add_local_python_source("serving")
)


@app.function(
    image=router_image, cpu=2, memory=1024, timeout=900,
    secrets=[auth, modal.Secret.from_dict({"ROUTING_POLICY": POLICY, "ROUTER_HEALTH": HEALTH})],
    min_containers=1, max_containers=1,
)
@modal.concurrent(max_inputs=1000)
@modal.asgi_app()
def router():
    import asyncio
    import time
    from contextlib import asynccontextmanager

    import httpx
    from fastapi import FastAPI, Request, Response

    policy = os.environ["ROUTING_POLICY"]
    health_on = os.environ["ROUTER_HEALTH"] == "on"
    api_key = os.environ["SGLANG_API_KEY"]
    urls = [replica_a.get_web_url().rstrip("/"), replica_b.get_web_url().rstrip("/")]
    names = ["a", "b"]
    started = time.monotonic()

    # Single asyncio event loop: plain counters are safe without locks.
    in_flight = [0, 0]
    healthy = [True, True]
    consecutive_failures = [0, 0]
    stats = {}

    def reset_stats():
        stats.update(policy=policy, health=health_on, sent=[0, 0], cost_sent=[0, 0],
                     peak_in_flight=[0, 0], errors=[0, 0], retries=0, events=[])

    reset_stats()
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(120.0),
        limits=httpx.Limits(max_connections=400, max_keepalive_connections=200),
    )

    def log_event(text):
        stats["events"].append(f"{time.monotonic() - started:8.1f}s {text}")

    def choose(exclude=None):
        options = [k for k in (0, 1) if k != exclude and (healthy[k] or not health_on)]
        if not options:  # nothing healthy: try anyway rather than refuse
            options = [k for k in (0, 1) if k != exclude] or [0, 1]
        if len(options) == 1:
            return options[0]
        if policy == "least_work" and in_flight[0] != in_flight[1]:
            return 0 if in_flight[0] < in_flight[1] else 1
        return random.choice(options)

    def record(i, ok):
        if ok:
            consecutive_failures[i] = 0
            return
        stats["errors"][i] += 1
        consecutive_failures[i] += 1
        if health_on and healthy[i] and consecutive_failures[i] >= FAIL_THRESHOLD:
            healthy[i] = False
            log_event(f"replica {names[i]} ejected after {FAIL_THRESHOLD} consecutive failures")

    async def send(i, body, cost, auth_header):
        in_flight[i] += cost
        stats["sent"][i] += 1
        stats["cost_sent"][i] += cost
        stats["peak_in_flight"][i] = max(stats["peak_in_flight"][i], in_flight[i])
        try:
            upstream = await client.post(
                urls[i] + "/v1/score", content=body,
                headers={"Content-Type": "application/json", "Authorization": auth_header},
                timeout=ATTEMPT_TIMEOUT_S if health_on else 120.0,
            )
        except httpx.HTTPError:  # includes timeouts
            record(i, False)
            return None
        finally:
            in_flight[i] -= cost
        ok = upstream.status_code < 500
        record(i, ok)
        return upstream if ok else None

    async def probe_loop():
        while True:
            await asyncio.sleep(PROBE_INTERVAL_S)
            for i in (0, 1):
                if healthy[i]:
                    continue
                try:
                    r = await client.get(urls[i] + "/health", timeout=5.0,
                                         headers={"Authorization": f"Bearer {api_key}"})
                    if r.status_code == 200:
                        healthy[i] = True
                        consecutive_failures[i] = 0
                        log_event(f"replica {names[i]} healthy, re-admitted")
                except httpx.HTTPError:
                    pass

    @asynccontextmanager
    async def lifespan(_app):
        task = asyncio.create_task(probe_loop()) if health_on else None
        yield
        if task:
            task.cancel()
        await client.aclose()

    web = FastAPI(lifespan=lifespan)

    @web.post("/v1/score")
    async def score(request: Request):
        body = await request.body()
        try:
            cost = max(1, len(json.loads(body).get("items", [])))
        except (ValueError, AttributeError):
            cost = 1
        auth_header = request.headers.get("authorization", "")
        i = choose()
        upstream = await send(i, body, cost, auth_header)
        if upstream is None and health_on:
            stats["retries"] += 1
            i = choose(exclude=i)
            upstream = await send(i, body, cost, auth_header)
        if upstream is None:
            return Response('{"error":"replica unavailable"}', status_code=502,
                            media_type="application/json", headers={"X-Replica": names[i]})
        return Response(upstream.content, status_code=upstream.status_code,
                        media_type="application/json", headers={"X-Replica": names[i]})

    @web.get("/router/stats")
    async def router_stats():
        return {**stats, "in_flight": in_flight, "healthy": healthy}

    @web.post("/router/reset")
    async def router_reset():
        reset_stats()
        return {"reset": True}

    return web
