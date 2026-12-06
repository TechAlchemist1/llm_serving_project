"""SGLang scoring endpoint behind Modal's built-in load balancer.

    modal serve -m serving.server          # REPLICAS=2 to run two warm GPU replicas
"""

import os

import modal

from serving.common import GPU_FUNCTION, PORT, start_sglang

REPLICAS = int(os.environ.get("REPLICAS", "1"))

app = modal.App("llm-serving")


@app.function(
    **GPU_FUNCTION,
    min_containers=0 if REPLICAS == 1 else REPLICAS,
    max_containers=REPLICAS,
    scaledown_window=180,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(PORT, startup_timeout=450)
def serve():
    start_sglang()
