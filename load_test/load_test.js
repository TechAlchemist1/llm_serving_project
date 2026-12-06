// Open-model load test for the SGLang /v1/score endpoint.
//
//   k6 run -e BASE_URL=https://... -e RATE=10 -e DURATION=60s load_test/load_test.js
//
// Env: BASE_URL (required), SGLANG_API_KEY (required), RATE (searches/s, default 1),
// DURATION (default 30s), VUS (max concurrent requests, default 200), TIMEOUT (default 60s),
// WORKLOAD=mixed|fixed (default mixed).
import http from "k6/http";
import { check } from "k6";
import exec from "k6/execution";

const baseUrl = (__ENV.BASE_URL || "").trim().replace(/\/+$/, "");
const apiKey = (__ENV.SGLANG_API_KEY || "").trim();
const workload = __ENV.WORKLOAD || "mixed";

export const options = {
  scenarios: {
    load: {
      executor: "constant-arrival-rate",
      rate: Number(__ENV.RATE || "1"),
      timeUnit: "1s",
      duration: __ENV.DURATION || "30s",
      preAllocatedVUs: Number(__ENV.VUS || "200"),
      gracefulStop: "10s",
    },
  },
  thresholds: {
    checks: ["rate>0.99"],
    // Always-true thresholds so the summary reports latency per search size.
    "http_req_duration{size:narrow}": ["p(95)>=0"],
    "http_req_duration{size:medium}": ["p(95)>=0"],
    "http_req_duration{size:broad}": ["p(95)>=0"],
  },
};

// Re-ranking shortlists are heavy-tailed: most searches are narrow, a few are broad.
const SIZES = [
  { name: "narrow", share: 0.70, jobs: 10, query: "Backend engineering jobs using Java in Seattle" },
  { name: "medium", share: 0.25, jobs: 25, query: "Backend engineering jobs on the West Coast" },
  { name: "broad", share: 0.05, jobs: 100, query: "Software engineering jobs, remote" },
];
const TITLES = ["Java backend engineer", "Frontend developer", "Data engineer", "Site reliability engineer",
  "Restaurant chef", "Machine learning engineer", "Mobile developer", "Sales associate", "Platform engineer", "QA analyst"];
const PLACES = ["Seattle", "Portland", "San Francisco", "Austin", "New York", "Remote"];
const DETAILS = [
  "Work on distributed systems serving millions of users.",
  "Collaborate with product and design on customer-facing features.",
  "Experience with Kubernetes, Docker and cloud infrastructure preferred.",
  "On-call rotation shared across the team.",
  "Competitive salary, equity and health benefits.",
  "Mentor junior engineers and lead design reviews.",
  "Strong communication skills and attention to detail required.",
  "Hybrid schedule with three days in the office.",
];
const FIXED = {
  size: "fixed",
  query: "Backend engineering jobs using Java in Seattle",
  jobs: [
    "Java backend engineer building distributed systems in Seattle",
    "Frontend developer building React interfaces in Seattle",
    "Restaurant chef preparing meals in Seattle",
  ],
};

// mulberry32: deterministic per iteration, so runs replay the same sequence of searches.
function rng(seed) {
  let x = seed >>> 0;
  return () => {
    x = (x + 0x6d2b79f5) >>> 0;
    let t = Math.imul(x ^ (x >>> 15), 1 | x);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function mixedSearch(n) {
  const r = rng(n + 1);
  const u = r();
  const size = u < 0.70 ? SIZES[0] : u < 0.95 ? SIZES[1] : SIZES[2];
  const pick = (list) => list[Math.floor(r() * list.length)];
  const jobs = [];
  for (let i = 0; i < size.jobs; i++) {
    let text = `${pick(TITLES)} in ${pick(PLACES)}.`;
    for (let k = Math.floor(r() * 5); k > 0; k--) text += " " + pick(DETAILS);
    jobs.push(text);
  }
  return { size: size.name, query: size.query, jobs };
}

function scorePayload(search) {
  return {
    model: "Qwen/Qwen2.5-0.5B-Instruct",
    query: `Does this job match a search for "${search.query}"? Answer Yes or No.\nJob description:\n`,
    items: search.jobs.map((job) => `${job}\nAnswer:`),
    label_token_ids: [9454, 2753], // Yes, No
    apply_softmax: true,
    item_first: false,
  };
}

export function setup() {
  if (!/^https?:\/\//.test(baseUrl)) throw new Error("Set BASE_URL to the service URL.");
  if (!apiKey) throw new Error("Set SGLANG_API_KEY.");
}

export default function () {
  const search = workload === "fixed" ? FIXED : mixedSearch(exec.scenario.iterationInTest);
  const res = http.post(`${baseUrl}/v1/score`, JSON.stringify(scorePayload(search)), {
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
    timeout: __ENV.TIMEOUT || "60s",
    tags: { name: "score", size: search.size },
  });

  let scores;
  try {
    scores = res.json("scores");
  } catch (_) {
    scores = null;
  }
  check(res, {
    "status 200": (r) => r.status === 200,
    "one Yes/No row per job, each summing to 1": () =>
      Array.isArray(scores) &&
      scores.length === search.jobs.length &&
      scores.every((row) => row.length === 2 && Math.abs(row[0] + row[1] - 1) < 1e-3),
  });
}
