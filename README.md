# llm-model-router

A cost-optimizing router for LLM traffic. It classifies how hard each request is,
routes it to the cheapest model tier that can handle it, tracks spend against an
"everything on the flagship model" baseline, and shadow-samples a fraction of the
cheaply-routed traffic on the premium model to check that quality didn't quietly
degrade.

I built this because "just send everything to the biggest model" is simple but
expensive, and "always use the cheapest model" is cheap but risky. The interesting
engineering is in the middle: deciding *per request* which tier is good enough, and
then continuously verifying that decision instead of taking it on faith.

Everything runs offline with a built-in mock client, so you can try it with zero API
keys:

```bash
python3 -m router simulate examples/traffic.jsonl --mock
```

## Overview

The router is a small, dependency-light Python package. A request flows through four
stages:

1. **Classify** — score difficulty in `[0, 1]` from cheap surface signals (or,
   optionally, an LLM classifier behind the same interface).
2. **Route** — map the score to a model tier via configurable thresholds, with
   override rules that pin certain requests to a specific tier.
3. **Meter** — record token usage against per-model pricing and compute savings
   versus an all-premium baseline.
4. **Verify** — shadow-sample a seeded fraction of cheap/mid-tier traffic, re-run it
   on the premium model, and track how often the answers disagree.

### Architecture

```mermaid
flowchart TD
    R[Request] --> C{Classifier}
    C -->|difficulty 0..1 + per-signal breakdown| P[Policy / TierConfig]
    P -->|overrides: tools, JSON schema, greeting| P
    P -->|Decision: model, tier, rationale| X[Router.execute]
    X --> CL[LLM client<br/>Anthropic SDK or Mock]
    CL --> L[Ledger<br/>cost + savings vs all-premium]
    X -->|sampled %| S[Shadow sampler<br/>re-run on premium, compare]
    S --> Q[Disagreement rate<br/>per category]
```

Model tiers and pricing are plain JSON in `config/`, so retargeting the router at a
different model lineup or price sheet is a config change, not a code change.

## Design decisions

**Heuristics first, LLM classifier optional.** The default classifier is a weighted
blend of five transparent signals — input length, code-block presence, multi-step
reasoning cues, strict-output-format demands, and domain keywords. I chose this as the
default for three reasons: it adds zero latency and zero cost to the routing decision
(spending an LLM call to decide whether to spend an LLM call is often a bad trade), it
is fully deterministic and unit-testable, and its per-signal breakdown is auditable —
when a request routes somewhere surprising, you can see exactly which signal drove it.
An `LLMClassifier` is available behind the identical `score(request) -> Difficulty`
interface for cases where surface signals are too blunt, but it is opt-in rather than
the default.

**Overrides guard capability, not just cost.** Pure difficulty scoring is a good
default but a poor absolute rule. Tool use and strict JSON-schema output are pinned to
the top tier regardless of score, because handing those to an under-powered model
tends to fail in ways that cost far more than the model savings. Greetings are pinned
to the bottom tier — but only when the difficulty score is already low, so a
greeting-prefixed hard request ("hi, prove this theorem") isn't downgraded.

**Shadow sampling instead of blind trust.** A router that silently downgrades traffic
is a router you can't trust in production. Rather than assume the cheap model was good
enough, it re-runs a seeded, configurable fraction of cheap/mid-tier requests on the
premium model and measures a disagreement rate, broken down by category. Sampling
(rather than checking everything) keeps the verification cost a small fraction of the
savings, and seeding the RNG makes the sampled set reproducible. The comparison uses a
cheap token-overlap similarity heuristic with an optional judge hook (e.g. an
LLM-as-judge) that only gets consulted when the heuristic flags a mismatch.

## Quickstart

```bash
git clone https://github.com/srathish/llm-model-router.git
cd llm-model-router

# Route a single request (offline, no key needed for the heuristic classifier):
python3 -m router route "hey there"
python3 -m router route "Analyze the trade-offs between optimistic and pessimistic locking in a distributed database and justify a choice."
python3 -m router route "Book a table for two at 7pm" --tools

# Simulate a whole traffic file and print a markdown report:
python3 -m router simulate examples/traffic.jsonl --mock

# For live calls, install the SDK and set a key (the mock needs neither):
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
python3 -m router simulate examples/traffic.jsonl
```

Example routing decisions:

```
Request : "hey there"
Difficulty: 0.00  (length=0.01  code=0.00  reasoning=0.00  format=0.00  domain=0.00)
Decision : tier=small  model=claude-haiku-4-5-20251001
Rationale: greeting detected -> small tier

Request : "Analyze the trade-offs between optimistic and pessimistic locking ..."
Difficulty: 0.34  (length=0.05  code=0.00  reasoning=1.00  format=0.00  domain=0.50)
Decision : tier=medium  model=claude-sonnet-5
Rationale: difficulty 0.34 routes to medium tier

Request : "Book a table for two at 7pm"
Difficulty: 0.08  (length=0.02  code=0.00  reasoning=0.00  format=0.50  domain=0.00)
Decision : tier=large  model=claude-opus-4-8
Rationale: tool use requested -> large tier
```

Live calls go through a thin wrapper around the `anthropic` SDK. `ANTHROPIC_MODEL`
overrides the router's per-request model choice if set, and a missing
`ANTHROPIC_API_KEY` produces a friendly error pointing you at `--mock` rather than a
deep stack trace.

## How I know it works

The whole package runs on standard-library `unittest` — no pip installs needed to run
the tests — and every `.py` file byte-compiles:

```bash
python3 -m unittest discover -s tests -v   # 41 tests, all passing
python3 -m py_compile router/*.py tests/*.py
```

The tests cover each classifier signal moving the score, threshold routing plus every
override rule, ledger math and savings hand-computed against the baseline, seeded
shadow-sampling determinism, disagreement accounting with per-category breakdown, and
an end-to-end simulation over the example fixture (including a byte-for-byte
determinism check on the report).

The report below is the **actual** output of
`python3 -m router simulate examples/traffic.jsonl --mock` over the 30 sample requests
in `examples/traffic.jsonl`. Because the mock client, the classifier, and the shadow
RNG are all deterministic, this reproduces exactly on every run:

<!-- BEGIN SIMULATE OUTPUT -->
### LLM router simulation report

Requests: 30  |  classifier: heuristic  |  client: mock

**Requests and cost per tier**

| Tier | Model | Requests | Input tok | Output tok | Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: |
| small | `claude-haiku-4-5-20251001` | 15 | 236 | 4,991 | $0.025191 |
| medium | `claude-sonnet-5` | 7 | 216 | 2,318 | $0.035418 |
| large | `claude-opus-4-8` | 8 | 167 | 2,476 | $0.062735 |
| **total** |  | **30** | **619** | **9,785** | **$0.123344** |

**Cost vs an all-premium baseline**

- Actual spend: **$0.123344**
- All-`claude-opus-4-8` baseline: **$0.247720**
- Savings: **$0.124376** (**50.2%** below baseline)

**Shadow quality checks**

- Sample rate: 30% of non-premium traffic
- Sampled 9 of 22 eligible (cheap/mid-tier) requests
- Disagreements vs premium: 3 (**33.3%** of sampled)

| Category | Sampled | Disagreements | Rate |
| --- | ---: | ---: | ---: |
| codegen | 4 | 2 | 50% |
| extraction | 1 | 0 | 0% |
| greeting | 1 | 1 | 100% |
| reasoning | 3 | 0 | 0% |
<!-- END SIMULATE OUTPUT -->

Reading the report: routing pushed half the traffic onto the cheapest tier and
reserved the flagship model for the 8 requests that demanded tools or strict-schema
output, cutting spend ~50% against sending everything to the flagship. The shadow
sampler independently re-ran 9 of the cheaply-routed requests on the premium model to
keep that saving honest.

## Limitations

- **The token/cost/disagreement figures come from the mock client.** The mock returns
  deterministic pseudo-answers so the demo is reproducible offline; the absolute
  dollar amounts and the disagreement rate are illustrative, not a real-world quality
  measurement. On live traffic you'd calibrate the similarity threshold and (ideally)
  wire the optional LLM judge before trusting the disagreement number.
- **The pricing in `config/pricing.json` is example data**, clearly labelled as such.
  Update it to the current rate sheet before using the ledger for real accounting.
- **The heuristic classifier is deliberately shallow.** Surface signals (keywords,
  code fences, length) are cheap and transparent but can misjudge — a short prompt can
  hide a hard problem, and keyword matching has no semantic understanding. That's the
  motivation for the optional LLM classifier and for shadow sampling as a safety net.
- **Difficulty rarely reaches the top tier on its own.** A surface heuristic can't
  confidently say "this needs the flagship model," so in practice the top tier is
  reached mostly through the capability overrides (tools, strict schema). That's an
  intentional, conservative bias, not an accident.
- **Token estimates for the budget guard are approximate** (~4 characters per token);
  real accounting uses the token counts the API returns in the response.
