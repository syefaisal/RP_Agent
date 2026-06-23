# Salesforce: What 20,000 Enterprise Agent Deployments Taught Us
> Source: ByteByteGo — Interview with John Kucera, CPO of Agentforce  
> Prepared for Lead AI Engineer interview

---

## The Core Insight: The 90/10 Rule Flips

| Software Type | Pre-launch effort | Post-launch effort |
|---|---|---|
| Traditional software | 90% | 10% |
| AI agents | 10% | **90%** |

Teams that treat demo-success as "done" fail in production. Launch is the starting line, not the finish line. Modern tooling makes it dangerously easy to build a working agent in an afternoon — the hard part is what happens when real users ask things you didn't anticipate.

---

## Pre-Launch: Get These Right Before You Ship

### 1. Start Small and Focused
- Pick one high-value, achievable use case — don't boil the ocean
- Capabilities are evolving fast; overbuilding today means rebuilding in 6 months
- A narrow scope lets your team learn the iteration cycle (reading transcripts, debugging wrong decisions) at low risk
- One successful agent makes the second one much faster to ship

### 2. Tie the Agent to a KPI
- No measurable goal = no way to know if it's working or drifting
- Salesforce uses **containment rate**: did the user's problem get fully resolved without follow-up?
- The KPI drives prioritization post-launch — logic errors that tank your metric get fixed before tone issues
- Salesforce's concept of **Agentic Work Units (AWUs)**: discrete units of meaningful work completed, a standardized way to measure task completion beyond just interactions

### 3. Build Both Input and Output Guardrails

**Input guardrails** (protect data before it reaches the LLM):
- Secure data retrieval — route requests through a controlled layer, not raw DB access
- Zero data retention — contractual guarantee that prompts aren't stored or used for training
- Trusted boundary hosting — sensitive workloads routed to models inside your platform's trust boundary
- Data masking — use carefully; masking strips context the agent needs to reason correctly

**Output guardrails** (validate LLM response before it reaches the user):
- Tool/sub-agent validation — catch hallucinated actions, not just hallucinated text
- Grounding checks — verify responses are anchored to your data, not general training knowledge
- Content filtering — toxicity scoring and safety classifiers on the way out

Neither layer alone is sufficient. Both must be in place.

---

## Three Anti-Patterns (Know These Cold)

### Anti-Pattern 1: Over-relying on LLM reasoning where code is better
**Rule of thumb: if you can draw it as a flowchart, it should be code.**

Routing every decision through the LLM adds latency and introduces non-determinism where none is needed. Salesforce built "Agent Script" — a TypeScript scripting layer that enforces deterministic control flow for predictable paths. LLM only handles ambiguous parts.

> **Relevant to your project:** `preprocess_record` in `pipeline.py` is exactly this pattern — channel selection, horizon classification, send time, next action are all deterministic Python. LLM is called exactly once, only for message body generation.

### Anti-Pattern 2: Prompting harder instead of encoding policies
LLMs don't respond to CAPS, exclamation points, or bold text the way humans do. Hard business rules belong in code, not prompts.

- Wrong: `"NEVER recommend services in Hawaii!!"`
- Right: `if customer.state == "HI": return HAWAII_POLICY_RESPONSE`

Conditional code executes the same way every time. Prompt instructions don't.

### Anti-Pattern 3: Poor context engineering
Passing full, unfiltered API responses into the context window hurts both accuracy and performance.

- Salesforce e-commerce example: `get_orders` API returned ~100K tokens by default → trimmed to ~2K (only order ID, status, delivery date, tracking number)
- Insurance example: full policy documents loaded to answer one question → fixed by retrieving only relevant sections
- Less context = faster responses **and** more accurate answers (less noise for the model to reason over)

---

## Post-Launch: The Feedback Loop

Speed of the feedback loop is the gate to scaling. Fast loop → confidence in KPIs → approval to expand. Slow loop → stuck in pilot mode.

### Four triage categories:

| Category | Symptom | Fix owner |
|---|---|---|
| Tone / brand | Responses don't match company voice | System prompt, instructions, examples |
| Logic errors | Wrong tool called, too many steps, wrong answer | Tool config, instructions, or move to deterministic script |
| Data quality | Right reasoning, wrong source | Data owners — update/retire stale content |
| Coverage gaps | User asked something out of scope | Expand agent scope or build clean escalation to human |

---

## What's Coming Next

**Multi-agent orchestration** — Parent agent coordinates specialized sub-agents. Salesforce already building 3 levels deep. Narrower scope per agent = simpler instructions, smaller context, fewer tools.

**Agents beyond chat** — Multi-session tasks (spanning days), background agents (no UI), omnichannel (phone, email, web, Slack). Build agent logic independent of delivery channel.

**The pace of change** — Best practices from 6 months ago may already be outdated. The core engineering disciplines hold regardless of model: start small, measure what matters, build tight feedback loops, encode policies in code, keep context lean.

---

## Interview Talking Points

- You built the anti-pattern prevention Salesforce describes: deterministic preprocessing (channel, horizon, send time, next action) with a single LLM call only for message body
- At 100k records/hour, you learned the same lesson as Salesforce's e-commerce example: context size and IPC overhead are real throughput killers
- LangSmith tracing + evaluation scorer = your feedback loop infrastructure
- Fair housing guardrail is an output guardrail — content validation before the message reaches any user
- `@traceable` on `preprocess_record` caused a 2× wall time regression at 1M scale — a real-world example of understanding where observability overhead is and isn't appropriate
