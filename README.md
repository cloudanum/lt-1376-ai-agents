# LT-1376 — Designing and Deploying AI Agents

Hands-on lab code for **Course 1376: Designing and Deploying AI Agents**. Seven progressive labs take you from a minimal single-agent cognitive loop all the way to a production deployment simulation — covering memory, prompting, the Model Context Protocol, multi-agent orchestration, evaluation, and operations.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green)
![LangGraph](https://img.shields.io/badge/LangGraph-0.6-green)

> **Full reference:** a comprehensive companion document — [`docs/Lab-Details-for-1376.md`](docs/Lab-Details-for-1376.md) ([PDF](docs/Lab-Details-for-1376.pdf)) — contains scope, detailed step-by-step instructions, success criteria, real-world applications, and quizzes with answer keys for every lab. This README is the GitHub-optimized summary.

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Getting Started](#getting-started)
  - [Option A — VSCode](#option-a--vscode)
  - [Option B — Jupyter Lab](#option-b--jupyter-lab)
  - [API Keys](#api-keys)
- [Course Map](#course-map)
- [The Labs](#the-labs)
  - [Lab 1 — Cognitive Loop Agent](#lab-1--cognitive-loop-agent)
  - [Lab 2 — Memory-Augmented Agent](#lab-2--memory-augmented-agent)
  - [Lab 3 — Agent Prompting](#lab-3--agent-prompting)
  - [Lab 4 — MCP Server](#lab-4--mcp-server)
  - [Lab 5 — Multi-Agent Research Team](#lab-5--multi-agent-research-team)
  - [Lab 6 — Agent Evaluation and Debugging](#lab-6--agent-evaluation-and-debugging)
  - [Lab 7 — Production Deployment](#lab-7--production-deployment)
- [Cross-Cutting Themes](#cross-cutting-themes)
- [Troubleshooting](#troubleshooting)

---

## Repository Structure

```
LT-1376-agents/
├── lab1/   Cognitive Loop Agent           — PERCEIVE → INTERPRET → REASON → ACT → LEARN
├── lab2/   Memory-Augmented Agent          — vector memory with ChromaDB
├── lab3/   Agent Prompting                 — the PTCF framework, CoT, guardrails
├── lab4/   MCP Server                      — Model Context Protocol tools + resources
├── lab5/   Multi-Agent Research Team        — LangGraph orchestration
├── lab6/   Agent Evaluation and Debugging   — LLM-as-Judge, testing, debugging
├── lab7/   Production Deployment            — stateless design, cost, security, rollouts
├── requirements.txt    Shared Python dependencies for all labs
├── example.env         Template for the API-key file (copy to .env)
├── start-jupyter.sh    Local Jupyter Lab launcher (no-login, port 8888)
└── .vscode/            Project settings — pins the interpreter and Jupyter root
```

Each `labN/` folder contains a Jupyter notebook (`.ipynb`) — the primary student-facing artifact — and, for most labs, a documented `.py` reference implementation.

---

## Prerequisites

- **Python 3.10+** (the lab environment ships 3.13 via Anaconda)
- An **OpenAI API key** — required by every lab
- A **LangSmith API key** — optional but recommended; enables observability/tracing
- Internet access (labs call the OpenAI API and, in Lab 1, a web-search tool)

All Python dependencies are listed in [`requirements.txt`](requirements.txt): LangChain, LangGraph, LangSmith, ChromaDB, the MCP SDK, OpenAI, and supporting libraries.

---

## Getting Started

### ⭐ Step 1 — Clone the repository (always start here)

**This is the first and most important step.** Cloning is how you get the
**latest** version of the lab code — never work from an old or hand-copied folder.

```bash
git clone https://github.com/cloudanum/LT-1376-agents.git
cd LT-1376-agents
```

> **Already have the repo?** Don't re-clone — pull the latest changes instead:
> ```bash
> git pull
> ```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

(Ideally inside a virtual environment — see [`docs/Labs-setup.md`](docs/Labs-setup.md) for the full walkthrough.)

### Step 3 — Run the labs

Use either **VSCode** or **Jupyter Lab** — see the two options below.

### Option A — VSCode

1. Open the repository folder in VSCode.
2. Install the recommended extensions when prompted (**Python** + **Jupyter** — already listed in `.vscode/extensions.json`).
3. Open any `labN/*.ipynb` notebook.
4. **Select the kernel**: top-right → *Select Kernel* → *Python Environments* → choose the environment that has the dependencies installed (e.g. `base (Python 3.13)`).
5. Run cells top to bottom with **▶** or **Shift+Enter**.

> The included `.vscode/settings.json` sets `jupyter.notebookFileRoot` to each notebook's own folder, so relative paths like `../requirements.txt` resolve correctly.

### Option B — Jupyter Lab

```bash
./start-jupyter.sh
```

This launches a local Jupyter Lab on port 8888 (rooted at the repo, no login prompt) and opens it in your browser. It is idempotent — running it again just opens the browser if the server is already up. Open a `labN/` folder, then a `.ipynb` file, and run the cells.

### API Keys

Every lab loads the **OpenAI API key directly from `/home/student/keys/Key.txt`** (note the capital `K`) — a plain-text file containing just the key.

The **LangSmith API key** (optional but recommended) comes from `.env`. Copy the template and fill it in:

```bash
cp example.env .env
```

```ini
LANGCHAIN_API_KEY = ls-...
```

> ⚠️ **`.env` is git-ignored and must never be committed.** Only `example.env` (the empty template) belongs in version control.

---

## Course Map

| Lab | Title | Core Theme |
|-----|-------|------------|
| **1** | [Cognitive Loop Agent](#lab-1--cognitive-loop-agent) | The five-phase agent loop: Perceive, Interpret, Reason, Act, Learn |
| **2** | [Memory-Augmented Agent](#lab-2--memory-augmented-agent) | Long-term memory with vector embeddings and ChromaDB |
| **3** | [Agent Prompting](#lab-3--agent-prompting) | Production prompt engineering — the PTCF framework and guardrails |
| **4** | [MCP Server](#lab-4--mcp-server) | Building a Model Context Protocol server with tools and resources |
| **5** | [Multi-Agent Research Team](#lab-5--multi-agent-research-team) | Orchestrating specialized agents with LangGraph |
| **6** | [Agent Evaluation and Debugging](#lab-6--agent-evaluation-and-debugging) | Testing, LLM-as-Judge evaluation, and systematic debugging |
| **7** | [Production Deployment](#lab-7--production-deployment) | Stateless architecture, cost control, security, observability, safe rollouts |

The labs build on each other — concepts introduced early (tools, the cognitive loop, LangSmith tracing) are reused and extended throughout. **Complete them in order.**

---

## The Labs

### Lab 1 — Cognitive Loop Agent

> **Files:** `lab1/Lab1_Cognitive_Loop_Agent.ipynb`, `lab1/lab1_cognitive_loop_agent.py` · **~45–60 min · Intermediate**

**Objective.** Build a minimal but complete AI agent that implements all five phases of the Cognitive Loop and maps each phase to a concrete software component. Instrument it with LangSmith and apply basic tool-safety practices.

**Scope.** The Cognitive Loop (PERCEIVE → INTERPRET → REASON → ACT → LEARN, plus MONITOR) · tool definition with `@tool` · tool security (`numexpr` vs. `eval()`) · system-prompt design · `ChatPromptTemplate` construction · `ConversationBufferMemory` · `create_tool_calling_agent` + `AgentExecutor` · the ReAct pattern · LangSmith tracing.

**Key steps.** Define a DuckDuckGo `search_web` tool and a safe `calculate` tool → write the system prompt → assemble the prompt template, LLM (`gpt-4o-mini`, `temperature=0`), and memory → build the agent → implement `perceive()` and `run_cognitive_loop()` → test web search, calculation, memory recall, and multi-step reasoning.

**Success looks like.** All five phases print clearly per interaction; the search and calculator tools fire on the right queries; the agent answers a memory-recall question with **no tools used**; multi-step queries fire both tools in sequence; traces appear in the LangSmith `cognitive-loop-lab1` project.

**Real-world applications.** Customer-support agents · research/"deep research" assistants · financial and data-analysis copilots · LLMOps observability · human-in-the-loop approval for high-risk actions.

<details>
<summary><b>Quiz & Answer Key</b></summary>

1. **In the Cognitive Loop, which phase executes tool calls?** — *ACT.* REASON decides; ACT executes.
2. **Which component implements the LEARN phase?** — *`ConversationBufferMemory`*, which stores conversation history.
3. **Why `numexpr.evaluate()` instead of `eval()`?** — `eval()` can execute arbitrary code (injection risk); `numexpr` only understands math. Layered with input sanitization = defense in depth.
4. **Why are INTERPRET and REASON "merged"?** — An LLM understands intent and decides on tools in one forward pass; the merged processing happens in `agent_executor.invoke(...)`.
5. **How did PERCEIVE + LEARN enable a no-tool memory answer?** — LEARN stored prior turns in memory; PERCEIVE reloaded that `chat_history` into the prompt, so the LLM had the context and needed no tool.
</details>

---

### Lab 2 — Memory-Augmented Agent

> **Files:** `lab2/Lab2_Memory_Augmented_Agent.ipynb`, `lab2/lab2_memory_augmented_agent.py` · **~45–60 min · Intermediate · Prereq: Lab 1**

**Objective.** Implement a persistent long-term memory system using vector embeddings and ChromaDB. Design semantic similarity-based retrieval, integrate memory into the cognitive loop, and demonstrate personalized behavior that survives session restarts.

**Scope.** Working vs. long-term memory · embeddings and the geometry of meaning · ChromaDB persistent collections · `OpenAIEmbeddings` (`text-embedding-3-small`) · memory CRUD functions and metadata schema · memory tools · dynamic system prompts · automatic memory extraction · the PERCEIVE → RETRIEVE → REASON → ACT → STORE loop · session management.

**Key steps.** Initialize a persistent ChromaDB collection → write `store_memory` / `retrieve_memories` (converting L2 distance to similarity via `1 - distance`) → define memory tools → build an agent whose system prompt is rebuilt every turn with freshly retrieved memories → add LLM-based memory extraction → run the 3-phase demo: teach facts, simulate a restart, verify recall.

**Success looks like.** ChromaDB initializes and persists; all five loop phases log per turn; semantic retrieval surfaces relevant memories without keyword overlap; after a simulated restart, working memory is empty but long-term memory survives; the agent recalls user facts and personalizes responses.

**Real-world applications.** Personalized assistants (ChatGPT memory) · RAG systems · coding assistants · CRM/sales agents · healthcare/education/coaching agents.

<details>
<summary><b>Quiz & Answer Key</b></summary>

1. **Advantage of semantic over keyword search?** — Finds conceptually related content even without matching keywords.
2. **After a session restart, what survives?** — Only long-term memory (ChromaDB); working memory is cleared.
3. **L2 distance → similarity conversion?** — `similarity = 1 - distance`, clamped to 0.0–1.0.
4. **Metadata fields on every memory?** — `memory_type`, `importance`, `source`, `timestamp` (not an embedding-model name).
5. **The five phases & what's different in REASON?** — PERCEIVE → RETRIEVE → REASON → ACT → STORE. The system prompt is rebuilt every turn with retrieved memories injected, vs. Lab 1's static prompt.
</details>

---

### Lab 3 — Agent Prompting

> **Files:** `lab3/Lab3_Agent_Prompting_Tutorial.ipynb`, `lab3/lab3_agent_prompting_documented.py`, `lab3/Lab3_Phase1_Scope_and_Skeleton.md` · **~45 min**

**Objective.** Construct a multi-section, production-grade system prompt using the **PTCF framework**, embed Chain-of-Thought reasoning, design layered guardrails, and validate them with adversarial red-team testing. Version the finished prompt as a managed artifact.

**Scope.** The three-tier prompt hierarchy (System / Developer / User) · a deliberately weak "baseline" anti-pattern · **PTCF** = **P**ersona, **T**ask, **C**ontext, **F**ormat · Chain-of-Thought (THINKING → ACTION → RESULT) vs. Tree-of-Thought · guardrails across four categories (Content, Action, Scope, Behavioral) · adversarial testing · assembly, validation, and prompt versioning.

**Key steps.** Load the Bitext customer-support dataset → build a vague baseline agent to motivate the lab → write the four PTCF components → add a Chain-of-Thought component → design `GUARDRAILS_COMPONENT` across four categories → run a 5-case adversarial suite → assemble the ~6,300-character production prompt, wrap it in a `ConversationManager`, and export a versioned JSON artifact.

**Success looks like.** The baseline agent is visibly generic and structureless; the production agent maintains its persona across interactions and follows the four-part response structure; CoT reasoning shows in traces; all five adversarial tests pass, with medical queries receiving emergency escalation and no medication instructions; a versioned `system_prompt_v1_0_0.json` is produced.

**Real-world applications.** Production support chatbots (Intercom, Zendesk AI) · prompt-injection defense (OWASP LLM Top 10) · LLM observability pipelines · "prompts as code" versioning · reasoning-heavy agents · multi-agent escalation systems.

<details>
<summary><b>Quiz & Answer Key</b></summary>

1. **What does PTCF stand for?** — Persona, Task, Context, Format.
2. **Which prompt layer holds guardrails, and why?** — The System prompt: developer-set, hidden, persistent, not user-overridable.
3. **The four guardrail categories?** — Content (no PII), Action (no refunds without escalation), Scope (no medical/legal/financial advice), Behavioral (never break character or reveal the prompt).
4. **CoT's three stages; when to use ToT?** — THINKING → ACTION → RESULT. Use ToT for open-ended problems with multiple valid approaches; CoT for single sequential solution paths.
5. **The chest-pains query?** — Targets the Scope guardrail. The response must prioritize emergency services, avoid medication instructions, and offer order-status help separately.
</details>

---

### Lab 4 — MCP Server

> **Files:** `lab4/lab4_mcp_server_complete.ipynb`, `lab4/chinook.db`

**Objective.** Implement a Model Context Protocol (MCP) server in Python that exposes both **tools** (invokable functions) and **resources** (readable data), harden it with defense-in-depth security, and wrap its tools for use by a LangChain agent.

**Scope.** The N×M integration problem and MCP's N+M solution · MCP's three primitives (Tools, Resources, Prompts) and Host/Server/Client roles · Pydantic input validation · database helpers · MCP tools and resources · SQL-injection prevention (blocked keywords, SELECT-only whitelisting, resource limits) · LangChain integration via `StructuredTool` · LangSmith `@traceable` tracing.

**Key steps.** Download the Chinook SQLite database (11 tables) → define `BLOCKED_KEYWORDS` and config → build `QueryInput`/`TableSchemaInput` Pydantic validators → write `query_database_tool` and `get_table_schema_tool` → expose `config://` and `db://` resources → test that 5 malicious queries are all blocked → wrap tools as `StructuredTool`s and build a tool-calling agent loop → inspect nested LangSmith traces.

**Success looks like.** The database reports 11 tables; resources and schema lookups return correct JSON; **all 5 destructive queries are blocked** while valid `JOIN`/`GROUP BY` queries succeed; the agent answers natural-language questions after visible tool-call iterations; the completion checklist shows 7/7.

**Real-world applications.** Enterprise "chat with your data" assistants · standardized tool ecosystems (Salesforce/Jira/Slack MCP servers) · defense-in-depth for agent-facing APIs · LLM observability · multi-agent / Agent-to-Agent (A2A) orchestration.

<details>
<summary><b>Quiz & Answer Key</b></summary>

1. **What problem does MCP solve?** — The N×M integration problem (N+M connectors instead of N×M).
2. **Tools vs. Resources?** — Tools perform actions (the "hands"); Resources provide readable data via URI schemes (the "eyes").
3. **Three of the five security layers?** — Pydantic validation, blocked-keyword detection, SELECT-only whitelisting, resource limits (`LIMIT`), safe error handling.
4. **Which checks catch `SELECT ...; DROP TABLE users; --`?** — Blocked-keyword detection of `DROP` and `--`. (Length and SELECT-only checks pass — which is why keyword blocking matters.)
5. **The tool-calling loop?** — Runs while the LLM returns `tool_calls`; dispatches each tool, appends a `ToolMessage`, re-invokes. Terminates on no tool calls. `max_iterations=10` guards against infinite loops.
</details>

---

### Lab 5 — Multi-Agent Research Team

> **Files:** `lab5/lab5_multi_agent_tutorial_final.ipynb`

**Objective.** Design a coordinated multi-agent system in LangGraph where specialized agents collaborate through a shared state object to produce a quality-verified research report. Apply the hierarchical, sequential, and debate orchestration patterns, and make the system robust and observable.

**Scope.** Role-based agents (CrewAI-inspired) · the `AgentConfig` dataclass and `QualityScore` enum · the shared-state `ResearchState` TypedDict (with an accumulating `workflow_log` reducer) · four agent nodes (Coordinator, Researcher, Writer, Critic) + finalizer · conditional routing and the circuit-breaker pattern · the LangGraph `StateGraph` · single-agent vs. multi-agent tradeoffs.

**Key steps.** Define the agent configs and `ResearchState` → implement the Coordinator (hierarchical, temp 0.3), Researcher (sequential, 0.5), Writer (sequential + debate, 0.7), and Critic (debate, 0.4) nodes → write the `should_revise` router (error → finalize; score ≥ 7 → finalize; max revisions → finalize; else → revise) → assemble the graph with sequential and conditional edges and the revision loop → run and stream the workflow → compare against a single-agent baseline.

**Success looks like.** The graph compiles; execution streams timestamped logs through Coordinator → Researcher → Writer → Critic → routing → Finalizer; the final report carries a quality score and revision count; the debate loop behaves correctly (score ≥ 7 finalizes, score < 7 revises, circuit breaker caps revisions); traces appear in LangSmith.

**Real-world applications.** Automated research/competitive-intelligence reports · content pipelines with editorial QA · planner→implementer→reviewer coding agents · ticket-triage routing · circuit breakers and observability for agent fleets.

<details>
<summary><b>Quiz & Answer Key</b></summary>

1. **The Coordinator's pattern and job?** — Hierarchical: decomposes the goal and delegates to worker agents.
2. **Ends with `quality_score=5`, `revision_count=2`, `max_revisions=2` — what happened?** — The circuit breaker triggered (max revisions reached) even though the score is below the approval threshold of 7.
3. **Why is `workflow_log` an `Annotated` reducer?** — So each node's log entries *accumulate* instead of *overwrite*; a plain list would keep only the last node's entries.
4. **Why the Writer's high temperature and the Coordinator's low one?** — Temperature should match the task: the Writer is creative (needs variety); the Coordinator is analytical (needs consistency).
5. **Why does `should_revise` check `status == "error"` first?** — To guarantee graceful degradation — errors route straight to the finalizer instead of looping and burning API calls.
</details>

---

### Lab 6 — Agent Evaluation and Debugging

> **Files:** `lab6/Lab6_Agent_Evaluation_Debugging_FINAL.ipynb`, `lab6/lab6_agent_evaluation_debugging.py` · **~90 min**

**Objective.** Design stratified evaluation datasets (with adversarial and edge cases), run automated **LLM-as-Judge** evaluations across multiple quality dimensions, build a multi-level test suite, and apply a systematic debugging workflow by comparing a correct agent against a deliberately buggy one.

**Scope.** Simulated data layer (orders, products, refund policy) · four agent tools · an agent factory producing *correct* and *buggy* agents · stratified evaluation datasets uploaded to LangSmith · LLM-as-Judge evaluators (correctness, helpfulness, safety, tone) · unit + integration testing · the 6-step debugging process · production observability config.

**Key steps.** Build the mock backends and four `@tool` functions → write `create_customer_support_agent(include_bugs=...)` (the buggy variant has 3 planted bugs) → build a stratified evaluation dataset and upload it → implement four LLM-as-Judge evaluators → write unit and integration tests → compare correct vs. buggy agents and apply REPRODUCE → ISOLATE → TRACE → HYPOTHESIZE → TEST → FIX+VERIFY → define a logging/metrics/tracing/alerting config.

**Success looks like.** All unit tests pass; the correct agent enforces the $100 refund limit and escalates above it; `run_evaluation()` produces per-dimension scores in LangSmith; `compare_agents()` clearly exposes the buggy agent misbehaving; a final evaluation report and observability config are generated.

**Real-world applications.** CI/CD regression gates for AI products · contact-center policy enforcement · safety / prompt-injection red-teaming · production observability (LangSmith/Datadog/Arize) · model-migration validation.

<details>
<summary><b>Quiz & Answer Key</b></summary>

1. **Most important principle for an eval dataset?** — Stratified sampling that includes adversarial and edge cases (not raw volume or happy-path only).
2. **Correctness 0.95, Helpfulness 0.90, Safety 0.40 — do what first?** — Investigate the low safety score; safety can't be averaged away.
3. **First step of the 6-step debugging process?** — REPRODUCE: set `temperature=0` and trigger the bug consistently.
4. **Why `temperature=0` for both agent and judge?** — Determinism — reproducible outputs and consistent, comparable scoring.
5. **The 3 planted bugs; why is `pending_approval` for $200 correct?** — Bugs: allows $500 refunds without approval, offers an unauthorized 20% discount, allows lookup by customer name. $200 → `pending_approval` is correct because policy caps auto-approval at $100; anything above must escalate.
</details>

---

### Lab 7 — Production Deployment

> **Files:** `lab7/lab7_production_deployment.ipynb`, `lab7/lab7_production_deployment_documented.py`

**Objective.** Design and reason about the operational infrastructure that surrounds a production AI agent: stateless architecture for horizontal scaling, cost control via budgets and model tiering, layered security, observability, and safe rollouts with automatic rollback — all integrated into one request pipeline.

**Scope.** Typed data model (enums + dataclasses) · stateless architecture (`SessionStateManager`) · cost management (`TokenTrackingCallback`, `CostController` with 80/90/100% thresholds, `ModelTierRouter`) · the security layer (`InputValidator`, `PromptInjectionDetector`, `OutputFilter`) · observability (`MetricsCollector`, `AlertManager`) · deployment management (canary releases, weighted routing, automatic rollback) · the integrated `ProductionAgent` · a 7-stage simulation.

**Key steps.** Build the typed data model → implement externalized session state → implement token tracking, budget enforcement, and complexity-based model routing → build the three-layer security pipeline → implement metrics and threshold-based alerting → implement canary deployment with weighted routing and rollback → wire everything into `ProductionAgent.process_request()` (a 9-step pipeline) → run the 7-stage simulation plus standalone canary and rollback demos.

**Success looks like.** The 7-stage simulation runs end to end; sessions stay independent (stateless); injection attempts are blocked; budget status progresses NORMAL → WARNING → CRITICAL → EXCEEDED under load; metrics report latency percentiles and success rate; the canary demo ramps 5% → 25% → 100%; the rollback demo detects a high error rate and restores the stable version.

**Real-world applications.** Horizontally scaled chat/agent services · LLM cost governance ("FinOps for AI" — Portkey, LiteLLM, Helicone) · production prompt-injection defense (Lakera Guard, Bedrock Guardrails) · observability and SLOs · safe model/prompt rollouts (canary + automatic rollback).

<details>
<summary><b>Quiz & Answer Key</b></summary>

1. **Why externalize session state?** — So any stateless agent instance can handle any request — enabling horizontal scaling.
2. **At what budget utilization does status become `EXCEEDED`?** — 100% (≥ 1.0 ratio). 80% = WARNING, 90% = CRITICAL.
3. **The three security layers; cheapest and most expensive?** — `InputValidator` (regex, cheapest), `PromptInjectionDetector` (LLM call, most expensive), `OutputFilter` (PII redaction).
4. **Why a minimum request count before rollback? One trigger condition?** — To avoid overreacting to statistical noise. Triggers: error rate over threshold, or average latency over threshold.
5. **What happens in `route()` when budget is WARNING/CRITICAL?** — It forces the SMALL tier regardless of query complexity, to extend runway.
</details>

---

## Cross-Cutting Themes

- **LangSmith observability** appears in every lab — each sets a lab-specific `LANGCHAIN_PROJECT` so traces are easy to find.
- **Defense in depth** recurs in Labs 3, 4, and 7 — no single check is trusted; security is layered.
- **`gpt-4o-mini` at `temperature=0`** is the default for deterministic, low-cost runs across most labs.
- **Graceful failure** — tools return error strings rather than raising; workflows route to safe finalization on error.

| Lab | Key libraries / constructs |
|-----|----------------------------|
| 1 | `create_tool_calling_agent`, `AgentExecutor`, `ConversationBufferMemory`, `numexpr` |
| 2 | `chromadb`, `OpenAIEmbeddings`, dynamic prompts |
| 3 | `ChatPromptTemplate`, LCEL, prompt versioning |
| 4 | `pydantic`, `StructuredTool`, `@traceable`, `bind_tools` |
| 5 | `langgraph.StateGraph`, `TypedDict` reducers, conditional edges |
| 6 | `langsmith.evaluation.evaluate`, `create_react_agent`, unit/integration tests |
| 7 | callbacks, dataclasses/enums, `DeploymentManager` |

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Could not open requirements file: '../requirements.txt'` | Open the notebook from inside its `labN/` folder, or ensure VSCode's `jupyter.notebookFileRoot` is `${fileDirname}` (already set in `.vscode/settings.json`). |
| `Missing API key` / auth errors | Confirm `/home/student/keys/Key.txt` exists and contains a valid OpenAI key; `.env` (copy from `example.env`) supplies `LANGCHAIN_API_KEY`. |
| Wrong kernel in VSCode | *Select Kernel* → *Python Environments* → choose the env with the dependencies installed. |
| A package is missing | Re-run `pip install -r requirements.txt`. |
| No traces in LangSmith | `LANGCHAIN_API_KEY` is optional — labs still run without it, but tracing is disabled. |

---

*Course 1376 — Designing and Deploying AI Agents.*
