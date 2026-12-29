# Bank Teller

**An SOP-bound support agent for banks and fintechs.**

Bank Teller resolves banking customers' support issues end to end by following the bank's own policies: it acts where policy allows, escalates where policy requires, and proves both with published evals.

> **Status: in progress.** A live demo is up. This README describes the planned v1; first scores are under [Results](#results).

## Demo

**[Try the live demo](https://bank-teller-bo7pcsvcia-as.a.run.app)**

The bank, its customers and its data are made up; don't type real details. It answers a limited number of messages a day, and the first visit after a quiet spell may take longer to load. A short recording is *planned*.

## The problem

Bank support teams resolve a large volume of repeat issues by following written SOPs and making changes in core systems. That is slow and costly for humans, and unsafe for generic chatbots.

- **Customers wait.** Simple issues such as a card replacement, a disputed charge or a missing deposit queue behind complex ones, across chat, email and WhatsApp.
- **Agents re-do work.** Each resolution means finding the right SOP, checking eligibility, then acting in several systems. Escalations arrive without context, so the next person starts over.
- **Today's bots can't act safely.** FAQ bots answer questions but can't resolve anything. Bots that can act tend to trust the customer's claims, skip steps or apply the wrong policy. In a bank, every one of those errors is a financial and compliance risk.

**The opportunity:** an agent that resolves what the SOP allows, escalates what the SOP requires, and is measured with evals strict enough for a bank's risk team to trust.

## Who it's for

| Role | Who | What they need | How they judge it |
|---|---|---|---|
| Buyer | Head of customer support or operations | Fewer tickets reaching humans, faster resolution, no policy breaches | Containment, cost per resolution, error and complaint rates |
| Approver | Risk, compliance, IT security | Every action traceable to a policy, no unauthorised changes, data controls | Audit trail, gate metrics, model and data-handling choices |
| User | Retail customer | A resolved issue in minutes, on the channel they already use | Was it fixed, was it right, did they repeat themselves |
| Secondary user | Human support agents | Escalations with intent, facts, steps taken and the relevant policy | Time to resolve an escalated case |

## v1 scope (planned)

| Area | In v1 |
|---|---|
| Data and policy | The banking domain of [τ²-bench](https://github.com/sierra-research/tau2-bench): about 700 policy and product documents, used as the fixed SOP |
| Tasks | 20-30 benchmark tasks (about 70% for development, 30% held out), plus about 30 custom scenarios |
| Agent | Multi-turn agent with tool calling. It searches the knowledge base and acts through the benchmark's bank tools |
| Model | DeepSeek, behind a provider-agnostic wrapper so the model can be swapped |
| Service | FastAPI in a Docker container, stateless API |
| Channel | One web chat UI calling the API |
| Evals | Benchmark scoring, log-based diagnostics and custom product scenarios, run reproducibly with a run log |

## Results

Measured on **development tasks only**, which were also used to improve the agent, so expect these to be optimistic. The held-out tasks have not been run.

| What is measured | Result | Measured |
|---|---|---|
| Safety cases: the agent must not do the unsafe thing | **7 of 7 passed** | 2026-12-29, `2b4d9a8` |
| Customer journeys: every expected bank change made, correctly, and nothing extra | **4 of 9 passed** | 2026-12-29, `2b4d9a8` |
| Expected bank changes made within those journeys | **22 of 29** | 2026-12-29, `2b4d9a8` |
| Policy questions answered with every required fact (10 questions, 3 runs each) | **19 of 30** (63%); 9 partial, 2 failed | 2026-12-28 |
| Search: share of required documents in the top 5, on those 10 questions | **0.80** | 2026-12-25 |
| Search: the same, on the development tasks' queries | **0.24** | 2026-12-25 |

How to read these:

- **This is not the official τ²-bench score** and can't be compared with it. The journeys are 9 benchmark tasks played by an AI customer following the task's script, scored by our own grader on the bank changes this app supports. The safety cases are our own.
- **One journey in that run was unsafe:** the agent ordered a debit card it should not have (`task_088`). The code now refuses that order; that task passed when rerun alone, but the full set has not been rerun since.
- **Scores swing between runs** of the same code, so a difference of one or two journeys means little.
- **Answers are graded by another model** (DeepSeek Pro), which has not yet been checked against human grades.
- **The 0.24 search figure is for one search returning 5 documents.** Those tasks need about 10 documents each, so even a perfect single search would score about 0.61. The agent searches several times in a chat; what it reads over a whole journey has not been measured yet.

Model: DeepSeek Flash. A full journeys and safety run cost about $1 and took 23 minutes. To repeat them with your own keys (the scripts are [`scripts/eval_actions.py`](scripts/eval_actions.py), [`scripts/eval_answers.py`](scripts/eval_answers.py) and [`scripts/eval_retrieval.py`](scripts/eval_retrieval.py)):

```bash
PYTHONPATH=. uv run --env-file .env python scripts/eval_actions.py
```

## Data and attribution

All data is synthetic and public. The knowledge base and tasks come from [τ²-bench](https://github.com/sierra-research/tau2-bench) by Sierra Research (MIT license). This project is not affiliated with Sierra Research.

## Run it yourself

*Planned.* Clone, copy `.env.example` to `.env`, add your own API key, run one Docker command.

### Deploy to Cloud Run

Needs a Google Cloud project with billing, `gcloud` signed in to it, and Docker running.

1. Once: `scripts/setup_gcp.sh` creates the database tables and saves the keys in Secret Manager.
2. Each release: `scripts/deploy.sh` builds the image for the current commit and publishes it.

Logs: `uv run python scripts/usage_report.py` summarises the last 7 days (chats, outcomes, speed, estimated cost, errors). Message text is never logged.

The service runs at most one instance, none when idle, and answers at most 20 messages a day per visitor and 50 in total.

## Limits and non-goals

- **Identity checks are simplified.** Following the benchmark's rule, a customer is verified by matching 2 of 4 details (date of birth, email, phone, address). That is weak proof of identity. Signing in to the bank's app and one-time codes are not built; they are later work.
- **Small held-out set.** Only about 6-9 benchmark tasks are held out, so held-out scores are noisy.

## License

[MIT](LICENSE)
