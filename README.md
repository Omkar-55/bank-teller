# Bank Teller

**An SOP-bound support agent for banks and fintechs.**

Bank Teller resolves banking customers' support issues end to end by following the bank's own policies: it acts where policy allows, escalates where policy requires, and proves both with published evals.

> **Status: in progress.** A live demo is up. This README describes the planned v1; no scores are published yet.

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

*None yet.* Scores will be published here once evals run in CI: benchmark pass rate on development and held-out tasks, custom-scenario results, and links to the run logs.

| Metric | Dev | Held-out |
|---|---|---|
| Benchmark task pass rate | not yet measured | not yet measured |
| Custom scenarios | not yet measured | not yet measured |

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
