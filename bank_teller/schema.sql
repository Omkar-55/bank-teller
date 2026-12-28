-- What the app saves: chats and an audit log (decisions D33-D35).
-- Safe to run again: existing tables are left as they are.

-- One row per chat: its current state.
create table if not exists conversations (
    id                   uuid primary key default gen_random_uuid(),
    user_id              text,  -- empty until the customer is verified
    failed_verifications integer not null default 0,
    escalated            boolean not null default false,
    retrieved_docs       jsonb not null default '{}',  -- doc id -> title, for citations
    created_at           timestamptz not null default now()
);

-- One row per message. Not masked: the model rereads these (D35).
create table if not exists messages (
    id              bigint generated always as identity primary key,  -- gives the order
    conversation_id uuid not null references conversations (id) on delete cascade,
    role            text not null check (role in ('user', 'assistant', 'tool')),
    content         text not null default '',   -- readable text
    payload         jsonb not null,             -- the exact message the model sees
    citations       jsonb not null default '[]',
    model           text,                       -- which model wrote it (agent replies only)
    created_at      timestamptz not null default now()
);

create index if not exists messages_by_conversation on messages (conversation_id, id);

-- Added after the table first existed: "create table if not exists" skips existing
-- tables, so new columns need their own statement. All empty for non-model messages.
alter table messages
    add column if not exists thinking          boolean,  -- was thinking mode on
    add column if not exists prompt_tokens     integer,
    add column if not exists completion_tokens integer,
    add column if not exists latency_s         real;     -- model response time, seconds

-- One row per tool call. Masked before saving.
create table if not exists audit_log (
    id              bigint generated always as identity primary key,
    conversation_id uuid not null references conversations (id) on delete cascade,
    tool            text not null,
    details         jsonb not null default '{}',
    policies        jsonb not null default '[]',
    outcome         text not null check (outcome in ('ok', 'refused', 'error')),
    created_at      timestamptz not null default now()
);

create index if not exists audit_log_by_conversation on audit_log (conversation_id, id);

-- Added for the chat store: a reloaded chat keeps its thinking setting (D37).
alter table conversations
    add column if not exists thinking boolean not null default true;

-- Option A: each chat keeps its own approved bank changes, and the card awaiting an answer.
alter table conversations
    add column if not exists bank_actions jsonb not null default '[]',
    add column if not exists pending      jsonb;
