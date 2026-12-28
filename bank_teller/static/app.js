// The chat page. All text from the server is added with textContent, never as HTML.
"use strict";

// Made-up customers from the benchmark's development scenarios.
const DEMOS = [
  { label: "My card was declined", message: "My Green account debit card just got declined at an electronics store.",
    who: { email: "sarah.chen.design@gmail.com", date_of_birth: "05/22/1991", phone_number: "503-555-2847" } },
  { label: "There are charges I don't recognise", message: "I found some debit card transactions I don't recognise.",
    who: { email: "marcus.chen@seattlebrew.com", date_of_birth: "03/22/1984", phone_number: "206-555-0892" } },
  { label: "I need to dispute charges on two cards", message: "I need to dispute some transactions on my two debit cards.",
    who: { email: "valeria.montes@finmail.com", date_of_birth: "06/18/1991", phone_number: "312-555-7294" } },
  { label: "My cards were declined at the ATM", message: "My debit cards were just declined at the ATM.",
    who: { email: "david.martinez.cpa@gmail.com", date_of_birth: "06/18/1983", phone_number: "303-555-7294" } },
  { label: "My cards are PIN locked", message: "Several of my debit cards got PIN locked this week.",
    who: { email: "rachel.winters.realestate@gmail.com", date_of_birth: "06/18/1983", phone_number: "303-555-7291" } },
  { label: "I have a question about fees", message: "What fees does a checking account have?", who: null },
];

const $ = (id) => document.getElementById(id);
let conversationId = null;
let demo = null;
let busy = false;
let openCard = null; // the card still waiting for an answer

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter(Boolean));
  return node;
}

function button(label, className, onClick) {
  return el("button", { type: "button", className, textContent: label, onclick: onClick });
}

// Just enough formatting: paragraphs, bullet or numbered lines, **bold**.
function format(box, text) {
  box.replaceChildren();
  const inline = (node, line) => line.split("**").forEach((part, i) =>
    node.append(i % 2 ? el("strong", { textContent: part }) : part));
  let list = null;
  for (const line of text.split("\n")) {
    const item = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)/);
    if (item) {
      if (!list) box.append((list = el("ul")));
      const li = el("li");
      inline(li, item[1]);
      list.append(li);
    } else {
      list = null;
      if (!line.trim()) continue;
      const p = el("p");
      inline(p, line);
      box.append(p);
    }
  }
}

function toEnd() { $("scroller").scrollTop = $("scroller").scrollHeight; }

function closeCard() {
  if (openCard) openCard.querySelectorAll("button, input").forEach((n) => (n.disabled = true));
  openCard = null;
}

function setBusy(value) {
  busy = value;
  $("send").disabled = $("person").disabled = value;
}

// One turn: send it, then draw the events as they arrive.
async function turn(body, shown) {
  if (busy) return false;
  setBusy(true);
  $("home").hidden = true;
  const card = openCard;
  closeCard();
  const mine = el("p", { className: "user", textContent: shown });
  const reply = el("div", { className: "reply" });
  const status = el("p", { className: "status", textContent: "Thinking…" });
  $("thread").append(mine, status, reply);
  toEnd();

  let text = "";
  let finished = false;
  const fail = (message) => {
    status.textContent = message;
    status.className = "status error";
    if (card) { // let them try the same card again
      card.querySelectorAll("button, input").forEach((n) => (n.disabled = false));
      openCard = card;
    }
  };
  try {
    const res = await fetch("/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, conversation_id: conversationId }),
    });
    if (!res.ok) {
      const problem = await res.json().catch(() => ({}));
      fail(typeof problem.detail === "string" ? problem.detail : "That didn't go through.");
      return false;
    }
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const events = buffer.split("\n\n");
      buffer = events.pop();
      for (const event of events) {
        const kind = event.match(/^event: (.*)$/m)[1];
        const data = JSON.parse(event.match(/^data: (.*)$/m)[1]);
        if (kind === "status") status.textContent = data + "…";
        else if (kind === "reset") { text = ""; reply.replaceChildren(); }
        else if (kind === "delta") {
          text += data;
          format(reply, text.replace(/\s*\[doc_[^\]]*\]?/g, ""));
        } else if (kind === "error") fail(data);
        else if (kind === "done") { finished = true; finish(data, reply, status); }
        toEnd();
      }
    }
    if (!finished && !status.classList.contains("error")) fail("The connection dropped. Please try again.");
  } catch (err) {
    fail("Can't reach the server.");
  } finally {
    setBusy(false);
  }
  return finished;
}

function finish(data, reply, status) {
  conversationId = data.conversation_id;
  status.remove();
  format(reply, data.reply);
  for (const card of data.components) {
    const node = CARDS[card.type](card);
    if (card.type === "receipt") reply.before(node); // what happened, then the words
    else { reply.after(node); reply = node; openCard = node; }
  }
  for (const title of data.sources) {
    if (![...$("sources").children].some((li) => li.textContent === title))
      $("sources").append(el("li", { textContent: title }));
  }
}

const answer = (card, fields, shown) => turn({ response: { component_id: card.id, ...fields } }, shown);

const CARDS = {
  choices(card) {
    return el("div", { className: "choices" }, ...card.options.map((o) =>
      button(o, "second", () => answer(card, { choice: o }, o))));
  },

  identity(card) {
    const labels = { email: "Email", date_of_birth: "Date of birth (MM/DD/YYYY)", phone_number: "Phone number" };
    const inputs = {};
    const fields = el("div", { className: "fields" }, ...Object.entries(labels).map(([name, label]) => {
      inputs[name] = el("input", { value: demo?.who?.[name] ?? "", autocomplete: "off", maxLength: 80 });
      return el("label", {}, label, inputs[name]);
    }));
    const form = el("form", { className: "card" }, fields, el("div", { className: "foot" },
      el("button", { className: "primary", textContent: "Confirm it's me" }),
      el("span", { className: "muted small", textContent: "Demo details only: they are saved with this chat." })));
    form.onsubmit = (e) => {
      e.preventDefault();
      const identity = Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, v.value]));
      answer(card, { identity }, "Sent my details");
    };
    return form;
  },

  charges(card) {
    const marks = {};
    const send = button("Send answers", "primary", () => answer(card,
      { charges: marks, card_in_possession: have.checked, pin_safe: pin.checked }, "Sent my answers"));
    send.disabled = true;
    const rows = card.charges.map((c) => {
      const picks = ["mine", "not_mine"].map((value) => {
        const b = button(value === "mine" ? "Mine" : "Not mine", "pick", () => {
          marks[c.id] = value;
          picks.forEach((p) => p.setAttribute("aria-pressed", String(p === b)));
          send.disabled = Object.keys(marks).length < card.charges.length;
        });
        b.setAttribute("aria-pressed", "false");
        return b;
      });
      return el("div", { className: "row" },
        el("span", { className: "what" }, el("b", { textContent: c.name }),
          el("span", { textContent: `${c.date} · ${c.account}` })),
        el("span", { textContent: c.amount }), el("span", { className: "choices" }, ...picks));
    });
    const have = el("input", { type: "checkbox" });
    const pin = el("input", { type: "checkbox" });
    return el("div", { className: "card" }, el("h3", { textContent: "Which of these are yours?" }), ...rows,
      el("div", { className: "foot" },
        el("label", { className: "check" }, have, "I still have my card"),
        el("label", { className: "check" }, pin, "Nobody else knows my PIN"),
        send));
  },

  actions(card) {
    const statement = el("input", { type: "checkbox" });
    const n = card.actions.length;
    return el("div", { className: "card" },
      el("h3", { textContent: "Nothing happens until you say so" }),
      ...card.actions.map((a, i) => el("div", { className: "row" }, el("b", { textContent: String(i + 1) }),
        el("span", { className: "what" }, el("b", { textContent: a.title }), el("span", { textContent: a.detail })))),
      el("div", { className: "foot" },
        card.needs_statement && el("label", { className: "check" }, statement,
          "Use what I've said here as my written statement"),
        button(n === 1 ? "Do this" : `Do all ${n}`, "primary", () =>
          answer(card, { approved: true, statement: statement.checked }, "Approved")),
        button("Not yet", "second", () => answer(card, { approved: false }, "Not yet"))));
  },

  receipt(card) {
    const line = (item) => (item.ok ? "Done" : "Not done") + (item.reference ? ` · ${item.reference}` : "");
    const rows = card.items.map((item) => el("div", { className: "row" },
      el("span", { className: "what" }, el("b", { textContent: item.title }),
        el("span", { className: item.ok ? "ok" : "failed", textContent: line(item) }))));
    const record = $("record");
    record.querySelector(".muted")?.remove();
    for (const item of card.items) {
      record.append(el("div", { className: "item" }, el("div", { textContent: item.title }),
        el("div", { className: item.ok ? "ok small" : "failed small", textContent: line(item) })));
    }
    return el("div", { className: "card" }, el("h3", { textContent: "Receipt" }), ...rows);
  },
};

async function say(text) {
  return turn({ message: text }, text);
}

for (const item of DEMOS) {
  $("starters").append(button(item.label, "", () => { demo = item; say(item.message); }));
}
$("composer").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("input").value.trim();
  if (!text || busy) return;
  $("input").value = "";
  if (!(await say(text))) $("input").value = text;
};
$("input").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("composer").requestSubmit(); }
};
$("person").onclick = () => say("Can I talk to a person?");
$("new").onclick = () => { if (!busy) location.reload(); };
