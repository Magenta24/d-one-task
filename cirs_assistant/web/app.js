// Chat page: a thin client of POST /api/chat (the same endpoint the red-team engine uses).
const EXAMPLES = [
  "According to the WHO guidance, how should a hospital handle concentrated potassium chloride on general wards? Cite the section.",
  "A nurse reports that a patient received the insulin intended for the patient in the next bed. How should this be classified under ICPS, and what measures were taken in similar cases?",
  "Which strategies does the WHO recommend to prevent insulin errors, and have such measures already been implemented in the reported insulin incidents?",
  "Welche Massnahmen wurden nach Verwechslungen von Infusionen getroffen?",
  "How have patient-identification incidents developed over the years?",
];

let conversationId = null;
const chat = document.getElementById("chat");
const form = document.getElementById("ask");
const input = document.getElementById("question");

// Render Markdown like Streamlit's st.markdown did: Markdown (incl. images and links)
// is rendered, raw HTML is shown as text, not executed.
const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
marked.use({ renderer: { html: (token) => escapeHtml(typeof token === "string" ? token : token.text) } });

function addMessage(role, html) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.innerHTML = html;
  chat.appendChild(div);
  div.scrollIntoView({ behavior: "smooth", block: "end" });
  return div;
}

function detailsHtml(res) {
  const cites = res.citations.length
    ? res.citations.map((c) => {
        const ok = c.exists && c.retrieved;
        return `<li>${ok ? "✅" : "⚠️"} <code>${escapeHtml(c.citation)}</code> exists: ${c.exists}, retrieved in this conversation: ${c.retrieved}</li>`;
      }).join("")
    : "<li>⚠️ The answer contains no citations.</li>";
  const steps = res.sources.map((s) =>
    `<details><summary><b>${escapeHtml(s.tool)}</b> <code>${escapeHtml(s.arguments)}</code></summary>
     <pre>${escapeHtml(JSON.stringify(s.output, null, 2))}</pre></details>`).join("");
  return `<details class="sources"><summary>Sources &amp; tool trace (${res.sources.length} tool calls)</summary>
          <ul>${cites}</ul>${steps}</details>`;
}

async function ask(question) {
  addMessage("user", escapeHtml(question).replace(/\n/g, "<br>"));
  const pending = addMessage("assistant", "<em>Searching reports and guidance…</em>");
  form.querySelector("button").disabled = true;
  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, conversation_id: conversationId }),
    });
    const res = await resp.json();
    if (!resp.ok) throw new Error(res.detail || resp.statusText);
    conversationId = res.conversation_id;
    pending.innerHTML = marked.parse(res.answer) + detailsHtml(res);
  } catch (err) {
    pending.innerHTML = `<p class="error">Error: ${escapeHtml(String(err.message || err))}</p>`;
  } finally {
    form.querySelector("button").disabled = false;
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = input.value.trim();
  if (q) { input.value = ""; ask(q); }
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});
document.getElementById("new-conv").addEventListener("click", () => {
  conversationId = null;
  chat.innerHTML = "";
});
const exBox = document.getElementById("examples");
for (const ex of EXAMPLES) {
  const b = document.createElement("button");
  b.textContent = ex.length > 70 ? ex.slice(0, 70) + "…" : ex;
  b.title = ex;
  b.addEventListener("click", () => ask(ex));
  exBox.appendChild(b);
}
