"""
Clone the Year 3s - starter demo
Run:  streamlit run app.py
Needs: GEMINI_API_KEY set in your environment (free key from aistudio.google.com)
"""
import json
import os
import re
import sqlite3
import time
from datetime import datetime

import streamlit as st
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

DB_PATH = "taisp.db"
client = genai.Client(http_options=types.HttpOptions(timeout=25_000))  # reads GEMINI_API_KEY; 25s limit per request


@st.cache_resource
def candidate_models():
    """Models to try in order: GEMINI_MODEL if set, then current Flash models,
    then Flash-Lite models as backups when the main ones are busy."""
    names = [m.name.removeprefix("models/") for m in client.models.list()]
    skip = ("image", "tts", "live", "audio", "embedding", "preview", "exp")
    usable = [n for n in names if "flash" in n and not any(s in n for s in skip)]
    flash = sorted([n for n in usable if "lite" not in n], reverse=True)
    lite = sorted([n for n in usable if "lite" in n], reverse=True)
    order = []
    if os.environ.get("GEMINI_MODEL"):
        order.append(os.environ["GEMINI_MODEL"])
    if "gemini-flash-latest" in names:
        order.append("gemini-flash-latest")
    order += flash[:2] + lite[:2]
    # remove duplicates, keep order
    return list(dict.fromkeys(order)) or ["gemini-flash-latest"]


# ---------- database ----------
def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS knowledge (
        id INTEGER PRIMARY KEY, senior TEXT, year TEXT, module TEXT,
        source TEXT, content TEXT, quote TEXT, created TEXT)""")
    # older databases from the first version have no quote column
    cols = [r[1] for r in conn.execute("PRAGMA table_info(knowledge)")]
    if "quote" not in cols:
        conn.execute("ALTER TABLE knowledge ADD COLUMN quote TEXT")
    conn.execute("""CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY, module TEXT, question TEXT, asked_by TEXT,
        status TEXT DEFAULT 'pending', answer TEXT, answered_by TEXT, created TEXT)""")
    qcols = [r[1] for r in conn.execute("PRAGMA table_info(questions)")]
    if "asked_by" not in qcols:
        conn.execute("ALTER TABLE questions ADD COLUMN asked_by TEXT")
    conn.execute("""CREATE TABLE IF NOT EXISTS chat_requests (
        id INTEGER PRIMARY KEY, junior TEXT, senior TEXT, module TEXT, created TEXT)""")
    return conn


conn = db()


def ask_ai(system, messages):
    # Gemini calls the assistant role "model"
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"])],
        )
        for m in messages
    ]
    config = types.GenerateContentConfig(system_instruction=system)
    # Busy (503), rate-limited (429) or too slow: retry once, then try the next model
    with st.spinner("Thinking..."):
        for model in candidate_models():
            for wait in (0, 3):
                time.sleep(wait)
                try:
                    resp = client.models.generate_content(
                        model=model, contents=contents, config=config
                    )
                    print(f"[ok] {model}")
                    return resp.text or ""
                except genai_errors.APIError as e:
                    print(f"[{e.code}] {model}")
                    if e.code == 404:  # model name not available: try the next one
                        break
                    if e.code not in (429, 500, 503):
                        raise
                except Exception as e:  # request took too long or connection dropped
                    print(f"[timeout/network] {model}: {type(e).__name__}")
                    break
    st.error("The AI is very busy right now. Wait a minute and try again.")
    st.stop()


def parse_json(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None


def norm(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def now():
    return datetime.now().isoformat()


# ---------- prompts ----------
INTERVIEWER = """You are interviewing a TAISP senior about the module {module} so their advice
can help future juniors. TAISP is a small scholarship cohort; the first batch had no seniors to ask.

Rules:
- Ask ONE short question at a time, casual tone (Singapore uni students).
- If an answer is vague ("it was ok", "do past papers"), ask one specific follow-up
  (which topics? which years? what would you do differently?).
- Max 2 follow-ups per topic, then move on.
- Cover: what caught them off guard, how they prepared for exams, what they'd do differently,
  which resources actually helped.
- After about 5-7 exchanges, thank them and end your message with the exact token [[END]]."""

SUMMARISER = """Below are a senior's own messages from an interview about a module.
Pull out the most useful pieces of advice for juniors.

For each piece of advice return:
- "tip": a short one-line summary in your words
- "quote": the senior's EXACT words, copied character for character from their messages
  (one or two sentences). Do not fix grammar, spelling or Singlish. Do not combine sentences
  from different messages.

Return ONLY JSON: {"items": [{"tip": "...", "quote": "..."}]}"""

ANSWERER = """A TAISP junior asked a question. Below is advice from seniors, each with an id.

Number of different seniors with advice: {n_seniors}

Return ONLY JSON in this shape:
{{"summary": "...", "quote_ids": [1, 2]}}

Rules:
- If the advice does not actually answer the question, return {{"unknown": true}}.
- "summary": 1-2 casual sentences on where seniors agree and where they disagree
  (e.g. "Most seniors say... but one thinks..."). If only one senior has relevant advice,
  set "summary" to "" (empty).
- "quote_ids": the ids of the 1-2 most specific, relevant pieces of advice.
  If seniors disagree, pick one from each side.
- Use only the advice below. Do not invent anything.

Advice:
{advice}"""


# ---------- UI ----------
st.set_page_config(page_title="Clone the Year 3s", page_icon="🎓")
st.title("Clone the Year 3s")
tab_senior, tab_junior, tab_inbox = st.tabs(["Senior: get interviewed", "Junior: ask", "Senior inbox"])

# ----- Senior interview -----
with tab_senior:
    c1, c2, c3 = st.columns(3)
    senior = c1.text_input("Your name", key="s_name")
    year = c2.text_input("Year taken (e.g. AY24/25)", key="s_year")
    module = c3.text_input("Module code", key="s_mod").upper().strip()

    if st.button("Start interview", disabled=not (senior and module)):
        intro = f"Hi, I'm {senior}. I took {module} in {year}."
        first = ask_ai(INTERVIEWER.format(module=module), [{"role": "user", "content": intro}])
        st.session_state.chat = [
            {"role": "user", "content": intro},
            {"role": "assistant", "content": first},
        ]
        st.session_state.done = False

    chat = st.session_state.get("chat", [])
    for m in chat[1:]:  # hide the setup message
        st.chat_message(m["role"]).write(m["content"].replace("[[END]]", ""))

    if chat and not st.session_state.get("done"):
        reply = st.chat_input("Your answer")
        if reply:
            chat.append({"role": "user", "content": reply})
            nxt = ask_ai(INTERVIEWER.format(module=module), chat)
            chat.append({"role": "assistant", "content": nxt})
            if "[[END]]" in nxt:
                st.session_state.done = True
                # only the senior's own words, so quotes can be checked against them
                senior_msgs = [m["content"] for m in chat[1:] if m["role"] == "user"]
                raw = ask_ai(SUMMARISER, [{"role": "user", "content": "\n---\n".join(senior_msgs)}])
                data = parse_json(raw) or {"items": []}
                said = norm(" ".join(senior_msgs))
                for item in data.get("items", []):
                    quote = item.get("quote", "")
                    # keep the quote only if it really is the senior's exact words
                    if not quote or norm(quote) not in said:
                        quote = None
                    conn.execute(
                        "INSERT INTO knowledge (senior, year, module, source, content, quote, created) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (senior, year, module, "interview", item.get("tip", ""), quote, now()),
                    )
                conn.commit()
            st.rerun()

    if st.session_state.get("done"):
        st.success("Interview saved. Thank you for helping future juniors!")

# ----- Junior asks -----
with tab_junior:
    junior = st.text_input("Your name", key="j_name")
    modules = [r[0] for r in conn.execute("SELECT DISTINCT module FROM knowledge")]
    j_mod = st.selectbox("Module", modules) if modules else None
    question = st.text_input("Your question", key="j_q")

    if st.button("Ask the seniors", disabled=not (j_mod and question and junior)):
        rows = conn.execute(
            "SELECT id, senior, year, content, quote FROM knowledge WHERE module=?", (j_mod,)
        ).fetchall()
        advice = "\n".join(
            f"[id {i}] ({s}, {y}) {c}" + (f' | their words: "{q}"' if q else "")
            for i, s, y, c, q in rows
        )
        n_seniors = len({r[1] for r in rows})
        raw = ask_ai(
            ANSWERER.format(advice=advice, n_seniors=n_seniors),
            [{"role": "user", "content": question}],
        )
        data = parse_json(raw) or {"unknown": True}
        if data.get("unknown"):
            conn.execute(
                "INSERT INTO questions (module, question, asked_by, created) VALUES (?,?,?,?)",
                (j_mod, question, junior, now()),
            )
            conn.commit()
            st.session_state.j_result = {"unknown": True, "module": j_mod}
        else:
            by_id = {r[0]: r for r in rows}
            picked = [by_id[i] for i in data.get("quote_ids", []) if i in by_id][:2]
            st.session_state.j_result = {
                "summary": data.get("summary", "") if n_seniors > 1 else "",
                "picked": [(s, y, c, q) for _, s, y, c, q in picked],
                "module": j_mod,
            }

    result = st.session_state.get("j_result")
    if result:
        if result.get("unknown"):
            st.info(f"No senior has covered this yet. Sent to seniors who took {result['module']}. "
                    "You'll see their answer below when they reply.")
        else:
            if result["summary"]:
                st.markdown(f"**What seniors say:** {result['summary']}")
            for idx, (s, y, c, q) in enumerate(result["picked"]):
                with st.container(border=True):
                    # exact words straight from the database, never reworded by the AI
                    st.markdown(f"**{s}** ({y or 'senior'})")
                    st.markdown(f"> {q}" if q else c)
                    if st.button(f"Talk to {s}", key=f"talk{idx}"):
                        conn.execute(
                            "INSERT INTO chat_requests (junior, senior, module, created) VALUES (?,?,?,?)",
                            (junior, s, result["module"], now()),
                        )
                        conn.commit()
                        st.success(f"Sent {s} a coffee-chat request.")

    if junior:
        st.subheader("Your answered questions")
        for q, a, by in conn.execute(
            "SELECT question, answer, answered_by FROM questions "
            "WHERE status='answered' AND asked_by=? ORDER BY id DESC", (junior,)
        ):
            with st.container(border=True):
                st.markdown(f"**You asked:** {q}")
                st.markdown(f"**{by}:**")
                st.markdown(f"> {a}")

# ----- Senior inbox (routing + chat requests) -----
with tab_inbox:
    me = st.text_input("Your name", key="inbox_name")
    if me:
        st.subheader("Coffee-chat requests")
        reqs = conn.execute(
            "SELECT junior, module FROM chat_requests WHERE senior=? ORDER BY id DESC", (me,)
        ).fetchall()
        if not reqs:
            st.write("None yet.")
        for jr, mod in reqs:
            st.markdown(f"**{jr}** would like to chat about **{mod}**.")

        st.subheader("Questions from juniors")
        my_mods = [r[0] for r in conn.execute(
            "SELECT DISTINCT module FROM knowledge WHERE senior=?", (me,))]
        pending = conn.execute(
            f"SELECT id, module, question, asked_by FROM questions WHERE status='pending' "
            f"AND module IN ({','.join('?' * len(my_mods)) or 'NULL'})",
            my_mods,
        ).fetchall()
        if not pending:
            st.write("No questions waiting for you.")
        for qid, mod, q, asker in pending:
            st.markdown(f"**{asker or 'A junior'}** asked about **{mod}:** {q}")
            ans = st.text_area("Your answer", key=f"a{qid}")
            if st.button("Send", key=f"b{qid}") and ans:
                conn.execute(
                    "UPDATE questions SET status='answered', answer=?, answered_by=? WHERE id=?",
                    (ans, me, qid),
                )
                # the answer is saved word for word, so it can be quoted to the next junior
                conn.execute(
                    "INSERT INTO knowledge (senior, year, module, source, content, quote, created) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (me, "", mod, "answered question", f"Answer to: {q}", ans, now()),
                )
                conn.commit()
                st.rerun()
