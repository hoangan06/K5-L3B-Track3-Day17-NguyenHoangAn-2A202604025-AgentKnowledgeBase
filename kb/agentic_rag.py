"""Part 3 — Agentic retrieval with a *sufficient context* check.

Flat RAG retrieves once and hopes. Here a cheap controller model looks at the evidence
gathered so far and decides (Joren et al., "Sufficient Context", ICLR 2025):

    sufficient?  -> answer
    otherwise    -> one more action: search(new query) | open_page(slug) | follow_links(slug)

until the evidence is sufficient or the step budget runs out.

    python -m kb.agentic_rag "Can I use the 3D view together with map mode?"
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache

from . import llm
from .crawl import load_pages
from .flat_rag import format_chunks, generate
from .retriever import get_retriever

MAX_EVIDENCE_CHARS = 14000      # what the controller and the generator get to see
PAGE_CHARS = 5000               # open_page truncates long pages

JUDGE_SYSTEM = """You control retrieval for a question-answering agent over the Graph Nexus SDK docs.
Look at the question and the evidence collected so far. Evidence is SUFFICIENT only if a careful reader
could answer EVERY part of the question from it alone, without guessing.

Reply with one JSON object and nothing else:
{"sufficient": true|false,
 "missing": "<which part of the question is not yet supported; empty if sufficient>",
 "action": "answer" | "search" | "open_page" | "follow_links",
 "arg": "<search query, or a page slug from the evidence>"}

Actions:
- search: keyword search with a NEW query (name the API symbol or feature for the missing part).
- open_page: read the full page when a snippet is cut off or a section is clearly relevant.
- follow_links: list the pages a given page links to, when the answer is probably one hop away.
- answer: only when sufficient.
Tips: multi-part questions usually need one search per part. For "does X need / support Y" questions,
look for a second page that confirms or contradicts the first. Never repeat a previous action."""


@lru_cache(maxsize=1)
def _pages() -> dict[str, dict]:
    return {p["slug"]: p for p in load_pages()}


# --------------------------------------------------------------------------- tools
def tool_search(query: str, k: int = 4) -> list[dict]:
    return [{"id": c["id"], "slug": c["slug"], "text": c["text"]} for c in get_retriever().search(query, k)]


def tool_open_page(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    return [{"id": f"{page['slug']}#page", "slug": page["slug"],
             "text": f"{page['title']} (full page)\n\n{page['markdown'][:PAGE_CHARS]}"}]


def tool_follow_links(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    lines = [f"- {s}: {_pages()[s]['title']}" for s in page["links"] if s in _pages()]
    if page.get("next") in _pages():
        lines.append(f"- {page['next']}: {_pages()[page['next']]['title']} (next page)")
    return [{"id": f"{page['slug']}#links", "slug": page["slug"],
             "text": f"Pages linked from {page['slug']}:\n" + "\n".join(lines)}]


TOOLS = {"search": tool_search, "open_page": tool_open_page, "follow_links": tool_follow_links}


def _context(evidence: dict[str, dict]) -> tuple[str, list[str]]:
    """Keep recent evidence within the character budget and return its source pages."""
    blocks = []
    slugs = []
    remaining = MAX_EVIDENCE_CHARS
    for item in reversed(evidence.values()):
        block = format_chunks([item])
        if blocks and len(block) > remaining:
            break
        blocks.append(block[:remaining])
        slugs.append(item["slug"])
        remaining -= len(block) + 2  # separator before the next block
        if remaining <= 0:
            break
    return "\n\n".join(reversed(blocks)), list(dict.fromkeys(reversed(slugs)))


# --------------------------------------------------------------------------- agent
def judge(question: str, evidence: dict[str, dict], history: list[dict]) -> dict:
    """Ask the fast model for a sufficiency verdict + next action. Always returns a dict with
    keys sufficient (bool), missing (str), action (str), arg (str)."""
    previous_actions = [
        {"action": step.get("action"), "arg": step.get("arg")}
        for step in history
    ]
    context, _ = _context(evidence)
    prompt = (
        f"Question:\n{question}\n\n"
        f"Previous actions:\n{json.dumps(previous_actions, ensure_ascii=False)}\n\n"
        f"Evidence:\n{context or '(none)'}"
    )
    response = llm.chat(prompt, system=JUDGE_SYSTEM, tier="fast")
    verdict = llm.parse_json(response, default={})
    if not isinstance(verdict, dict):
        verdict = {}

    if verdict.get("sufficient") is True:
        return {"sufficient": True, "missing": "", "action": "answer", "arg": ""}

    missing = verdict.get("missing")
    action = verdict.get("action")
    arg = verdict.get("arg")
    arg = arg.strip() if isinstance(arg, str) else ""
    if not isinstance(action, str) or action not in TOOLS or not arg:
        action, arg = "answer", ""

    return {
        "sufficient": False,
        "missing": missing.strip() if isinstance(missing, str) else "",
        "action": action,
        "arg": arg,
    }


def answer(question: str, max_steps: int = 4) -> dict:
    """Run the loop. Returns {answer, pages, steps, sufficient, trace, context_tokens}.

    1. Start with tool_search(question).
    2. Up to max_steps times: verdict = judge(...); append it to the trace; stop if it says answer;
       otherwise run TOOLS[action](arg) and add new items to the evidence (dedupe by id).
       If an action adds nothing new, stop (the agent is stuck).
    3. generate(question, context). Record whether the last verdict was sufficient: that is the
       signal for *selective generation* (you may abstain when it is False).
    """
    evidence = {item["id"]: item for item in tool_search(question)}
    initial_action = {"action": "search", "arg": question}
    trace = []
    sufficient = False

    for _ in range(max_steps):
        verdict = judge(question, evidence, [initial_action, *trace])
        action, arg = verdict["action"], verdict["arg"]
        sufficient = verdict["sufficient"]
        step = {**verdict, "added": []}
        trace.append(step)
        if action == "answer" or not arg:
            break

        for item in TOOLS[action](arg):
            item_id = item["id"]
            if item_id not in evidence:
                evidence[item_id] = item
                step["added"].append(item_id)
        if not step["added"]:
            break

    context, pages = _context(evidence)
    return {
        "answer": generate(question, context),
        "pages": pages,
        "steps": len(trace),
        "sufficient": sufficient,
        "trace": trace,
        "context_tokens": llm.approx_tokens(context) if context else 0,
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Can I use the 3D view together with map mode?"
    out = answer(q)
    for i, t in enumerate(out["trace"], 1):
        print(f"step {i}: sufficient={t['sufficient']} -> {t['action']}({t['arg']})  missing: {t['missing'][:80]}")
    print("\n" + out["answer"])
    print("\npages:", ", ".join(out["pages"]))
    print(json.dumps({k: out[k] for k in ("steps", "sufficient", "context_tokens")}))
