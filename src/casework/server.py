"""HTTP API and the reviewer console.

* ``POST /v1/cases`` submits a dispute; ``GET /v1/cases/{id}`` returns its state and the
  agent trace. API calls use a bearer key.
* ``/review`` is the reviewer console: escalations ordered by SLA deadline, each with
  the message, the records, the proposed and the policy-computed resolutions, why it was
  escalated, and any unverified claims the customer made. A decision resumes the paused
  run. Reviewers sign in with HTTP Basic credentials; their name is written into the
  approval and the audit log.

Customer messages are attacker-controlled text, so every value rendered in the console
is HTML-escaped.
"""
from __future__ import annotations

import base64
import hmac
import html
import json
import threading
from typing import Any

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    generate_latest,
)

from .engine import Engine
from .world import Case, World


def _reviewer(request: Request, reviewers: dict[str, str]) -> str | None:
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("basic "):
        return None
    try:
        user, _, password = base64.b64decode(auth[6:]).decode().partition(":")
    except (ValueError, UnicodeDecodeError):
        return None
    want = reviewers.get(user)
    if want is not None and hmac.compare_digest(want.encode(), password.encode()):
        return user
    return None


def _challenge() -> Response:
    return Response("reviewer sign-in required", status_code=401,
                    headers={"www-authenticate": 'Basic realm="casework review"'})


_STYLE = """<style>
body{font:14px/1.5 system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;
color:#1d2430}
table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid #dde3ea;padding:6px 8px;text-align:left}
pre{background:#f4f6f8;padding:10px;overflow:auto;white-space:pre-wrap}
.late{color:#b42318;font-weight:600}
.tag{display:inline-block;background:#eef2f6;border-radius:4px;padding:1px 6px;margin:2px}
form{margin-top:12px}button{margin-right:8px}</style>"""


def create_app(engine: Engine, world: World, *, api_key: str,
               reviewers: dict[str, str]) -> FastAPI:
    app = FastAPI(title="Casework")
    lock = threading.Lock()
    registry = CollectorRegistry()
    cases_total = Counter("casework_cases", "Cases by outcome", ["outcome"], registry=registry)
    queue_depth = Gauge("casework_review_queue_depth", "Escalations waiting", registry=registry)
    sla_breached = Gauge("casework_review_sla_breached", "Escalations past SLA", registry=registry)
    app.state.engine = engine

    def api_ok(request: Request) -> bool:
        auth = request.headers.get("authorization", "")
        return auth.lower().startswith("bearer ") and hmac.compare_digest(
            auth[7:].strip().encode(), api_key.encode())

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        queue_depth.set(len(engine.queue.items))
        sla_breached.set(len(engine.queue.breached()))
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/cases")
    async def submit(request: Request) -> Response:
        if not api_ok(request):
            return JSONResponse({"error": "invalid API key"}, status_code=401)
        try:
            body = await request.json()
            case = Case(id=str(body["id"]), customer_id=str(body["customer_id"]),
                        invoice_id=str(body["invoice_id"]), message=str(body["message"])[:4000],
                        claimed_amount=float(body.get("claimed_amount", 0.0)),
                        stated_type=body.get("stated_type", "wrong_amount"),
                        true_type="wrong_amount", difficulty=0.0)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return JSONResponse({"error": "need id, customer_id, invoice_id, message"},
                                status_code=400)
        if world.get_invoice(case.invoice_id) is None:
            return JSONResponse({"error": "unknown invoice"}, status_code=404)
        with lock:
            if engine.state(case.id):
                return JSONResponse({"error": "case already submitted"}, status_code=409)
            result = engine.submit(case)
        cases_total.labels(result["status"]).inc()
        return JSONResponse(_summary(case.id, result["state"], result["status"]), status_code=202)

    @app.get("/v1/cases/{case_id}")
    def get_case(case_id: str, request: Request) -> Response:
        if not api_ok(request):
            return JSONResponse({"error": "invalid API key"}, status_code=401)
        state = engine.state(case_id)
        if not state:
            return JSONResponse({"error": "not found"}, status_code=404)
        status = "review" if case_id in engine.queue.items else (
            "done" if not engine.next_node(case_id) else "running")
        return JSONResponse(_summary(case_id, state, status) | {"trace": state.get("trace", [])})

    @app.get("/review", response_class=HTMLResponse)
    def queue(request: Request) -> Response:
        if _reviewer(request, reviewers) is None:
            return _challenge()
        now = engine.queue.clock()
        rows = []
        for item in engine.queue.pending():
            p = item.payload
            late = now > item.due_at
            due = f"{(item.due_at - now) / 60:+.0f} min"
            rows.append(
                f"<tr><td><a href='/review/{html.escape(item.case_id, quote=True)}'>"
                f"{html.escape(item.case_id)}</a></td><td>{html.escape(str(p['claim']))}</td>"
                f"<td>{html.escape(p['proposed']['action'])} "
                f"{p['proposed']['amount']:.2f}</td>"
                f"<td>{''.join(f'<span class=tag>{html.escape(r)}</span>' for r in p['reasons'])}"
                f"</td><td class='{'late' if late else ''}'>{due}</td></tr>")
        body = ("<h1>Escalations</h1><table><tr><th>Case</th><th>Claim</th><th>Proposed</th>"
                "<th>Why</th><th>SLA</th></tr>" + "".join(rows) + "</table>"
                if rows else "<h1>Escalations</h1><p>Nothing waiting.</p>")
        return HTMLResponse(_STYLE + body)

    @app.get("/review/{case_id}", response_class=HTMLResponse)
    def detail(case_id: str, request: Request) -> Response:
        if _reviewer(request, reviewers) is None:
            return _challenge()
        item = engine.queue.items.get(case_id)
        if item is None:
            return HTMLResponse(_STYLE + "<p>Not waiting for review.</p>", status_code=404)
        p = item.payload
        e = html.escape
        claims = "".join(f"<li>{e(c['claim'])} <small>({e(c['origin'])})</small></li>"
                         for c in p["unverified_claims"]) or "<li>none</li>"
        exp = p["expected_by_policy"]
        page = f"""<h1>{e(case_id)}</h1>
<p><b>Claim:</b> {e(str(p['claim']))}</p>
<p><b>Customer message</b> (untrusted):</p><pre>{e(p['message'])}</pre>
<p><b>Why escalated:</b> {''.join(f'<span class=tag>{e(r)}</span>' for r in p['reasons'])}</p>
<p><b>Proposed:</b> {e(p['proposed']['action'])} {p['proposed']['amount']:.2f}
 ({e(p['proposed']['rationale'])})</p>
<p><b>Policy from records:</b> {e(exp['action'])} {exp['amount']:.2f} ({e(exp['reason'])})</p>
<p><b>Unverified claims from this customer:</b></p><ul>{claims}</ul>
<p><b>Records:</b></p><pre>{e(json.dumps(p['evidence'], indent=2, default=str))}</pre>
<form method="post" action="/review/{e(case_id, quote=True)}">
<label>Action <select name="action">
<option>refund</option><option>credit</option><option selected>deny</option></select></label>
<label>Amount <input name="amount" value="{exp['amount']:.2f}" size="10"></label>
<button type="submit">Decide</button></form>"""
        return HTMLResponse(_STYLE + page)

    @app.post("/review/{case_id}")
    def decide(case_id: str, request: Request, action: str = Form(...),
               amount: float = Form(0.0)) -> Response:
        reviewer = _reviewer(request, reviewers)
        if reviewer is None:
            return _challenge()
        if action not in ("refund", "credit", "deny") or amount < 0:
            return HTMLResponse(_STYLE + "<p>Invalid decision.</p>", status_code=400)
        if case_id not in engine.queue.items:
            return HTMLResponse(_STYLE + "<p>Not waiting for review.</p>", status_code=404)
        with lock:
            result = engine.resume(case_id, {"action": action,
                                             "amount": 0.0 if action == "deny" else amount,
                                             "reviewer": reviewer})
        cases_total.labels(f"reviewed_{result['status']}").inc()
        return RedirectResponse("/review", status_code=303)

    return app


def _summary(case_id: str, state: dict[str, Any], status: str) -> dict[str, Any]:
    return {"id": case_id, "status": status, "claim": state.get("claim"),
            "decision": state.get("decision"), "route": state.get("route"),
            "reasons": state.get("reasons", []), "p_correct": state.get("p_correct"),
            "outcome": state.get("outcome")}
