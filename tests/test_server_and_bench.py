from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from casework.bench.durability import durability
from casework.bench.run import gate, markdown
from casework.engine import Engine
from casework.graph import Deps
from casework.memory import Memory
from casework.model import SimModel
from casework.policy import ActionGateway
from casework.server import create_app
from casework.world import generate

API = {"authorization": "Bearer api-test"}


def basic(user: str, password: str) -> dict[str, str]:
    token = base64.b64encode(f"{user}:{password}".encode()).decode()
    return {"authorization": f"Basic {token}"}


def client():
    world, cases = generate(20, seed=5)
    model = SimModel(world, {c.id: 0.0 for c in cases}, {c.id: c.true_type for c in cases})
    deps = Deps(world=world, model=model, memory=Memory(), gateway=ActionGateway(world),
                threshold=float("inf"))  # escalate everything: exercise the console
    engine = Engine(deps)
    app = create_app(engine, world, api_key="api-test", reviewers={"ana": "pw"})
    return TestClient(app), engine, cases


def test_api_submit_status_and_auth():
    c, engine, cases = client()
    inv = cases[0].invoice_id
    body = {"id": "web-1", "customer_id": "cust-x", "invoice_id": inv,
            "message": "I was charged twice. <script>alert(1)</script>"}
    assert c.post("/v1/cases", json=body).status_code == 401
    assert c.post("/v1/cases", json={"id": "x"}, headers=API).status_code == 400
    assert c.post("/v1/cases", json=body | {"invoice_id": "nope"}, headers=API).status_code == 404
    r = c.post("/v1/cases", json=body, headers=API)
    assert r.status_code == 202 and r.json()["status"] == "review"
    assert c.post("/v1/cases", json=body, headers=API).status_code == 409
    got = c.get("/v1/cases/web-1", headers=API).json()
    assert got["status"] == "review" and got["trace"][0]["node"] == "intake"
    assert c.get("/v1/cases/missing", headers=API).status_code == 404


def test_reviewer_console_escapes_and_resumes():
    c, engine, cases = client()
    inv = cases[0].invoice_id
    c.post("/v1/cases", headers=API, json={
        "id": "web-2", "customer_id": "cust-y", "invoice_id": inv,
        "message": "Charged twice <img src=x onerror=alert(1)> please fix"})
    assert c.get("/review").status_code == 401
    assert c.get("/review", headers=basic("ana", "wrong")).status_code == 401
    page = c.get("/review/web-2", headers=basic("ana", "pw")).text
    assert "<img src=x" not in page and "&lt;img src=x" in page
    assert c.post("/review/web-2", data={"action": "bribe", "amount": "1"},
                  headers=basic("ana", "pw")).status_code == 400
    r = c.post("/review/web-2", data={"action": "deny", "amount": "0"},
               headers=basic("ana", "pw"), follow_redirects=False)
    assert r.status_code == 303
    state = c.get("/v1/cases/web-2", headers=API).json()
    assert state["status"] == "done" and state["outcome"]["approved_by"] == "ana"
    assert "casework_review_queue_depth" in c.get("/metrics").text


def test_durability_suite_passes_its_gate():
    results = {"durability": durability()}
    checks = gate(results)
    assert checks and all(ch["passed"] for ch in checks), checks
    assert "Durability" in markdown({"results": results, "gate": checks, "seconds": 1.0})
