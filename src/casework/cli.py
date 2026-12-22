"""Command line: ``casework demo | calibrate | bench``."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="Multi-agent dispute resolution with calibrated escalation.")


def _model(world, cases, llm_url: str | None):  # type: ignore[no-untyped-def]
    from .model import ChatModel, SimModel

    if llm_url:
        name = os.environ.get("CASEWORK_LLM_MODEL")
        if not name:
            raise typer.BadParameter("set CASEWORK_LLM_MODEL to the model name")
        return ChatModel(llm_url, name, api_key=os.environ.get("CASEWORK_LLM_API_KEY"))
    return SimModel(world, {c.id: c.difficulty for c in cases},
                    {c.id: c.true_type for c in cases})


@app.command()
def calibrate(
    cases: int = typer.Option(1500, help="Labelled cases to run."),
    target: float = typer.Option(0.01, help="Error budget for automated decisions."),
    out: Path = typer.Option(Path("calibrator.json")),
    llm_url: str = typer.Option("", envvar="CASEWORK_LLM_URL",
                                help="OpenAI-compatible endpoint; empty for the simulator."),
    seed: int = typer.Option(1),
) -> None:
    """Run labelled cases through the agents, fit the router, pick the threshold."""
    from .bench.common import correct, hard_escalation
    from .calibrate import Calibrator, choose_threshold
    from .engine import Engine
    from .graph import Deps
    from .memory import Memory
    from .policy import ActionGateway
    from .world import generate

    world, generated = generate(cases, seed=seed)
    model = _model(world, generated, llm_url or None)
    eng = Engine(Deps(world=world, model=model, memory=Memory(), gateway=ActionGateway(world),
                      threshold=-1.0))
    rows = []
    for case in generated:
        st = eng.submit(case)["state"]
        rows.append({"signals": st["signals"], "correct": correct(st["decision"], case.truth),
                     "claim": st["claim"], "decision": st["decision"]})
    cal = Calibrator.fit([r["signals"] for r in rows], [r["correct"] for r in rows])
    eligible = [r for r in rows if not hard_escalation(r)]
    threshold = choose_threshold([cal.score(r["signals"]) for r in eligible],
                                 [r["correct"] for r in eligible], target)
    out.write_text(json.dumps({"calibrator": cal.to_dict(), "threshold": threshold,
                               "target": target, "cases": cases}, indent=2))
    automated = sum(1 for r in eligible if cal.score(r["signals"]) >= threshold)
    typer.echo(f"model accuracy {sum(r['correct'] for r in rows) / len(rows):.1%}; "
               f"threshold {threshold:.4f} automates {automated / len(rows):.1%} "
               f"of calibration cases; wrote {out}")


@app.command()
def demo(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8200),
    cases: int = typer.Option(40, help="Demo disputes to submit at start."),
    db: Path = typer.Option(Path("casework-checkpoints.sqlite")),
    calibrator_path: Path = typer.Option(Path("calibrator.json"), "--calibrator"),
) -> None:
    """Serve the API and reviewer console over a simulated billing system."""
    import uvicorn
    from langgraph.checkpoint.sqlite import SqliteSaver

    from .calibrate import Calibrator
    from .engine import Engine
    from .graph import Deps
    from .memory import Memory
    from .policy import ActionGateway
    from .server import create_app
    from .world import generate

    api_key = os.environ.get("CASEWORK_API_KEY")
    reviewers = dict(pair.split(":", 1) for pair in
                     os.environ.get("CASEWORK_REVIEWERS", "").split(",") if ":" in pair)
    if not api_key or not reviewers:
        raise typer.BadParameter("set CASEWORK_API_KEY and CASEWORK_REVIEWERS=name:password")
    if not calibrator_path.exists():
        raise typer.BadParameter(f"{calibrator_path} not found: run `casework calibrate` first")
    fitted = json.loads(calibrator_path.read_text())
    world, generated = generate(cases, seed=42)
    deps = Deps(world=world, model=_model(world, generated, os.environ.get("CASEWORK_LLM_URL")),
                memory=Memory(), gateway=ActionGateway(world),
                calibrator=Calibrator.from_dict(fitted["calibrator"]),
                threshold=float(fitted["threshold"]))
    engine = Engine(deps, SqliteSaver(sqlite3.connect(db, check_same_thread=False)))
    for case in generated:
        if not engine.state(case.id):
            engine.submit(case)
    uvicorn.run(create_app(engine, world, api_key=api_key, reviewers=reviewers),
                host=host, port=port)


@app.command()
def bench(
    out: Path = typer.Option(Path("results")),
    only: str = typer.Option(""),
    gate: bool = typer.Option(False, help="Exit non-zero if a requirement fails."),
) -> None:
    """Run the benchmark suites."""
    from .bench.run import run_all

    report = run_all(out, [s for s in only.split(",") if s] or None)
    for g in report["gate"]:
        typer.echo(f"{'PASS' if g['passed'] else 'FAIL'}  {g['name']}: {g['detail']}")
    if gate and not all(g["passed"] for g in report["gate"]):
        raise typer.Exit(1)


if __name__ == "__main__":  # pragma: no cover
    app()
