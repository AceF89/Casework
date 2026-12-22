# Casework runbook

## Before going live with a model

1. Assemble labelled cases (resolved disputes with their correct outcome). The simulator
   generates them for the demo; production needs a sample of real, reviewed cases.
2. `casework calibrate --cases <n> --target 0.01 --out calibrator.json` with
   `CASEWORK_LLM_URL` and `CASEWORK_LLM_MODEL` set. Read the printed automation rate.
3. If the automation rate is too low to be worth it, improve the signals (better records
   checks) before relaxing the budget.

## Signals to watch

| Metric | Alert when | Action |
|---|---|---|
| `casework_review_queue_depth` | growing for 30 min | Add reviewers or relax the budget deliberately |
| `casework_review_sla_breached` | > 0 for 15 min | Same; check reviewer availability |
| Reviewer overturn rate (decisions changed in review) | rises | The model or case mix changed: recalibrate |
| Automated error rate (from audits of automated cases) | above budget | Raise the threshold; recalibrate |

## Incidents

**A worker crashed.** Nothing to do by hand: restart workers; each in-flight case
resumes from its checkpoint. The audit log shows `replayed` entries where a payout was
recognised as already done.

**Suspected injection or abuse.** Search the audit log for `refused` entries on the
customer; the console lists their unverified claims with origins.

**Audit integrity.** `AuditLog.verify()` recomputes the hash chain; any edit or deletion
breaks it from that entry on.

## Changing the policy

Update `policy.py` (the verifier and the gateway read it) and recalibrate: the records
check is the strongest signal, and its meaning changed.
