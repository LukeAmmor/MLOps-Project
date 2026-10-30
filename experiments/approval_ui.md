# Approval interface check (Phase 3 Block H)

The owner's live check of the approval interface, 2026-10-30. Design: [README, Approval
interface](../README.md#approval-interface). Records: [`results/block_h/`](results/block_h/), copies of
`reports/runs/<run_id>/run_record.json` and `approval.json`, read from storage with the interface's
identity after the check. Job time from the runner's log.

| # | Action | Commit | Result | Record |
|---|---|---|---|---|
| 1 | Pipeline workflow on GitHub, `upload-02`, study gate (GitHub run 41101399518) | `5518dff` | job 60 s, green; **awaiting approval** after 31.7 s: 9 of 9 checks passed (data 4, QA 5), holdout ROC AUC 0.7874 against 0.7828 for production | `classic-20261030T174627Z-07637d` |
| 2 | **Reject** in the interface: approver "Amine Ammor", reason "Block H interface test", confirmed at 17:50:12Z | – | registry decision `models/candidates/<run_id>/approval.json` and approval record `reports/runs/<run_id>/approval.json`, each written once; `production.json` untouched (`production: null` in the record), v1 stays production | `classic-20261030T174627Z-07637d.approval.json` |

After the decision the interface shows the run as "Rejected by the approver", with "It was rejected, so it
will never be deployed", the human decision step marked rejected and the release step not reached. The
registry status is `rejected`, which the release refuses like any run that is not approved.

**Approve was not clicked live**: it would move production off v1, which stays production for every
experiment run. That path is covered by `tests/test_approval.py` (the command line and the interface store
the same documents), `tests/test_approval_ui_app.py` (the page driven headless) and the live access test,
which proves the interface may write `production.json` without moving it.

## Runs left without a decision

At the end of Block H, 10 runs that passed the gate had no human decision. One v2 run stays waiting for the
live demo: `classic-20261024T174003Z-2742c1`, the run cited as v2 in
[`deployments.md`](deployments.md) and in the robustness rerun of [`scenarios.md`](scenarios.md). The other
nine are for the owner to reject with the reason "Superseded test run" (`pipeline_classic/approve.py`):

| Run | Upload | Gate | Commit | Origin |
|---|---|---|---|---|
| `classic-20261024T171303Z-47703a` | `upload-02` | study | `315da85` | Block D first runs |
| `classic-20261024T171335Z-a269a3` | `upload-05` | study | `315da85` | Block D first runs |
| `classic-20261024T171406Z-2d31b6` | `upload-01` | ablation | `315da85` | Block D first runs |
| `classic-20261024T171437Z-3383d8` | `upload-02` | ablation | `315da85` | Block D first runs |
| `classic-20261024T173930Z-05cc1c` | `upload-01` | study | `c7a4e64` | Block D robustness rerun |
| `classic-20261024T174038Z-7ef67a` | `upload-05` | study | `c7a4e64` | Block D robustness rerun |
| `classic-20261024T174110Z-bc0d54` | `upload-01` | ablation | `c7a4e64` | Block D robustness rerun |
| `classic-20261024T174143Z-6f218a` | `upload-02` | ablation | `c7a4e64` | Block D robustness rerun |
| `classic-20261030T005550Z-c97b5d` | `upload-02` | study | `b8ed5b9` | Block G CI run 1 |

A rejection is a new fact next to the run; the run records keep their pipeline outcome (awaiting approval),
so the Block D and Block G results above are unchanged.

**Follow-up (2026-10-30, start of Phase 4).** All nine are rejected, by Amine Ammor with the reason "Superseded
test run" (read with the interface's identity). `classic-20261024T174003Z-2742c1` is the only run awaiting a
decision.
