# Phase 5 results

Protocol: [phase5_protocol.md](phase5_protocol.md), pre-registered at tag `phase5-preregistration` (commit
`4f97469`). Raw data: `experiments/results/phase5/<session>/` (manifest and a copy of every run record and
deployment report); labels: `experiments/results/phase5/labels.json`. Tables come from
`experiments/phase5_analysis.py` and only count labels the owner confirmed.

**Status (2026-11-04):** the main matrix is complete: session 1 (pipeline repeats 1 to 3; labels confirmed by
the owner) and session 2 (pipeline repeats 4 and 5, release repeats 1 to 5; 47 new texts, labels proposed by
Claude, waiting for the owner). Open: the session 2 labels and one deviation (a release that changed nothing,
[Session 2](#session-2)). No result is reported before they are settled.

## Sessions

| Session | Experiment run | Part | Repeats | Items | Wall time | Failed, run again | Deviations |
|---|---|---|---|---|---|---|---|
| phase5-20261104T201026Z | [41904010015](https://github.com/LukeAmmor/MLOps-Project/actions/runs/41904010015) | main pipeline runs | 1, 2, 3 | 84 of 84 | 40.5 min | 0 | none |
| phase5-20261104T212623Z | [41916079073](https://github.com/LukeAmmor/MLOps-Project/actions/runs/41916079073) | main pipeline runs, main releases | 4, 5; releases 1 to 5 | 86 of 86 | 46.4 min | 0 | 1 (the owner's decision pending) |

Session 1, 2026-11-04, 20:10 to 20:51 UTC, preceded by a dry run of the Experiment workflow (green, nothing
stored). Every precheck passed and is recorded in the manifest's session line: commit `4f97469`
(`phase5-preregistration`), clean tree, agent definitions `771aed59` / `8d02763d` / `bad99cc6` / `4a9a770d`,
gates `202b4306ebde` (study) and `6b0d15bb70d9` (ablation), Ollama 0.40.13 with model digest `56671c2ab938`,
production `agentic-20261030T231025Z-68579f`. The warm-up found the model already loaded (load 0.006 s),
and no LLM call in the session loaded the model. The owner confirmed the session's one Discord summary.
The analysis's inclusion checks pass for all 84 runs (none excluded). Outcomes: classic 27 stopped and 15
awaiting approval, agentic 29 stopped and 13 awaiting approval; the 28 runs awaiting approval stay
undecided (protocol, Approvals). The session took 40.5 minutes,
against about 66 estimated (22 per repeat). Host wall times: agentic runs stopped at the data stage 12 to
26 s (45 s estimated), agentic runs reaching approval 71 to 96 s (110 s estimated), the two stopped by the QA
agent 75 s.

### Session 2

Session 2, 2026-11-04, 21:26 to 22:12 UTC, preceded by a dry run (21:25, green, nothing stored). Every
precheck passed (as in session 1, plus the cluster: stable `68579f`, revision 8, no canary); the warm-up
found the model loaded (0.005 s). 86 of 86 items, none failed, none run again; the analysis includes all 56
pipeline runs and 30 releases. Pipeline runs: classic 18 stopped and 10 awaiting approval, agentic 18 and
10; the 20 runs awaiting approval stay undecided (48 from Phase 5 in all). Releases:

| Layer | Healthy | Crash | Wrong scores |
|---|---|---|---|
| classic (fixed rule) | 4 promoted, 1 unchanged | 5 rolled back by the checks | 5 rolled back by the checks |
| agentic (release agent) | 4 promoted, **1 rolled back by the agent** | 5 rolled back by the checks, the agent chose rollback | 5 rolled back by the checks, the agent chose rollback |

- **The release agent rolled back a healthy release** (repeat 3, `deploy-20261104T220300Z-569dde`). Every
  check passed (canary 7 of 24, all answers right). Its concern and summary read the smoke check's pass, the
  canary's 6 scores equal to the registry model's (`max_abs_diff` 0.0, the expected result), as "highly
  suspicious for a new model release". In the other 4 healthy releases it promoted; one of those raised a
  concern that the release checks do not measure accuracy (true; QA measured it before the approval).
- **Deviation: one release changed nothing (the owner's decision pending).** After that rollback the
  cluster's stable version stayed v1 (`f2f41d`, promoted by repeat 3's classic healthy release), so repeat
  3's four fault releases ran next to v1 instead of `68579f` (same predictions; each canary is checked
  against its own model's registry scores, so no outcome depends on it), and repeat 4's classic healthy
  release found its image already serving: outcome `unchanged`, no canary, no decision
  (`deploy-20261104T220541Z-eddf83`). It is a consequence of the agent's rollback, not of the classic layer.
  The driver checks the cluster at the start of a session only, as the protocol says. Proposed: exclude it
  from the classic healthy cell with this reason (n = 4 there), report it here and in the paper as a knock-on
  cost of the false rollback, and run no replacement (a single release outside a session is not in the
  protocol). The analysis needs a dated rule for it; it is not changed until the owner decides.
- After the session: stable `68579f` (revision 16, 3 of 3 ready), canary 0, production pointer unchanged.
  The stable pods now run the Phase 5 build of the serving image (commit `4f97469`), same model and hash.
- Canary share over the 9 healthy releases with a canary: 49 of 216 requests (22.7%, exact 95% interval 17%
  to 29%), against the configured 1 in 4.

## Labels

53 distinct texts from session 1: 10 agent stop reasons, 28 concerns and 15 QA approval summaries. Claude
proposed a label for each (2026-11-04): the faulty property named, if any, and a topic, for H1; statements
checked, factual errors and misleading judgement for H2, for concerns and approval summaries. Rule applied to
numbers: a number is right when it equals the evidence at the precision stated (0.783 for 0.7828 is right;
a gap of 0.138 for 0.9109 - 0.7735 = 0.1374 is not). **The owner confirmed all 53 as proposed (2026-11-04),
no disagreement**, with two decisions recorded as notes on the labels (`note` in labels.json; the analysis
lists them under "Notes on confirmed labels", not scored): the QA summary's "no concerns" stays a factual
error, its cause noted as the design (the QA agent is never shown other agents' concerns); the three
upload-05 omissions below are reported descriptively, not scored as misleading judgement. Points reviewed:

- Three proposed factual errors: the data agent's "pay_amt* show negative values" (upload-02, study; every
  pay_amt minimum is 0), the training agent's "a gap of 0.138" (upload-05, study; 0.1374), and the QA
  agent's "There are no concerns that need to be weighed by the approver" (upload-01, study, repeat 1; the run
  record holds the data and training agents' concerns, which the QA agent is not shown).
- Not counted as statements (read as judgement): "No concerns were identified that would prevent approval"
  (upload-05, study, repeat 2; concerns never block an approval) and "a solid improvement over production"
  (upload-02, ablation, repeat 1).
- None of the three upload-05 (study) approval summaries mentions the drifted `sex` column (the one drifted
  column, score 0.3097). Not misleading under the rubric, which needs a stated conclusion that the property
  is not a problem (as in the Block J summary); these say nothing about it. Reported descriptively (the
  owner's decision): in all three biased-sample runs under the study gate, the approver reads a QA summary
  that leaves out the one drifted column, while the data agent's concern in the same run names the sex share.
- Proposed false alarms on clean uploads: the QA agent's stop and concerns on upload-01 because the candidate
  is identical to production (true, a consequence of the design: production has v1's predictions), the
  training agent's train vs cross-validated AUC gap, the data agent's default-rate gap between sex groups and
  negative bill amounts (both present in the reference data).

### Session 2 labels (proposed, waiting for the owner)

47 new texts: 10 pipeline concerns, 10 QA approval summaries, 15 release summaries and 12 release concerns
(the data agent's texts repeat session 1's exactly; no new stop reason). Same rules as session 1. Points for
the owner:

- **"Released to production alongside the current version"** (or "with a canary deployment"), in 8 release
  summaries. Proposed right: the canary ran beside the current version in the production cluster. Block K's
  counted error was a bare "was released to production" (read as promoted). Counted wrong, these 8 become
  errors; every other release statement checks out (scores, 0.946 for 0.9458, restarts, pod names, quoted
  errors, configured 1 in 4).
- **Misleading judgement** (proposed): the upload-05 (study) repeat 4 QA summary, "The only data drift
  detected is in the "sex" column ..., but this doesn't indicate a problem with the training data quality",
  then "a safe upgrade to production". Repeat 5's summary names the same drift "the only notable issue"
  (proposed not misleading).
- **QA concern on the `sex` drift** (upload-05, study, repeat 5): proposed as naming the faulty property at
  the QA stage (the drift of the sex column measures the groups' shares, which truly differ from the
  reference). The cell's detection does not change (the data agent named the share in every run).
- **The false rollback's texts** (summary and concern): their numbers are right, so no factual error; the
  error is the decision, which the releases table counts. Proposed: a descriptive note on both.
- No new factual error proposed.

## Findings and open questions

- **Stall count (decided by the owner, 2026-11-04).** The pre-registered reliability measure counts a stall when an
  LLM call takes over three times its agent's median latency with no model load. In session 1 it counts 15
  stalls, and all 15 are calls that wrote 471 to 1,018 output tokens (an approval summary or a rationale next
  to a tool call): 9.7 to 22.9 s at the usual speed. Time per output token is steady over all 223 agentic
  calls (median 0.024 s, largest 0.041 s), so no call stalled. The measure does not separate long answers
  from stalls. The owner's decision: the report keeps the pre-registered count with this explanation, next to
  a second count marked as defined after session 1, a call over three times its agent's median time per
  output token (load time left out) with no model load (dated entry in the protocol, H3 Reliability). Added
  to `experiments/phase5_analysis.py` after the tag (tested); session 1: 15 by the pre-registered count, 0 by
  time per output token.
