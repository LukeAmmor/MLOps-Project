# Phase 5 results

Protocol: [phase5_protocol.md](phase5_protocol.md), pre-registered at tag `phase5-preregistration` (commit
`4f97469`). Raw data: `experiments/results/phase5/<session>/` (manifest and a copy of every run record and
deployment report); labels: `experiments/results/phase5/labels.json`. Tables come from
`experiments/phase5_analysis.py` and only count labels the owner confirmed.

**Status (2026-11-04):** session 1 done (pipeline repeats 1 to 3); its labels confirmed by the owner. Session 2
(pipeline repeats 4 and 5, release repeats 1 to 5) not started. No result is reported before the main matrix
is complete.

## Sessions

| Session | Experiment run | Part | Repeats | Items | Wall time | Failed, run again | Deviations |
|---|---|---|---|---|---|---|---|
| phase5-20261104T201026Z | [41904010015](https://github.com/LukeAmmor/MLOps-Project/actions/runs/41904010015) | main pipeline runs | 1, 2, 3 | 84 of 84 | 40.5 min | 0 | none |

Session 1, 2026-11-04, 20:10 to 20:51 UTC, preceded by a dry run of the Experiment workflow (green, nothing
stored). Every precheck passed and is recorded in the manifest's session line: commit `4f97469`
(`phase5-preregistration`), clean tree, agent definitions `771aed59` / `8d02763d` / `bad99cc6` / `4a9a770d`,
gates `202b4306ebde` (study) and `6b0d15bb70d9` (ablation), Ollama 0.40.13 with model digest `56671c2ab938`,
production `agentic-20261030T231025Z-68579f`. The warm-up found the model already loaded (load 0.006 s),
and no LLM call in the session loaded the model. The owner confirmed the session's one Discord summary.
The analysis's inclusion checks pass for all 84 runs (none excluded). Outcomes: classic 27 stopped and 15 awaiting approval, agentic 29 stopped and 13 awaiting
approval; the 28 runs awaiting approval stay undecided (protocol, Approvals). The session took 40.5 minutes,
against about 66 estimated (22 per repeat). Host wall times: agentic runs stopped at the data stage 12 to
26 s (45 s estimated), agentic runs reaching approval 71 to 96 s (110 s estimated), the two stopped by the QA
agent 75 s.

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
