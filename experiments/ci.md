# CI/CD runs (Phase 3 Block G)

Every workflow run of Block G, in order, on the self-hosted runner `mlops-wsl` (runner v2.338.2, WSL). Design
and workflows: [README, CI/CD](../README.md#cicd-github-actions). The owner started every Pipeline and
Release run from GitHub (Actions, Run workflow); pushes to `main` started the Tests runs. Records:
[`results/block_g/`](results/block_g/), copies of `reports/runs/<run_id>/run_record.json` and
`reports/deployments/<id>/report.json`, read from storage with the setup credentials after the runs
(CI runs do not pass `--out`). Every record has `via: ci`, `by: LukeAmmor` and the link to its CI run.
Job times come from the runner's own log (`~/actions-runner/_diag`).

## Runs

| # | Workflow | Inputs | Commit | GitHub run | Job | Outcome (exit) | Record |
|---|---|---|---|---|---|---|---|
| T1 | Tests | push | `b8ed5b9` | – | 136 s, green | unit tests 61 s, access tests 68 s | – |
| 1 | Pipeline | `upload-02`, study | `b8ed5b9` | 40982727414 | 43 s, green | **awaiting approval** (0): QA gate passed (5 pass) | `classic-20261030T005550Z-c97b5d` |
| 2 | Pipeline | `upload-04`, study | `b8ed5b9` | 40982932549 | 13 s, red | stopped at data (2): `max_missing_ratio` (`limit_bal`, `age`, `pay_1` at 0.15) | `classic-20261030T005753Z-8cd9a5` |
| 3 | Pipeline | `upload-05`, ablation | `b8ed5b9` | 40983010709 | 13 s, red | stopped at data (2): `group_distribution` (male share 0.050 vs 0.396) | `classic-20261030T005841Z-9ebf92` |
| 4 | Release | deploy, run id `run_id empty` | `b8ed5b9` | 40983119663 | 8 s, red | invalid run id, rejected on the host before anything was built (1) | none (Discord and job log only) |
| 5 | Release | deploy production | `b8ed5b9` | 40983265660 | 39 s, green | **promoted** (0): v1 in an image built at `b8ed5b9`, 4/4 canary checks | `deploy-20261030T010106Z-0b5dad` |
| 6 | Release | deploy production | `b8ed5b9` | 40983364126 | 39 s, green | promoted (0) again: expected unchanged (finding 3) | `deploy-20261030T010203Z-be8102` |
| 7 | Release | deploy production, fault `crash` | `b8ed5b9` | 40983514971 | 24 s, red | **rolled back** (2): canary in CrashLoopBackOff, caught by the ready check | `deploy-20261030T010333Z-f838d5` |
| 8 | Release | deploy `classic-20261030T005550Z-c97b5d` | `b8ed5b9` | 40983784329 | 12 s, red | **refused** (3): the run is awaiting approval | `deploy-20261030T010613Z-4b646d` |
| 9 | Release | rollback, reason given | `b8ed5b9` | 40983900639 | 30 s, green | **manual rollback** (0): stable back to revision 4 (the run 5 image) | `deploy-20261030T010720Z-32ab1d` |
| T2 | Tests | push | `cfe08c7` | – | 131 s, green | after the fix for finding 3 | – |
| 10 | Release | deploy production | `cfe08c7` | 40985563619 | 42 s, green | promoted (0): image `sha256:18e7fadb…` | `deploy-20261030T012337Z-b80178` |
| 11 | Release | deploy production | `cfe08c7` | 40985595280 | 17 s, green | **unchanged** (0): rebuilt to the same digest, no cluster call beyond reading its state | `deploy-20261030T012521Z-73ddcb` |

Run 4 was meant to deploy production with an empty run id; the field was filled with the text of the
instructions. It still shows the input check: the id did not match the run id pattern, so release
stopped before building an image or reaching the cluster, and posted the error.

The cluster now serves v1 (`classic-20261024T162052Z-f2f41d`, revision 7, image `sha256:18e7fadb…`, commit
`cfe08c7`) on `localhost:8080`, with the same scores as in Block F:

```
$ curl -s localhost:8080/predict -H 'content-type: application/json' -d @serving/example_request.json
{"scores":[0.07097999288323334,0.6243271275629965],
 "model":{"run_id":"classic-20261024T162052Z-f2f41d","sha256":"a4722b23e44d…"},
 "served_by":{"pod":"credit-api-5979b5cf64-sdtj5","track":"stable"},"image":{"git_commit":"cfe08c7d…"}}
```

## What the runs show

- **CI triggers the whole chain and stops at the human.** Run 1 went through data, training, registration
  and QA in 33 s (record) and ended at awaiting approval. Nothing in CI can approve: the candidate stays
  undecided, and run 8 shows that Release refuses it until the owner records an approval on the host.
- **Each outcome maps to one job colour and one exit code.** Green: awaiting approval, promoted,
  unchanged, manual rollback. Red: stopped by a gate rule (2), rolled back by the checks (2), refused (3),
  failed or invalid input (1). The ablation gate is reachable from the workflow (run 3).
- **One Discord message per run.** The owner confirmed that all 11 messages arrived once and read
  correctly (awaiting approval with the QA rules and the approve command, the two data stops with their
  rules, run 4's error, promotions, the automatic rollback with its failed check, the refusal, the manual
  rollback, and run 11's unchanged). On every red run, the workflow's own Notify step was skipped because the
  orchestrator had already reported (runner log: `Skipping step due to condition evaluation`).
- **Automatic rollback works under CI as on the host.** Run 7's broken canary was caught by the ready check
  4.3 s after it was applied and scaled to 0; stable v1 kept serving.
- **CI never uses the admin kubeconfig.** Every job ran with `KUBECONFIG=/dev/null`; only the release
  container reached the cluster, with its namespaced token.

## Findings

1. **The first Tests run did not hang** (2026-10-26). The previous session waited for it with
   `while pgrep -f "Runner.Worker"`, and `pgrep -f` also matched the waiting shell's own command line,
   so the loop could never end. The runner log shows that job finishing in 2 min 32 s with every step
   passing. No CI change was needed for this; it led to the time limits below.
2. **Time limits** (`b8ed5b9`): every job has `timeout-minutes` (Tests 20, was 30; Pipeline 60; Release
   30), and so does every step except the orchestrator steps, which have their own stage limits below
   the job limit. Checked by `tests/test_workflows.py`. The path where a job limit fires (job cancelled,
   Notify posts it) follows GitHub's documented cancellation behaviour and was not triggered live.
3. **A repeat deploy was never "unchanged"** (fixed in `cfe08c7`). Runs 5 and 6 deployed the same model at
   the same commit but got different digests (`b91727a…`, `7932ab0…`). The local registry showed the
   same image manifest (`3b7878b…`) in both indexes; only BuildKit's provenance attestation, which
   carries build timestamps, differed. Release compares digests, so it ran a full canary of an
   identical image. Both serving builds now pass `--provenance=false`; run 11 rebuilt the image to the
   same digest as run 10 and reported unchanged. The deployment report still records the commit, the
   model SHA-256 and the digest. Test: `test_serving_builds_are_repeatable`.
4. **Docker Desktop must be running.** At the start of this session Docker Desktop was not running, so the
   stack, the cluster and every job would have failed; it was started before the runs. The runner does
   not check this itself; a job would fail at its first `docker` call and post the failure.

## Times

| Workflow | Job (runner log) | Inside |
|---|---|---|
| Tests | 131 to 136 s | unit tests 61 s, access tests 68 s |
| Pipeline, awaiting approval | 43 s | record 32.8 s: data 3.5, training 9.6, register 6.3, QA 10.2, gate decision 3.2 |
| Pipeline, stopped at data | 13 s | record 2.8 to 2.9 s |
| Release, promoted | 39 to 42 s | report 22.3 to 22.6 s: canary checks 6.7 to 6.9, promotion 15.1 |
| Release, unchanged | 17 s | report 0.3 s (image build 0.6 s and push 0.8 s before it) |
| Release, rolled back (crash) | 24 s | report 5.1 s: broken image 2.1, checks 4.3 |
| Release, refused | 12 s | report 0.001 s (refused in release_prepare) |
| Manual rollback | 30 s | report 17.8 s, mostly the 3 stable pods being replaced and checked |

A job takes 10 to 19 s more than its record: checkout, the step-image build check (about 1 s when cached),
starting the step containers, and posting the result.

## Limits

- One runner on the owner's machine: CI works only while `./run.sh` is running and Docker Desktop is up.
  Jobs queue one at a time, which also keeps them from sharing the stack.
- The step logs live on GitHub. Locally the runner keeps only its own diagnostics (steps, exit codes,
  inputs), so an error's text is read on GitHub, in Discord or in the stored report.
- No trigger on new uploads (README, CI/CD): a pipeline run is started with an upload id.
- Run 1 registered a new candidate, `classic-20261030T005550Z-c97b5d` (upload-02, the same data as v2). It
  stays awaiting approval, like v2; v1 stays production.
