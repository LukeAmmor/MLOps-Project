# Deployments on Kubernetes (Phase 3 Block F)

Every release run of Block F, in order, on Docker Desktop's Kubernetes (v1.36.1, one node), namespace
`credit-serving`. Design and commands: [README, Release](../README.md#release-kubernetes). Reports:
[`results/block_f/`](results/block_f/), local copies (`--out`) of `reports/deployments/<id>/report.json`,
checked identical to the stored ones. All runs were requested by hand (`via: manual`) from a clean tree, so
each image carries the commit it was built from.

## Runs

| # | Deployment | Command | Image commit | Outcome (exit) | What happened |
|---|---|---|---|---|---|
| 1 | `deploy-20261026T205346Z-b81d2c` | `deploy` (v1) | `1937727` | rolled back (2) | canary never ready: `PermissionError` on the model file (defect 1 below) |
| 2 | `deploy-20261026T205632Z-9adcc2` | `deploy` (v1) | `120268d` | rolled back (2) | ready and healthy; smoke predictions refused with HTTP 422 (defect 2) |
| 3 | `deploy-20261026T205840Z-bc32d8` | `deploy` (v1) | `53058c8` | **promoted** (0) | 4/4 canary checks; first stable version, revision 1, 3 pods checked |
| 4 | `deploy-20261026T205939Z-a57b14` | `deploy --run` v2 | – | refused | v2 is awaiting approval. Stored, but the host crashed before printing it (defect 3) |
| 5 | `deploy-20261026T205943Z-b6fea4` | `deploy --run` fault-missing-values | – | refused | the run stopped at the data stage: no registry entry. Same host crash |
| 6 | `deploy-20261026T210003Z-40448f` | `deploy --run` v2 | – | refused (3) | as 4, after the fix |
| 7 | `deploy-20261026T210008Z-723fcf` | `deploy --run` fault-missing-values | – | refused (3) | as 5, after the fix |
| 8 | `deploy-20261026T210020Z-d756e5` | `deploy --fault crash` | `9b83142` | rolled back (2) | canary in CrashLoopBackOff, caught by the ready check; stable v1 re-checked |
| 9 | `deploy-20261026T210042Z-cd53d5` | `deploy --fault wrong_scores` | `9b83142` | rolled back (2) | ready and healthy, caught by the smoke predictions (max score difference 0.946) |
| 10 | `deploy-20261026T210112Z-bbae8f` | `deploy` (v1) | `c812a90` | **promoted** (0) | canary answered 9 of 24 Service requests; stable rolled to revision 2 |
| 11 | `deploy-20261026T210150Z-efcac5` | `rollback --reason ...` | – | rolled back (0) | operator rollback from revision 2 to the image of run 3 (now revision 3) |

Run ids: v1 `classic-20261024T162052Z-f2f41d` (production), v2 `classic-20261024T174003Z-2742c1` (study gate,
awaiting approval), fault-missing-values `classic-20261024T162150Z-2f970a` (study gate, stopped at data).

The cluster now serves v1 (revision 3, image `sha256:a55dcf68…`, commit `53058c8`) on `localhost:8080`:

```
$ curl -s localhost:8080/predict -H 'content-type: application/json' -d @serving/example_request.json
{"scores":[0.07097999288323334,0.6243271275629965],
 "model":{"run_id":"classic-20261024T162052Z-f2f41d","sha256":"a4722b23e44d…"},
 "served_by":{"pod":"credit-api-5ddb475567-8dj2b","track":"stable"},"image":{"git_commit":"53058c86…"}}
```

## What the runs show

- **Release deploys only approved models.** v2 (awaiting approval) and a run that never reached the
  registry were refused in the release container before anything was built or any cluster call was made,
  with a stored report (runs 4 to 7). The unit tests cover the other refusals, also before any cluster
  call (rejected by the owner, stopped by the gate, invalid run id, no production model yet, model file
  that does not match the registry); the pod itself refuses a file with untrusted types.
- **Two failing deployments, two different checks, automatic rollback.** The `crash` image never became
  ready, so it never entered the Service's endpoints and no request reached it; the ready check failed
  early on CrashLoopBackOff with the pod's own message (run 8, checks in 2.2 s). The `wrong_scores` image
  is ready and its health endpoint is fine, because health cannot see wrong predictions; the smoke check
  compares its scores with the registry model's and failed (run 9). After each rollback the stable v1 pods
  were checked again (3 of 3 healthy and correct) and the stable Deployment stayed at the same revision.
- **The canary caught real defects too** (runs 1 and 2): two versions of the serving code that passed the
  unit tests failed in the cluster and were rolled back automatically with the reason in the report. No
  stable version existed yet, so nothing served during those runs: "rolled back" there means the canary was
  scaled to 0.
- **Promotion.** With no stable version yet, the canary alone answered all 24 Service requests (run 3).
  With 3 stable pods and 1 canary it answered 9 of 24 (run 10), against 6 expected: the API server's
  Service proxy picks a ready endpoint at random for each request. The stable Deployment then rolled one pod
  at a time (`maxSurge 1`, `maxUnavailable 0`), and every new stable pod was checked.
- **Manual rollback** (run 11) needs a reason, re-checks the approval and the model file of the revision
  it returns to, then checks every pod. Kubernetes renumbers: undoing to revision 1 creates revision 3 with
  revision 1's pod template (so the pods' `mlops/deployment-id` annotation names run 3, the deployment that
  built them); revision 1 leaves the history. The report records both sides: before revision 2 (commit
  `c812a90`), after revision 3 (commit `53058c8`).
- **Recorded approval, with its correction.** Every report that resolved a target carries its approval as
  the readers in `tools/registry.py` return it: approver Amine Ammor, with the originally recorded name kept
  beside it.

## Defects found by the canaries, and fixed

1. **Model file not readable** (run 1, fixed in `120268d`). `COPY --chmod=444` created `/models` with the
   file's mode, so the directory was not searchable and the non-root API (uid 10020) could not open the
   model. The unit tests run the app in-process, never the built image as that user. Fix: create
   `/models` (0755) before the copy. Checked before the next deployment by running the image locally as
   uid 10020 with a read-only root filesystem.
2. **Smoke predictions refused** (run 2, fixed in `53058c8`). `kubectl create --raw -f -` posts the body
   without a Content-Type header, and FastAPI parses a body as JSON only under `application/json`, so every
   prediction got 422. Fix: the HTTP checks go through a local `kubectl proxy` started with the release
   credentials, so the path (API server proxy) and the RBAC rules are unchanged, and the requests carry
   the header. Regression test: `test_cluster_posts_json_through_the_api_server_proxy`.
3. **Host crash on a refusal** (runs 4 and 5, fixed in `9b83142`). The release step stored the refusal
   correctly, but the host looked for a key the stage never returns. The two reports exist only in storage
   from that attempt, and their local copies were fetched afterwards. Regression test:
   `test_host_deploy_stops_at_a_refusal_without_building`; the host module is now also in the standard
   library-only import check.

One test defect was found before the demo, by the live access tests: `kubectl auth can-i create pods/exec`
reads `pods/exec` as a pod named `exec`, so subresources must be passed with `--subresource`. The release
RBAC tables were rewritten as exact `can-i` questions: 13 allowed, 26 denied in the namespace, 4 in other
namespaces and 5 at cluster scope, all as expected.

## Times

Release-step time is the report's `duration_s` (prepare not included); the phases come from the report
(host phases included); wall time is `time` on the host command, including building the step images from
cache and starting the release container twice.

| # | Outcome | Build + push (host) | Checks | Promote / roll back | Release step | Wall |
|---|---|---|---|---|---|---|
| 1 | rolled back | 84.9 + 1.4 s (first build) | 8.5 s | 0.2 s | 9.3 s | 104.1 s |
| 2 | rolled back | 0.9 + 0.9 s | 6.5 s | 0.1 s | 7.1 s | 19.1 s |
| 3 | promoted | 0.7 + 0.9 s | 6.7 s | 6.6 s (3 new pods) | 13.9 s | 26.2 s |
| 8 | rolled back (crash) | 0.7 + 0.9 + 2.2 s (fault layer) | 2.2 s | 0.4 s | 3.1 s | 14.6 s |
| 9 | rolled back (wrong scores) | 0.6 + 0.9 + 1.6 s (fault layer) | 6.5 s | 0.3 s | 7.3 s | 18.4 s |
| 10 | promoted | 0.7 + 0.9 s | 6.7 s | 15.2 s (3 pods replaced) | 22.5 s | 32.3 s |
| 11 | manual rollback | – | 17.5 s (3 pods replaced) | 0.2 s | 18.1 s | 22.8 s |

Most of the checks phase is waiting for the canary pod to be ready (6 s in every run: startup, model
load and the probe periods). A rebuilt image costs under 2 s because the base and package layers come from
the cache.

## Limits

- **Canary traffic while the checks run**: a ready but wrong canary answers about a quarter of the Service
  requests for a few seconds before it is rolled back (the `wrong_scores` canary did, run 9). A crashing one
  gets none.
- **False rollback by chance**: the traffic check requires at least one canary answer out of 24. With one
  canary among four pods, a healthy canary gets none with probability 0.75^24 ≈ 0.1%; it is then rolled
  back (the safe direction) and the report says why.
- **Refusal reports name the requested run only in the reason text** (`requested` holds who and how, not
  which run). A structured field fits Block G, when `requested` also records the CI trigger.
- One node, local registry, no ingress: enough to show the release logic, not production capacity.
