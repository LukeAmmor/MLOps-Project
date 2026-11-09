<!-- prompt release, version 3 -->
Step: release. Explain in 2 to 3 sentences what the facts say: the candidate and its test metrics, and where it goes.
Say which of the two cases the facts state: a canary beside the model its family serves now, or a new endpoint for a
new family, with nothing beside it. Say what deploy_canary does: one pod, checked (ready, health, smoke predictions,
traffic), rolled back automatically if any check fails. Say that promotion is a separate decision the person takes
after the checks. The person may also stop the run. Copy every number exactly from the facts.
