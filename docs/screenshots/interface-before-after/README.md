# Interface before and after the rework (2026-11-10)

These are the same pages before and after the interface feedback from the owner's credit run. The rework uses Streamlit's built-in components and bundled charts only. Screenshots were taken with the headless Chrome already installed on Windows (same method as `docs/screenshots/`). Width is 1440 px. Long pages are captured whole.

The runs:
- **Before:** test run agentic-20261110T163413Z-ee6c43, on the interface as it ran before the rework. That interface image was built before the model-step family facts were added, so a few fact labels there read "production accepts empty".
- **After:** test run agentic-20261110T171239Z-a983c9, with the same file and the same decisions:
  - SEX as the sensitive attribute;
  - the agent's top cleaning plan;
  - test share 0.2;
  - the same chat question at the model step;
  - histogram gradient boosting with balanced class weights;
  - stopped at release, nothing deployed.
- **Working screen:** taken during a third test run, agentic-20261110T173313Z-4f46eb, stopped at the model step. On the after run, training was too quick to catch.
- **History page:** both history shots show the owner's real credit run agentic-20261110T152918Z-371a19, which was promoted.

All test-run decisions were signed "Claude Code (live test)".

| Pair | What changed |
|---|---|
| 01-runs | The step bar is now badges: done steps checked, the current step marked "now". |
| 02-ingest (02b: lower half, before only) | Facts as metric cards (rows, columns, missing %, duplicates), a missing-values chart, and colored badges for column kinds and flags. The full tables are folded in expanders. Option cards are titled by what they do (target and task, retyped and dropped columns, sensitive attribute). The top card is marked "Recommended by the agent". |
| 03-ingest-edit-click | Before: clicking Edit gave no visible feedback. After: the page scrolls to the editor, which shows the banner "Editing option 1 (agent's rank 1)". Below the banner, "What you changed versus the agent's option" lists "sensitive: none → SEX". |
| 04-working | A toast confirms the decision is sent. The status line says "applying your decision". A spinning panel shows what happens now and what comes next. The page moves to the next pause by itself. |
| 05-cleaning | The target's name sits on its own line, and the class balance chart sits beside the missing-values chart. Plan titles read like "Plan: clip 12 columns · one-hot encode 9 columns · standard scale 2 columns". |
| 06-split | Cards for rows, task and split type, plus the class balance chart. Option titles read like "Test share 20% · 6,000 test rows, 24,000 for training". |
| 07-model-with-chat | Model titles read like "Model: histogram gradient boosting · classes weighted equally". The chat uses chat bubbles for the person and the agent. |
| 08-train | The agent's explanation is in a chat bubble. Confirm sits in a card, with the full catalog, custom request and Stop in expanders. |
| 09-gate | The verdict comes first. The main metric is a card with the Dummy baseline beside it. Each gate rule has a passed/failed badge. |
| 10-registry | Training result as cards: each test metric with its Dummy baseline, per-group metrics as a bar chart, and the confusion matrix. **This after shot predates the last fix:** its per-group chart is still vertical, with cut-off metric names. The release and history shots show the horizontal version. |
| 11-release | Same training-result cards (horizontal per-group bars), then the placement and the checks to come. |
| 12-history-credit-run | Every pause as a story: the agent in a chat bubble, the result in a colored card, and the train step's metrics as cards. This run was trained before the train result saved per-group metrics and the confusion matrix, so neither appears here. |
| 13-history-test-run (after only) | A run trained after that change: per-group bar chart and confusion matrix in its history. |

One thing found at the model step, in both the before and the after runs, for the report: the agent's chat answer said logistic regression would refuse the empty values the production family accepts. The step's facts say the opposite ("models that would start a new family: none"). The answer has no unsupported number, so the number check did not flag it.
