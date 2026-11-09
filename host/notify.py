"""Discord notifications and CI job summaries (host side, standard library only).

The host announces how each run or release ended: an older run from its run record, with the
concerns agents raised for the approver; a release rolled back by an operator, refused or
failed (host/release.py), with who decided. A run of the graph is announced by the watcher
(host/watcher.py): when it waits for a decision, fails or finishes. The same text goes
to the GitHub job summary when the process runs in a workflow. The workflows
(.github/workflows/) post only when a job fails or is cancelled before an orchestrator
could report (JOB_STATUS: the job's status, failure or cancelled):

    JOB_STATUS=failure python3 -m host.notify job-failed

The webhook URL is DISCORD_WEBHOOK_URL from the environment, else from the .env file
the orchestrators use (MLOPS_ENV_FILE, default the repository's .env). It stays on the
host: no step container receives it (tests/check_compose_isolation.py), it is never
printed, and messages cannot mention anyone (allowed_mentions). Without a URL nothing is
sent. A failed post is a warning: it never changes the outcome it reports.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

WEBHOOK_VARIABLE = "DISCORD_WEBHOOK_URL"
WEBHOOK_PREFIX = "https://discord.com/api/webhooks/"
APPROVAL_UI_URL = "http://localhost:8501"  # the approval interface, on the owner's machine
MAX_CONTENT = 2000  # Discord's limit for one message
USER_AGENT = "mlops-project-notify/1.0"  # Discord's edge refuses urllib's default agent
TIMEOUT_S = 10

ICONS = {"awaiting_approval": "⏳", "stopped": "🛑", "failed": "❌", "promoted": "✅", "rolled_back": "↩️",
         "unchanged": "➖", "refused": "⛔", "retired": "📦"}


def ci_run_url(environ=os.environ) -> str | None:
    """Link to the GitHub Actions run this process belongs to, if any."""
    parts = [environ.get(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")]
    return "{}/{}/actions/runs/{}".format(*parts) if all(parts) else None


def webhook_url(env_file: Path, environ=os.environ) -> str | None:
    """DISCORD_WEBHOOK_URL from the environment, else from env_file (KEY=VALUE lines)."""
    url = environ.get(WEBHOOK_VARIABLE, "").strip()
    if not url and env_file.is_file():
        for line in env_file.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == WEBHOOK_VARIABLE:
                url = value.strip().strip("'\"")
    if url and not url.startswith(WEBHOOK_PREFIX):
        warn(f"{WEBHOOK_VARIABLE} does not start with {WEBHOOK_PREFIX}: nothing sent")
        return None
    return url or None


def warn(message: str) -> None:
    prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else "warning: "
    print(f"{prefix}notification: {message}", file=sys.stderr)


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    text = value if isinstance(value, str) else json.dumps(value)
    return text if len(text) <= 80 else text[:79] + "…"


def _short(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


# --- messages ---------------------------------------------------------------------------------

def pipeline_message(record: dict) -> str:
    """How a pipeline run ended, from its run record. Only rules that ran are listed."""
    outcome, trigger = record["outcome"], record["trigger"]
    status, run_id = outcome["status"], record["run_id"]
    title = {"awaiting_approval": "awaiting approval", "stopped": f"stopped at {outcome['stage']}",
             "failed": f"failed at {outcome['stage']}"}[status]
    lines = [f"{ICONS[status]} **Pipeline run {title}**: `{run_id}`",
             f"Upload `{record['dataset']['id']}`, gate `{record['gate']['path']}`, commit "
             f"`{record['code']['git_commit'][:7]}`, {record['duration_s']:.0f} s, by {trigger['by']} ({trigger['via']})",
             f"Reason: {_short(outcome['reason'])}"]
    concerns = record.get("concerns") or []  # raised by the agents (agentic pipeline only)
    if concerns:
        lines.append(f"⚠️ {len(concerns)} concern{'s' if len(concerns) != 1 else ''} raised by the agents, for the "
                     "approver:")
        lines += [f"- {c['raised_by'].replace('_', ' ')}: {_short(c['concern'], 220)}" for c in concerns]
    results = (record["gate"]["results"] or {}).get(outcome["stage"]) or {}
    shown = {"stopped": ("fail",), "awaiting_approval": ("pass", "fail")}.get(status, ())
    for rule in results.get("rules", []):
        if rule["status"] in shown:
            lines.append(f"- {rule['rule']}: {_fmt(rule['value'])} (threshold {_fmt(rule['threshold'])}), "
                         f"{rule['status']}")
    if status == "awaiting_approval":
        lines += [f"Decide in the approval interface: {APPROVAL_UI_URL}",
                  "or on the host (--decision reject to reject):",
                  f'`python3 -m host.approve {run_id} --decision approve --approver "Full Name" '
                  f'--reason "..."`']
    if trigger.get("ci_run"):
        lines.append(f"CI run: {trigger['ci_run']}")
    return "\n".join(lines)


def release_message(report: dict) -> str:
    """How a release ended, from its deployment report."""
    outcome, requested = report["outcome"], report["requested"]
    status, kind = outcome["status"], report["kind"]
    title = {
        ("deploy", "promoted"): "Release promoted",
        ("deploy", "rolled_back"): "Release rolled back automatically",
        ("rollback", "rolled_back"): "Manual rollback done",
        ("retire", "retired"): "Family retired",
    }.get((kind, status), f"{ {'rollback': 'Manual rollback', 'retire': 'Retire'}.get(kind, 'Release') } {status.replace('_', ' ')}")
    asked = f"by {requested['by']} ({requested['via']})"
    if requested.get("target"):  # schema 1 reports (Block F) did not record it
        asked = f"requested {requested['target']} " + asked
    lines = [f"{ICONS[status]} **{title}**: `{report['deployment_id']}`", asked[0].upper() + asked[1:]]
    target, image, endpoint = report.get("target"), report.get("image"), report.get("endpoint")
    if endpoint:   # reports before schema 3 have none
        lines.append(f"Family {endpoint['family']} on {endpoint['address']}")
    if target:
        lines.append(f"Model `{target['run_id']}`, approved by {target['approval']['approver']}")
    if image:
        lines.append(f"Image `{image['ref'].rsplit('@', 1)[-1][:19]}`, commit `{str(image['git_commit'])[:7]}`"
                     + (f", deliberately broken: {image['fault']}" if image.get("fault") else ""))
    lines.append(f"Reason: {_short(outcome['reason'])}")
    decision = report.get("decision") or {}
    if decision:
        who = decision["decided_by"].replace("operator:", "operator ").replace("_", " ")
        lines.append(f"Decided by {who}: {decision['decision']}")
    concerns = decision.get("concerns") or []  # raised by the release agent (agentic pipeline only)
    if concerns:
        lines.append(f"⚠️ {len(concerns)} concern{'s' if len(concerns) != 1 else ''} raised by the release agent:")
        lines += [f"- {_short(c['concern'], 220)}" for c in concerns]
    lines += [f"- failed check {c['check']} on {c['target']}: {_short(c['summary'], 160)}"
              for c in report["checks"] if not c["passed"]]
    stable = (report.get("after") or {}).get("stable")
    if stable:
        lines.append(f"Serving now: `{stable['model_run_id']}`, revision {stable['revision']}, "
                     f"{stable['ready_replicas']}/{stable['replicas']} pods ready, commit `{str(stable['git_commit'])[:7]}`")
    if requested.get("ci_run"):
        lines.append(f"CI run: {requested['ci_run']}")
    return "\n".join(lines)


def error_message(what: str, error: str, environ=os.environ) -> str:
    """An orchestrator could not finish (no run record or report to describe)."""
    lines = [f"{ICONS['failed']} **{what} could not complete**", f"Error: {_short(error, 600)}"]
    if ci_run_url(environ):
        lines.append(f"CI run: {ci_run_url(environ)}")
    return "\n".join(lines)


def job_failed_message(environ=os.environ) -> str:
    sha = environ.get("GITHUB_SHA", "")[:7] or "?"
    ended = "was cancelled" if environ.get("JOB_STATUS") == "cancelled" else "failed"
    lines = [f"{ICONS['failed']} **Workflow {environ.get('GITHUB_WORKFLOW', '?')} {ended}** on commit `{sha}` "
             f"({environ.get('GITHUB_EVENT_NAME', '?')} by {environ.get('GITHUB_ACTOR', '?')})"]
    if ci_run_url(environ):
        lines.append(f"CI run: {ci_run_url(environ)}")
    return "\n".join(lines)


# --- delivery ---------------------------------------------------------------------------------

def post(url: str, content: str, opener=urllib.request.urlopen) -> bool:
    if len(content) > MAX_CONTENT:
        content = content[:MAX_CONTENT - 1] + "…"
    body = json.dumps({"content": content, "allowed_mentions": {"parse": []}}).encode()
    request = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
    try:
        with opener(request, timeout=TIMEOUT_S) as response:
            return 200 <= response.status < 300
    except urllib.error.HTTPError as e:  # its text never contains the URL
        warn(f"Discord answered HTTP {e.code}")
    except (urllib.error.URLError, OSError) as e:
        warn(f"Discord unreachable ({getattr(e, 'reason', e)})")
    return False


def announce(content: str, *, env_file: Path, environ=os.environ, opener=urllib.request.urlopen) -> bool:
    """Job summary (in a workflow) and Discord (when configured). True if Discord got it."""
    summary = environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(content.replace("\n", "\n\n") + "\n\n")  # Markdown: one paragraph per line
    url = webhook_url(env_file, environ)
    if not url:
        print(f"notification: {WEBHOOK_VARIABLE} not set, nothing sent", file=sys.stderr)
        return False
    return post(url, content, opener)


def main() -> int:
    from host.containers import ENV_FILE

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("job-failed", help="a workflow job failed or was cancelled before an orchestrator could report")
    parser.parse_args()
    announce(job_failed_message(), env_file=ENV_FILE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
