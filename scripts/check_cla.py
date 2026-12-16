"""Check GitHub PR comments using only the default branch's agreement and code."""

import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

REPO = "enthropy7/YSCV"
WEB = f"https://github.com/{REPO}"
ACCEPT = "I agree to the YSCV CLA 1.0"
DIGEST = "dd318d106af05166ab1366f0026d203f79710d71d2b50ea97e42bc946916b84a"
MARKER = "<!-- yscv-cla -->"


def api(path, data=None, method=None):
    request = Request(
        f"https://api.github.com/repos/{REPO}/{path}",
        data=json.dumps(data).encode() if data is not None else None,
        method=method,
        headers={
            "Authorization": "Bearer " + os.environ["GH_TOKEN"],
            "Content-Type": "application/json",
            "Accept": "application/vnd.github+json",
        },
    )
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def pages(path):
    page = 1
    while True:
        items = api(f"{path}?per_page=100&page={page}")
        yield from items
        if len(items) < 100:
            return
        page += 1


def signatures(number, authors):
    """Reuse exact, unedited comments on PRs in this repository across renames."""
    signed = {}
    receipt = None
    for comment in pages("issues/comments"):
        url = comment["html_url"]
        user = comment["user"]
        if not user or not url.startswith(f"{WEB}/pull/"):
            continue
        if (user["login"] == "github-actions[bot]" and
                url.startswith(f"{WEB}/pull/{number}#") and
                comment["body"].startswith(MARKER)):
            receipt = comment
        if (user["id"] in authors and user["type"] == "User" and
                comment["body"].strip() == ACCEPT and
                comment["created_at"] == comment["updated_at"]):
            signed.setdefault(user["id"], (url, comment["created_at"]))
    return signed, receipt


def check(number, owner, revision):
    path = f"pulls/{number}"
    pr = api(path)
    if pr["base"]["ref"] != "main" or pr["state"] != "open":
        return
    sha = pr["head"]["sha"]

    def status(state, description):
        api(f"statuses/{sha}", {
            "context": "YSCV CLA", "state": state, "description": description,
            "target_url": f"{WEB}/pull/{number}",
        })

    status("pending", "Checking contributor agreements")
    if hashlib.sha256(Path("CLA.md").read_bytes()).hexdigest() != DIGEST:
        status("error", "Agreement changed. Review the version and acceptance text.")
        return
    if pr["commits"] > 250:
        status("failure", "Split this PR. GitHub lists at most 250 commits per pull request.")
        return
    commits = list(pages(f"{path}/commits"))
    if len(commits) != pr["commits"] or not commits or commits[-1]["sha"] != sha:
        status("error", "Commit list changed or incomplete. Comment recheck to retry.")
        return

    authors = {pr["user"]["id"]: pr["user"]["login"]}
    unlinked = []
    for commit in commits:
        author = commit["author"]
        if author:
            authors[author["id"]] = author["login"]
        else:
            unlinked.append(commit["sha"][:10])
    authors.pop(owner, None)

    signed, receipt = signatures(number, authors)
    missing = [login for uid, login in authors.items() if uid not in signed]
    lines = [MARKER, f"[YSCV CLA 1.0]({WEB}/blob/{revision}/CLA.md) · `{sha[:10]}`", ""]
    if missing:
        lines += [
            "Pending confirmation from " + ", ".join(missing) + ".",
            "Contributors retain copyright and authorize commercial use, including proprietary products.",
            "Confirm acceptance once in a separate comment.",
            "", f"```text\n{ACCEPT}\n```", "",
        ]
    if unlinked:
        lines += ["Link the commit email to a GitHub account for " + ", ".join(unlinked) + "."]
    if missing or unlinked:
        lines += ["Comment `recheck` to retry. Keep personal details out of the thread."]
    else:
        lines += ["The submitter and linked commit authors passed the CLA check."]
    for uid, (url, date) in signed.items():
        lines.append(f"- [{authors[uid]}]({url}) · account {uid} · {date}")

    latest = api(path)
    if latest["head"]["sha"] != sha or latest["state"] != "open" or latest["base"]["ref"] != "main":
        return
    body = "\n".join(lines)
    if receipt and receipt["body"] != body:
        api(f"issues/comments/{receipt['id']}", {"body": body}, "PATCH")
    elif not receipt and (authors or unlinked):
        api(f"issues/{number}/comments", {"body": body})
    if missing or unlinked:
        status("failure", "Contributor agreement or linked account required. See the PR.")
    else:
        status("success", "Contributor agreements checked")


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    pull = event.get("pull_request") or event["issue"]
    check(pull["number"], event["repository"]["owner"]["id"], os.environ["GITHUB_SHA"])
