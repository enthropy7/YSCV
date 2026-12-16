"""Offline checks for the GitHub contributor agreement workflow."""

from unittest import TestCase
from unittest.mock import patch

from scripts import check_cla as cla


def user(uid):
    return {"id": uid, "login": f"author{uid}", "type": "User"}


def comment(uid, **changes):
    return {
        "id": 42, "user": user(uid), "body": cla.ACCEPT,
        "html_url": f"{cla.WEB}/pull/3#issuecomment-42",
        "created_at": "2026-01-01", "updated_at": "2026-01-01", **changes,
    }


class Agreement(TestCase):
    def setUp(self):
        self.pr = {
            "user": user(2), "head": {"sha": "abc"}, "base": {"ref": "main"},
            "state": "open", "commits": 1,
        }
        self.commits = [{"author": user(2), "sha": "abc"}]
        self.comments = []
        self.states = []
        self.posts = []

    def request(self, path, data=None, method=None):
        if path == "pulls/7":
            return self.pr
        if path == "pulls/7/commits?per_page=100&page=1":
            return self.commits
        if path.startswith("issues/comments?"):
            start = (int(path.split("=")[-1]) - 1) * 100
            return self.comments[start:start + 100]
        if path == "statuses/abc":
            self.assertEqual(data["context"], "YSCV CLA")
            self.states.append(data["state"])
        elif path in ("issues/7/comments", "issues/comments/42"):
            self.posts.append((method, data["body"]))
        else:
            self.fail(path)

    def verify(self, state):
        with patch.object(cla, "api", self.request):
            cla.check(7, 1, "trusted-revision")
        self.assertEqual(self.states, ["pending", state])

    def test_first_pr(self):
        self.verify("failure")
        self.assertIn(cla.ACCEPT, self.posts[0][1])
        self.assertIn("/trusted-revision/CLA.md", self.posts[0][1])

    def test_old_comment_tracks_account_after_rename_and_pagination(self):
        self.comments = [comment(4)] * 100 + [comment(2)]
        self.pr["user"]["login"] = "newname"
        self.commits[0]["author"]["login"] = "newname"
        self.verify("success")
        self.assertIn("[newname]", self.posts[0][1])

    def test_only_exact_original_pr_comments_count(self):
        self.comments = [
            comment(2, body="> " + cla.ACCEPT),
            comment(2, body=cla.ACCEPT.replace("1.0", "0.9")),
            comment(2, updated_at="later"),
            comment(2, html_url=f"{cla.WEB}/issues/2#issuecomment-42"),
            comment(8, user={**user(8), "login": "author2"}),
            comment(2, user={**user(2), "type": "Bot"}),
        ]
        self.verify("failure")

    def test_multiple_authors(self):
        self.pr["commits"] = 2
        self.commits.insert(0, {"author": user(3), "sha": "def"})
        self.comments = [comment(2)]
        self.verify("failure")
        self.assertIn("author3", self.posts[0][1])

    def test_owner_exemption_uses_numeric_id(self):
        self.pr["user"] = self.commits[0]["author"] = user(1)
        self.verify("success")
        self.assertFalse(self.posts)

    def test_unlinked_commit(self):
        self.comments = [comment(2)]
        self.commits[0]["author"] = None
        self.verify("failure")
        self.assertIn("commit email", self.posts[0][1])

    def test_recheck_updates_bot_receipt(self):
        self.comments = [comment(2), comment(
            4, user={**user(4), "login": "github-actions[bot]"},
            html_url=f"{cla.WEB}/pull/7#issuecomment-42", body=cla.MARKER,
        )]
        self.verify("success")
        self.assertEqual(self.posts[0][0], "PATCH")

    def test_incomplete_commit_list(self):
        self.pr["commits"] = 2
        self.verify("error")

    def test_changed_agreement(self):
        with patch.object(cla, "DIGEST", "unreviewed"):
            self.verify("error")

    def test_changed_head_never_receives_stale_success(self):
        self.comments = [comment(2)]
        def moved(path, *args):
            if path == "pulls/7" and self.states:
                return {**self.pr, "head": {"sha": "def"}}
            return self.request(path, *args)
        with patch.object(cla, "api", moved):
            cla.check(7, 1, "trusted-revision")
        self.assertEqual(self.states, ["pending"])
        self.assertFalse(self.posts)
