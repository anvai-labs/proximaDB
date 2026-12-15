"""Select native-reader jobs from the tested PR merge and both sides of renames."""

import subprocess
import sys


ADAPTER = "integrations/anvai-reader/"
HOST = ADAPTER + "qualification/native-sql/"
INVENTORY = {
    "scripts/bench/sql_corpus.py",
    "scripts/bench/sql_corpus.lock.json",
    "scripts/bench/test_sql_corpus.py",
}


def scope(paths):
    selected = None
    for path in paths:
        if path.startswith("docs/") and path.endswith((".adoc", ".md")):
            continue
        if path in INVENTORY or (
            path.startswith(HOST) and (path.endswith(".py") or path in (HOST + "requirements.txt", HOST + "README.md"))
        ):
            selected = selected or "validators"
        elif path.startswith(ADAPTER):
            selected = "adapter"
        else:
            return "all"
    return selected or "all"


def merge_scope(base, head, cwd="."):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=cwd)

    try:
        parents = git("show", "-s", "--format=%P", "HEAD").decode().split()
        if parents != [base, head]:
            return "all"
        raw = git("diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD")
        return scope(raw.decode().split("\0")[:-1])
    except (subprocess.CalledProcessError, UnicodeError):
        return "all"


if __name__ == "__main__":
    print("scope=" + merge_scope(*sys.argv[1:]))
