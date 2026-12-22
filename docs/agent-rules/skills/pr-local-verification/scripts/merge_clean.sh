#!/bin/bash
# Merge a pull request that is green and clean, without waiting for a human approval
# (owner rule, 2026-12-21). The conditions, and the reason each refusal gives, are in
# merge_clean.py beside this file; run that with --self-test to exercise its readers.
#
#   merge_clean.sh <pr-number> <verified head>           # check only: nothing is merged
#   merge_clean.sh <pr-number> <verified head> --merge   # merge commit, --admin, this head only
#
# `--admin` carries the merge past develop's required review; it is used for this case
# only. Any other use of --admin needs the owner's explicit word for that PR.
exec python3 "$(dirname "$0")/merge_clean.py" "$@"
