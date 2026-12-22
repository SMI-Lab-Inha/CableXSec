#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
#
# Rerun the jobs of a finished workflow run that never started because GitHub found no hosted
# runner for them. A job GitHub could not hand to a runner ends cancelled after about 15 minutes
# with the annotation "The job was not acquired by Runner of type hosted even after multiple
# attempts"; it happens when the macOS arm64 pool is short of capacity. Such a job ran none of
# our code, so rerunning it hides nothing. A job that ran and failed is never rerun.
#
# usage: rerun_unacquired.sh <owner/repo> <run id> <run attempt> [--dry-run]
#
# The jobs are judged by their latest execution over all the run's attempts (the run's job list,
# filter=latest), not by the last attempt alone, which lists only the jobs it reran. When every
# job whose latest execution failed went unacquired, the run's failed jobs are rerun together
# (GitHub reruns every job whose latest execution failed, so these alone). When some job failed
# on its own, the run stays failed whatever happens, and only the first unacquired job is rerun,
# alone, so that its own result is known; the next completion of the run reruns the next one.
# Reruns stop at the fourth attempt.
set -euo pipefail

repo=$1
run=$2
attempt=$3
dry_run=${4:-}
max_attempt=4

if [ "$attempt" -ge "$max_attempt" ]; then
  echo "run $run attempt $attempt: no further reruns (at most $max_attempt attempts)"
  exit 0
fi

unacquired=()
ran=0
jobs=$(gh api "repos/$repo/actions/runs/$run/jobs?filter=latest&per_page=100" --paginate \
  --jq '.jobs[] | select(.conclusion == "failure" or .conclusion == "cancelled" or .conclusion == "timed_out")
        | [.id, .conclusion, .name] | @tsv')
while IFS=$'\t' read -r id conclusion name; do
  [ -n "$id" ] || continue
  if gh api "repos/$repo/check-runs/$id/annotations" --jq '.[].message' | grep -q 'was not acquired by Runner'; then
    unacquired+=("$id")
    echo "not started (no runner acquired): $name"
  else
    ran=$((ran + 1))
    echo "ran and ended $conclusion, left as it is: $name"
  fi
done <<< "$jobs"

if [ "${#unacquired[@]}" -eq 0 ]; then
  echo "run $run (latest executions, attempt $attempt): no unacquired job"
  exit 0
fi

if [ "$ran" -eq 0 ]; then
  echo "rerunning the failed jobs of run $run (all ${#unacquired[@]} went unacquired)"
  [ "$dry_run" = "--dry-run" ] || gh run rerun "$run" --repo "$repo" --failed
else
  echo "rerunning job ${unacquired[0]} of run $run alone ($ran other job(s) failed on their own)"
  [ "$dry_run" = "--dry-run" ] || gh api -X POST "repos/$repo/actions/jobs/${unacquired[0]}/rerun" --silent
fi
