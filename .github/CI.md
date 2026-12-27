# Diagnosing macOS CI cancellations

Inspect the job and its GitHub check annotations before retrying a cancelled matrix cell.

```sh
gh api "repos/MuuYesen/trade-learn/actions/jobs/${job_id}" \
  --jq '{created_at, started_at, completed_at, conclusion, runner_id, runner_name,
         steps: [.steps[] | {name, started_at, completed_at, conclusion}]}'
gh api "repos/MuuYesen/trade-learn/check-runs/${job_id}/annotations" \
  --jq '.[].message'
```

In the jobs below, the Jobs API populated `started_at` even while the job was
waiting for a runner. For an unassigned job, check for `runner_id: 0`, an
empty runner name, no steps, and GitHub's runner-acquisition annotation before
interpreting the timestamp difference as execution time. Once the workflow run
has finished, use the targeted rerun command in [the CI workflow](workflows/ci.yml)
to recover just the affected matrix cell.

## December 27, 2026 evidence

All job times are UTC. The cancelled jobs had an empty runner name and
`steps: []`. GitHub annotated each with “The job was not acquired by Runner of
type hosted even after multiple attempts” and a macOS arm64 capacity warning.

| Run and macOS Python 3.13 job | Created | Started | Completed | Runner ID | Steps | Result |
| --- | --- | --- | --- | ---: | ---: | --- |
| [52121101756 attempt 1](https://github.com/MuuYesen/trade-learn/actions/runs/52121101756/job/161166454265) | 14:15:32 | 14:15:32 | 14:30:33 | 0 | 0 | Cancelled after 15m01s |
| [52121101756 attempt 2](https://github.com/MuuYesen/trade-learn/actions/runs/52121101756/job/161183042352) | 14:58:12 | 14:58:12 | 15:13:12 | 0 | 0 | Cancelled after 15m00s |
| [52121101756 attempt 3](https://github.com/MuuYesen/trade-learn/actions/runs/52121101756/job/161192559716) | 15:21:55 | 15:21:55 | 15:36:55 | 0 | 0 | Cancelled after 15m00s |
| [52151707684 attempt 1](https://github.com/MuuYesen/trade-learn/actions/runs/52151707684/job/161264291120) | 18:22:54 | 18:22:54 | 18:37:55 | 0 | 0 | Cancelled after 15m01s |
| [52179657207 attempt 1](https://github.com/MuuYesen/trade-learn/actions/runs/52179657207/job/161354177493) | 22:15:48 | 22:15:48 | 22:30:49 | 0 | 0 | Cancelled after 15m01s |
| [52179657207 attempt 2](https://github.com/MuuYesen/trade-learn/actions/runs/52179657207/job/161368818181) | 22:54:49 | 22:54:51 | 23:09:59 | 1000019968 | 18 | Passed in 15m08s from start |

The successful retry started `Set up job` at 22:54:51 and ran pytest from
22:55:49 to 23:09:12, followed by coverage checks and doctests. In the separate
[run 52154378306](https://github.com/MuuYesen/trade-learn/actions/runs/52154378306/job/161273000083),
a runner started setup at 18:45:08 and Ruff failed at 18:45:56. GitHub skipped
pytest after the Ruff failure.

The workflow revisions for [52121101756](https://github.com/MuuYesen/trade-learn/blob/02d02c620ac180fd463de285483509744e788c7c/.github/workflows/ci.yml#L73-L115),
[52151707684](https://github.com/MuuYesen/trade-learn/blob/2e204dc5b52340be1192605a8ecbf6e55d11df98/.github/workflows/ci.yml#L73-L115)
and [the retry](https://github.com/MuuYesen/trade-learn/blob/3bdf0f2965383491e852657c86ef32afb9a3a79e/.github/workflows/ci.yml#L73-L119)
put `timeout-minutes: 15` on the Ubuntu bootstrap job. The macOS cell runs
inside the separate `test` job, which has no explicit timeout. Bootstrap
success is a prerequisite for the test job.

Top-level `cancel-in-progress: true` groups ordinary CI by workflow and PR
number, falling back to the ref for non-PR runs. In run 52151707684, the replacement
run 52154378306 was created at 18:43:53, 5m58s after the macOS cancellation.
The still-running [Windows job](https://github.com/MuuYesen/trade-learn/actions/runs/52151707684/job/161264291108)
was cancelled at 18:44:10 with a distinct annotation, “Canceling since a higher
priority waiting request for CI-142 exists.” This accounts for the later
workflow-wide cancellation. The earlier macOS cancellation is recorded separately
as a runner allocation failure.
