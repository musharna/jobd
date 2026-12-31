---
name: submit-jobs
description: Use before submitting work to jobd with jobd_submit, and when a jobd job is stuck queued, was killed, or failed oddly. Covers sizing GPU, RAM and CPU requests, cwd, keeping a long job alive under the idle watchdog, waiting, and reading the result.
---

# Submitting jobs to jobd

## Before you submit

- **Preview first.** `dry_run=true` runs full validation and routing and
  returns `would_route_to` / `would_use_worker` without queueing anything.
- **GPU jobs: check the fleet.** `jobd_workers` shows each worker's
  `free_vram_gb` and `unregistered_vram_gb` (VRAM held by work jobd did not
  start).
- **Size VRAM by what the job needs, not by the card.** A worker matches only
  if the request is at most its free VRAM minus a 1 GB safety margin. A
  `cuda-Ngb` tag resolves to a request of N GB, so asking for the tag that
  equals a card's size (`cuda-24gb` on a 24 GB card) can never dispatch even
  on an idle machine. Pass `extra.vram_gb` with the real need, or `gpu=true`
  alone, which asks for a 2 GB floor.
  The submit reply's `vram_history`, when present, is the project's recent
  measured GPU memory peaks; size the next request from it.
- **Size RAM the same way.** Pass `extra.ram_gb` for any job that needs more
  than about 1 GB; without it a worker with 1 GB free takes the job, and two
  big jobs on one machine can get each other killed. `ram_history`, when
  present, is the project's recent measured RAM peaks.
- **CPUs come only from a profile.** Without `extra.profile` a job declares
  1 CPU. A multi-process job should name a profile that matches its worker
  count.
- **`cwd` must be absolute and must exist on the worker that runs the job.**
  A worker that lacks it refuses the job (`cwd_missing`). A directory that
  lives on only one machine, such as a git worktree, needs `host` pinned to
  that machine.
- **`extra.env` values are passed literally.** `"$API_KEY"` arrives as that
  string; nothing expands it.

## Keep a long job alive

The idle watchdog counts bytes on the job's own stdout/stderr pipe, not
writes to your log files. A job that prints nothing for `idle_timeout_s` is
killed with `termination_reason` `idle_timeout`, even while it is busy.

- Don't redirect all output to a file (`> run.log 2>&1`).
- Don't end the command with a stage that prints only at EOF (`| tail`,
  `| head`, `| sort`, `| wc`). jobd already keeps the log.
- To keep a file copy too: `stdbuf -oL -eL <cmd> 2>&1 | tee run.log`, with
  `set -o pipefail` so the exit code survives the pipe.
- If one unit of work can run silent longer than the timeout (a sampler with
  progress off, a long solver), set `extra.idle_timeout_s` above the slowest
  unit when you submit.

## Wait and read the result

- `wait=true` blocks at most 270 s. For longer jobs, poll `jobd_status`.
- Terminal states: `completed`, `failed`, `cancelled`, `preempted`,
  `orphaned`, `scheduling_timeout`. Success is `completed` with exit code 0.
  A watcher that waits for `succeeded` never fires.
- Before treating a failure as real, read `termination_reason`. A duration
  equal to a configured timeout means the harness killed the job. `oom_killed`
  means it ran out of memory (its own limit, or the whole machine's), not that
  someone cancelled it: check `peak_ram_gb` before resubmitting.
- `jobd_logs` `tail_bytes` counts bytes, not lines. Ask for enough (4000 or
  more) to see the last few lines.

## When a job is stuck queued

`jobd_status` says what; `jobd_events` (filter by `job_id`) says why. A job
that sits queued while workers are idle is usually a request no worker can
satisfy (VRAM, a tag, a host pin, or a missing `cwd`), not load. Fix the
request and resubmit; set `extra.scheduling_timeout_s` so a job that can't
be placed ends instead of waiting forever.
