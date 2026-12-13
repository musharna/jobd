# Head-to-head: jobd against pueue, task-spooler, nq, HyperQueue and gpushift

This benchmark runs jobd and five other job-queue tools on the same small task set, on one
machine, and scores each answer against a known one. It is a different benchmark from
[agent_qa](../agent_qa/README.md), which compares an agent using jobd's MCP server with an agent
using jobd's CLI.

Order of the questions: first, does each tool give the right answer on the shared inputs
(correctness); then, what can it do at all (coverage); then, how fast and how heavy (speed). A
speed number is reported, never asserted.

We wrote the tasks and the adapters and we maintain jobd, so read the adapters
(`adapters.py`) before trusting a cell. An outside re-run is welcome.

## Reproduce

```bash
bash benchmarks/competitors/install.sh            # pinned tools into benchmarks/competitors/.tools/
uv run python benchmarks/competitors/run.py       # about 25 minutes; rewrites the tables below
uv run python benchmarks/competitors/run.py --quick --tools jobd,pueue   # a narrowed run
uv run pytest tests/test_competitor_bench.py      # the scorers and the sandbox
```

`install.sh` checks a SHA-256 for every download and installs nothing system-wide (Linux
x86_64; it needs `curl`, `dpkg-deb` and `uv`). The competitors are not dependencies of jobd:
gpushift goes into its own venv under `.tools/`, listed in `requirements.txt`, and
`uv.lock` is untouched. `results.json` holds every cell's detail from the run the tables
come from.

## The tools

| Tool | Version | What it is | Why it is here |
| --- | --- | --- | --- |
| [pueue](https://github.com/Nukesor/pueue) | 4.0.5 | Queue daemon for one machine | The mature single-machine queue the jobd README compares itself with |
| [task-spooler](https://manpages.ubuntu.com/manpages/noble/man1/tsp.1.html) (`tsp`) | 1.0.1, Ubuntu noble | Minimal queue server for one machine | Same |
| [nq](https://github.com/leahneukirchen/nq) | 0.3.1, Ubuntu noble | No daemon: each queued job is a process waiting on a lock | The smallest possible queue; a floor for overhead |
| [HyperQueue](https://github.com/It4innovations/hyperqueue) (`hq`) | 0.27.0 | Multi-node task scheduler from HPC | Runs jobs across several workers, like jobd |
| [gpushift](https://github.com/EdwardGlockner/gpushift) | 0.1.24 | GPU queue for a workstation shared with Claude Code agents; other machines can join | The closest tool to jobd: GPU memory aware, agent aware, multi-machine |

Searched for and not run:

- **Awaitless** (an MCP server for background jobs over local, SSH and Slurm backends, listed on
  glama.ai): no installable package found. The PyPI package named `awaitless` is an unrelated
  IPython helper, and npm has no package of that name.
- **The GPU fork of task-spooler** (`justanhduc/task-spooler`): not packaged for Ubuntu and not
  attempted. With no GPU here, its GPU allocation could not have been exercised anyway.
- **simple_gpu_scheduler** (PyPI): last release 2019; not attempted.
- **Slurm, Ray, SkyPilot, dstack**: out of scope for a one-machine sandbox. Each needs a cluster or
  a container runtime set up before the first job.

## How each tool is driven

Every tool is used the way its own docs show, so a miss is the tool's and not the harness's
quoting:

- **pueue** gets `pueue add --escape` (its flag for "this is an argv"). The "argv kept without the
  tool's escaping flag" row is the one place the plain `pueue add -- cmd` is scored.
  `pueue log --full` (plain, not `--json`) gives the output.
- **task-spooler** and **nq** are used as they ship. nq has one job running per queue directory
  by design, so it has no parallel limit to set.
- **HyperQueue**: dependencies go through a job file (`hq job submit-file`, `deps = [0]`), its only
  dependency mechanism. Arrays use `--array` with `$HQ_TASK_ID`. GPU memory is a generic
  `vram=sum(N)` resource that the operator declares per worker. The server runs with `--journal`
  so a restart can restore the queue.
- **gpushift**: CPU tasks use `--cpu`. The GPU task uses gpushift's own test switches
  (`GPUSHIFT_FAKE_GPUS`, and `GPUSHIFT_FAKE_GPU_PROCS={}` for "no other program holds GPU memory").
  Without the second one gpushift has no per-process readings, cannot compute free memory and so
  ignores `--vram`; on a real NVIDIA host the driver supplies those readings. Multi-machine runs a
  second gpushift home on loopback, joined with `gpushift serve` / `gpushift join`.
- **jobd**: a real broker, real workers and the `job` CLI, on a random loopback port. The workers
  run with `systemd-run` hidden from PATH; see the defect checks below for why. There is no GPU
  here, so for the GPU task the four workers are the heartbeats of the fleet fixture in
  `benchmarks/perf/workloads.py` (31, 7.5 and 23 GB free, and a CPU-only host), sent to the real
  `/heartbeat` and `/next-job` endpoints. Each job is offered to the smallest-VRAM host first, so a
  matcher that ignored VRAM would place it wrongly.

The inputs: an argv with a space, a `$`, a non-ASCII letter and a glob character; `exit 3` next to
`true`; the three SHA-256 example messages of FIPS 180-2, Appendix B, written into the job's
working directory, whose published digests are checked against `hashlib` before scoring; a
1.3 MB `seq` output; and two bytes that are not UTF-8.

## The sandbox

Nothing here touches a real broker, a systemd unit, a GPU or the network (`sandbox.py`):

- Each (tool, task) pair runs in a fresh temp directory with its own HOME, TMPDIR and state dirs.
  The environment is built from scratch, so no broker token or user config leaks in.
- PATH is a symlink farm without `systemd-run`, `systemctl`, `nvidia-smi`, `ssh`, `curl` and a few
  more.
- Every proxy variable points at a closed loopback port.
- The jobd URL is checked to be loopback and never port 8765, the default where a real broker
  would listen. `tests/test_competitor_bench.py` runs the real broker with a listener on 8765 that
  must hear nothing.
- Every process carries a run id in its environment, and teardown kills everything that carries
  it, including daemons that forked themselves away.

## Results

<!-- results:start (generated by run.py; edit run.py/report.py, not this block) -->

Run 2026-12-13 on jobd commit `11b85d8`: 4 CPUs, Linux 6.18.44-fc-v1607, Python 3.13.18, no GPU.

Versions: jobd 0.5.69, pueue 4.0.5, task-spooler 1.0.1+dfsg1-1 (Ubuntu noble), nq 0.3.1-4 (Ubuntu noble), hyperqueue v0.27.0, gpushift 0.1.24.

### Correctness: the right answer on the shared inputs

| Task | jobd | pueue | task-spooler | nq | hyperqueue | gpushift |
| --- | --- | --- | --- | --- | --- | --- |
| argv passed through exactly | pass | pass | pass | pass | pass | pass |
| exit 3 reported as failure, code 3 (and `true` as 0) | pass | pass | pass | pass | pass | pass |
| stdout and stderr both captured | pass | pass | pass | pass | pass | pass |
| FIPS 180-2 SHA-256 vectors, files in the job's cwd | pass | pass | pass | pass | pass | pass |
| `seq 1 200000` log retrieved byte-exact (1.3 MB) | **FAIL** | pass | pass | pass | pass | pass |
| non-UTF-8 bytes in the log kept as printed | **FAIL** | pass | pass | pass | pass | pass |
| job runs in the directory it was submitted from | pass | pass | pass | pass | pass | pass |

- `seq 1 200000` log retrieved byte-exact (1.3 MB), jobd: state=ok bytes=1048576/1288895 sha256 20e746d16eb0 != 5af7b95208fd
- non-UTF-8 bytes in the log kept as printed, jobd: state=ok output=b'\xef\xbf\xbd\xef\xbf\xbdok\n', want b'\xff\xfeok\n'

### Coverage: what each tool can do, checked by running it

| Task | jobd | pueue | task-spooler | nq | hyperqueue | gpushift |
| --- | --- | --- | --- | --- | --- | --- |
| argv kept without the tool's escaping flag | yes | no | yes | yes | yes | yes |
| submitter's environment reaches the job | no | yes | yes | yes | no | yes |
| B waits for A, and does not run if A fails | yes | yes | yes | no | error | yes |
| cancel a queued job | yes | yes | yes | yes | yes | yes |
| kill a running job | yes | yes | yes | yes | yes | yes |
| run at most 2 at once | yes | yes | yes | no | yes | yes |
| job array, index substituted | yes | no | no | no | yes | no |
| per-job time limit | yes | no | no | no | yes | no |
| automatic retry on failure | yes | no | no | no | no | no |
| queued job survives a daemon restart | yes | partial | no | no | yes | yes |
| place by free VRAM (4/16/28 GB fit, 40 GB waits) | yes | no | no | no | partial | yes |
| spread jobs over 2 workers | yes | no | no | no | yes | yes |
| MCP server an agent can drive | yes | no | no | no | no | no |

- argv kept without the tool's escaping flag, pueue: state=failed output=b'sh: 1: a: not found\n'
- submitter's environment reaches the job, jobd: job saw 'unset'
- submitter's environment reaches the job, hyperqueue: job saw 'unset'
- B waits for A, and does not run if A fails, nq: orders jobs, but runs the dependent even when its parent failed
- B waits for A, and does not run if A fails, hyperqueue: hq-server exited with status -6 during the task: panicked at crates/tako/src/internal/scheduler/taskqueue.rs:211:21: assertion `left == right` failed left: 2@0 [the task itself saw: no the dependent job did not run even after its parent succeeded]
- run at most 2 at once, nq: one queue runs one job at a time (a second NQDIR is a second queue)
- job array, index substituted, pueue: no job arrays
- job array, index substituted, task-spooler: no job arrays
- job array, index substituted, nq: no job arrays
- job array, index substituted, gpushift: no job arrays
- per-job time limit, pueue: no per-task time limit
- per-job time limit, task-spooler: no per-job time limit
- per-job time limit, nq: no per-job time limit
- per-job time limit, gpushift: no per-job time limit
- automatic retry on failure, pueue: no automatic retry (`pueue restart` re-queues by hand)
- automatic retry on failure, task-spooler: no automatic retry
- automatic retry on failure, nq: no automatic retry
- automatic retry on failure, hyperqueue: no re-run of a task that exits non-zero (--crash-limit covers worker crashes)
- automatic retry on failure, gpushift: no automatic retry (`gpushift retry` re-queues by hand)
- queued job survives a daemon restart, pueue: the queue came back paused after the restart; the job ran after `pueue start`
- queued job survives a daemon restart, task-spooler: queued job after restart: state=lost, ran=False
- queued job survives a daemon restart, nq: no daemon: each queued job is its own waiting process
- place by free VRAM (4/16/28 GB fit, 40 GB waits), jobd: 4 GB->bravo, 16 GB->charlie, 28 GB->alpha, 40 GB->None [live VRAM from worker heartbeats (fixture fleet)]
- place by free VRAM (4/16/28 GB fit, 40 GB waits), pueue: no GPU-aware placement
- place by free VRAM (4/16/28 GB fit, 40 GB waits), task-spooler: no GPU-aware placement
- place by free VRAM (4/16/28 GB fit, 40 GB waits), nq: no GPU-aware placement
- place by free VRAM (4/16/28 GB fit, 40 GB waits), hyperqueue: 4 GB->alpha, 16 GB->alpha, 28 GB->alpha, 40 GB->None [static amounts the operator declares per worker]
- place by free VRAM (4/16/28 GB fit, 40 GB waits), gpushift: 4 GB->bravo, 16 GB->alpha, 28 GB->alpha, 40 GB->None [fake GPUs (gpushift's test switch) on one machine]
- spread jobs over 2 workers, pueue: single machine; its README puts distributed execution out of scope
- spread jobs over 2 workers, task-spooler: single machine
- spread jobs over 2 workers, nq: single machine
- MCP server an agent can drive, pueue: no MCP server in the release
- MCP server an agent can drive, task-spooler: no MCP server in the release
- MCP server an agent can drive, nq: no MCP server in the release
- MCP server an agent can drive, hyperqueue: no MCP server in the release
- MCP server an agent can drive, gpushift: no MCP server; ships Claude Code hooks and slash commands instead

### Speed and footprint (this host; measured, not asserted)

| Measure | jobd | pueue | task-spooler | nq | hyperqueue | gpushift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle memory of its long-running processes (MiB RSS) | 119.4 | 7.4 | 0.8 | 0 | 30.5 | 27.6 |
| CLI does nothing (`--version`), median ms | 315.5 | 215.1 | 1.4 | 1.5 | 3.7 | 114.5 |
| Submit one job, CLI round trip (median ms) | 365.5 | 215 | 1.4 | 1.5 | 7.8 | 114.5 |
| Submit until the job's command has run (median ms) | 365.2 | 362.7 | 3.5 | 3.6 | 14.1 | 755.6 |
| Submit `true`, then the tool's own wait returns (median ms) | 730.7 | 2437 | 2.7 | 2.7 | 23.3 | 1232.1 |
| 100 `true` jobs, one at a time (jobs/s, median of runs) | 1 | 3.1 | 610 | 387.6 | 63.2 | 1 |

- CLI does nothing (`--version`), median ms, jobd: range 265 to 366.2 ms, n=20
- CLI does nothing (`--version`), median ms, pueue: range 214.8 to 215.9 ms, n=20
- CLI does nothing (`--version`), median ms, task-spooler: range 1.4 to 1.6 ms, n=20
- CLI does nothing (`--version`), median ms, nq: range 1.4 to 1.7 ms, n=20
- CLI does nothing (`--version`), median ms, hyperqueue: range 3.5 to 7.9 ms, n=20
- CLI does nothing (`--version`), median ms, gpushift: range 114.4 to 115.1 ms, n=20
- Submit one job, CLI round trip (median ms), jobd: range 315 to 415.7 ms, n=20
- Submit one job, CLI round trip (median ms), pueue: range 214.6 to 265.7 ms, n=20
- Submit one job, CLI round trip (median ms), task-spooler: range 1.3 to 3.6 ms, n=20
- Submit one job, CLI round trip (median ms), nq: range 1.4 to 3.8 ms, n=20
- Submit one job, CLI round trip (median ms), hyperqueue: range 3.5 to 8 ms, n=20
- Submit one job, CLI round trip (median ms), gpushift: range 114.3 to 115.1 ms, n=20
- Submit until the job's command has run (median ms), jobd: range 314.9 to 415.5 ms, n=15
- Submit until the job's command has run (median ms), pueue: range 265.6 to 367 ms, n=15
- Submit until the job's command has run (median ms), task-spooler: range 3.4 to 4 ms, n=15
- Submit until the job's command has run (median ms), nq: range 3.5 to 5.7 ms, n=15
- Submit until the job's command has run (median ms), hyperqueue: range 7.7 to 27.7 ms, n=15
- Submit until the job's command has run (median ms), gpushift: range 677.4 to 907 ms, n=15
- Submit `true`, then the tool's own wait returns (median ms), jobd: range 629.9 to 882.1 ms, n=15
- Submit `true`, then the tool's own wait returns (median ms), pueue: range 2435.5 to 2440 ms, n=15
- Submit `true`, then the tool's own wait returns (median ms), task-spooler: range 2.6 to 4.8 ms, n=15
- Submit `true`, then the tool's own wait returns (median ms), nq: range 2.6 to 5.1 ms, n=15
- Submit `true`, then the tool's own wait returns (median ms), hyperqueue: range 11.2 to 72 ms, n=15
- Submit `true`, then the tool's own wait returns (median ms), gpushift: range 228.7 to 1234.2 ms, n=15
- 100 `true` jobs, one at a time (jobs/s, median of runs), jobd: runs [1.0, 1.0, 1.0]
- 100 `true` jobs, one at a time (jobs/s, median of runs), pueue: runs [3.2, 3.1, 3.1]
- 100 `true` jobs, one at a time (jobs/s, median of runs), task-spooler: runs [510.2, 712.5, 610.0]
- 100 `true` jobs, one at a time (jobs/s, median of runs), nq: runs [357.1, 387.6, 450.8]
- 100 `true` jobs, one at a time (jobs/s, median of runs), hyperqueue: runs [62.3, 63.2, 64.3]
- 100 `true` jobs, one at a time (jobs/s, median of runs), gpushift: runs [1.0, 1.0, 1.0]

### Defect checks outside the shared table

- jobd: worker on a host with `systemd-run` installed but no user bus: **FAIL**. `echo hello` ended failed exit=1 output='Failed to connect to bus: No medium found'
- jobd: `job logs -f` / `job wait` stream equals the job's output: **FAIL**. +20 bytes on the 1288895-byte log; first difference at line 12774: [b'1277', b'4']; `printf no-newline` streamed as b'no-newline\n'
- HyperQueue: server stays up when a dependency job file follows one whose first task failed: **FAIL**. back to back: hq-server exited with status -6 during the task: panicked at crates/tako/src/internal/scheduler/taskqueue.rs:211:21: assertion `left == right` failed left: 2@0. Second file sent after the first settled: deps yes (dependent of a failed parent ends cancelled)

<!-- results:end -->

## What this shows

**Correctness.** All six tools ran the tricky argv exactly. They all reported `exit 3` with its
code, captured both streams, ran in the submit directory and produced the published FIPS 180-2
digests. jobd is the only tool that got anything wrong, on two tasks:

- **Long logs.** It returned only the last 1 MiB of a 1.3 MB log. The broker caps
  `/jobs/{id}/output` at 1 MiB; `job logs` says so on stderr, and the MCP tool `jobd_logs` reads the
  same endpoint. `job logs -f` replays the whole log, but it adds a newline at every 64 KiB chunk
  boundary (see the defect checks), so no jobd interface returned that log byte for byte.
- **Non-UTF-8 output.** It replaced two non-UTF-8 bytes with U+FFFD. The other five keep job
  output as bytes.

**Coverage: where other tools win.**

- **Environment.** pueue, task-spooler, nq and gpushift hand the submitter's environment to the
  job. jobd and HyperQueue do not; jobd's CLI has no flag for it, although its HTTP API takes an
  `env` map.
- **HyperQueue** covers most of what jobd does here: dependencies (through job files), arrays,
  time limits, a queue that survives a restart, and several workers. It is far faster. It has no
  notion of GPU memory (the operator declares a fixed number per worker, so it scores "partial"),
  no automatic retry, and its 0.27.0 server crashed during the dependency task (see the defect
  checks).
- **gpushift** placed every GPU job correctly by free memory, ran jobs on a joined second machine,
  kept its queue across a restart and handled dependencies. It has no arrays, time limits,
  automatic retry or MCP server; its agent integration is Claude Code hooks and slash commands.
  It places per GPU on one machine and can send jobs to joined machines; jobd places per host
  across the fleet.
- **pueue** splits an unescaped argv through `sh -c` unless given `--escape`. After a restart that
  interrupted a running task, its queue comes back paused until `pueue start`.

**Coverage: where jobd wins.** jobd was the only tool with automatic retry and an MCP server. It
was also the only one to pass every one of dependencies, arrays, time limits, persistence, VRAM
placement from live worker readings and multiple workers.

**Speed.** The numbers below are ranges over two full runs on the same host, a day apart; the
table holds the latest. task-spooler and nq are more than 100 times faster per job than jobd:
under 2 ms to submit, about 3.5 ms until the job has run, and 390 to 690 short jobs a second.
HyperQueue takes about 8 ms to submit and runs 60 to 85 short jobs a second. jobd is the slowest
per job:

- **Submit** takes 315 to 365 ms (median), of which 265 to 315 ms is the Python `job` CLI starting
  up. The command has run about 365 ms after submit starts, because the worker long-polls the
  broker and picks the job up as soon as it is queued.
- **One job a second.** One worker slot runs about 1 short job per second. When the slot is full,
  the worker re-checks on a fixed 1 s sleep (`src/jobd/worker/job_worker.py`, the capacity gate
  in the poll loop), so it waits up to a second after each job before claiming the next.

gpushift also runs about 1 job a second and takes about 0.8 s to start a job. pueue runs about 3
a second; its client takes about 0.2 s per call even for `--version`, and `pueue wait` returned
about 2.4 s after submit. At idle, jobd's broker and worker hold about 120 MiB, against 1 to
28 MiB for the others.

None of this matters much for jobs that run for minutes on a GPU, which is what jobd is for. It
matters for queuing thousands of short commands, where task-spooler, nq or HyperQueue are the
better tools.

## Limits

- One host, 4 CPUs, no GPU. GPU placement is checked against each tool's own simulation, not a
  card. Two "hosts" are two worker processes on loopback, not two machines.
- Speed numbers come from small samples (20 submits, 15 waits, 3 runs of 100 jobs) on a shared
  cloud container. Small differences mean nothing; the large ones are explained in the notes.
- The tasks are short (`true`, `touch`). A queue built for hour-long GPU jobs pays per-job costs
  that do not matter at that scale but dominate here.
- "no" means the tool has no way to do it from its CLI, not that it could never be scripted.
