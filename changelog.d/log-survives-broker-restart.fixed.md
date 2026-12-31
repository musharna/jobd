- **Lines a job prints while the broker is away are no longer lost.** The worker
  posted each piece of output once, so what was printed during a broker restart, a
  network break or a broker too slow to answer was missing from the job's log for
  good. The worker now holds it (up to 16 MiB per job) and sends it in order once
  the broker answers, before it reports the job as finished. Output that is lost
  anyway (more than that, or refused or not written by the broker) leaves a line in
  the log saying how much. A piece the broker wrote without answering in time can
  appear twice.
- **The MCP registry step of a release waits up to 45 minutes for PyPI, not 10.**
  v0.5.71 took longer than 10, and the step had to be run again by hand.
