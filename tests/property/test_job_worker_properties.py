"""Property-based tests for the main invariants of `jobd.worker.job_worker`.

Each property was seen to fail against a deliberately broken copy of the code
it covers (the mutation named in its docstring), so none passes vacuously.
Each also carries its positive control: the inputs it draws include the valid
case it must leave alone.
"""

from __future__ import annotations

import logging
import string

import httpx
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import jobd.worker.job_worker as jw
from jobd.matcher import _vram_request_gb
from jobd.models import JobRequires

PROPS = settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

# Tags that look like the tier ladder, and every way they can fail to be one.
_tier_tag = st.one_of(
    st.integers(min_value=-5, max_value=200).map(lambda n: f"cuda-{n}gb"),
    st.sampled_from(["cuda-gb", "cuda-8GB", "cuda-x8gb", "cuda- 8gb", "cuda-8_0gb", "cuda", "gpu"]),
    st.text(alphabet="cuda-gb0123456789x_ ", max_size=10),
)
_vram = st.one_of(
    st.just(0.0),
    st.floats(min_value=-100, max_value=200, allow_nan=False, allow_infinity=False),
)


@PROPS
@given(vram=_vram, needs=st.lists(_tier_tag, max_size=6), gpu=st.sampled_from([None, False, True]))
def test_the_worker_gate_resolves_vram_exactly_as_the_matcher_does(vram, needs, gpu):
    """The worker's admission gate and the broker's matcher must agree on what a
    job asks for, or the gate refuses a job the matcher placed (or starts one it
    would not have). Seen to fail with the worker's `n > tier_max` guard
    dropped (the last tier tag wins) and with its `gpu is True` floor dropped."""
    job = {"vram_gb": vram, "requires": {"needs": needs, "gpu": gpu}}
    want = _vram_request_gb(vram, JobRequires(needs=needs, gpu=gpu))
    assert jw.effective_vram_request_gb_from_job(job) == want
    # The bare job (no requires) is the matcher's `requires=None`.
    assert jw.effective_vram_request_gb_from_job({"vram_gb": vram}) == _vram_request_gb(vram, None)


class _Broker:
    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.attempts = 0

    def post(self, path, **kwargs):
        self.attempts += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return httpx.Response(outcome, request=httpx.Request("POST", "http://b" + path))


_failure = st.one_of(
    st.integers(min_value=500, max_value=599),
    st.sampled_from(
        [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("x")]
    ),
)
_answer = st.one_of(st.integers(min_value=200, max_value=299), st.integers(400, 499))


@PROPS
@given(failures=st.lists(_failure, max_size=12), final=_answer)
def test_the_terminal_report_is_retried_until_answered_on_the_backoff_ladder(failures, final):
    """k failures then an answer: k+1 attempts, sleeping 1/2/4/8 then the cap
    between them. Seen to fail with a 5xx taken as delivered (the pre-2026-12-02
    code)."""
    slept: list[float] = []
    broker = _Broker([*failures, final])
    jw._post_complete_with_retry(broker, 7, {"final_state": "completed"}, sleep=slept.append)
    assert broker.attempts == len(failures) + 1
    ladder = list(jw._COMPLETE_RETRY_BACKOFF_S)
    want = [
        ladder[i] if i < len(ladder) else jw._COMPLETE_RETRY_CAP_S for i in range(len(failures))
    ]
    assert slept == want


_LEVELS = [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL]
# Text a log line holds, with `\n` the only line break (the journal splits on it alone).
_line_text = st.text(
    alphabet=st.characters(blacklist_categories=("Cc", "Cs", "Zl", "Zp")), max_size=30
)


@PROPS
@given(level=st.sampled_from(_LEVELS), lines=st.lists(_line_text, min_size=1, max_size=4))
def test_every_journal_line_carries_its_records_priority(level, lines):
    """Under systemd every line of a record gets the record's `<N>` prefix, and
    removing the prefixes gives the plain rendering back (less a trailing
    newline); off systemd nothing is added. Seen to fail with the prefix put on
    the first line only."""
    msg = "\n".join(lines)
    record = logging.LogRecord("jobd.worker", level, __file__, 1, "%s", (msg,), None)
    plain = jw._JournalPriorityFormatter(journal=False).format(record)
    assert plain == f"[worker] {msg}"
    journal = jw._JournalPriorityFormatter(journal=True).format(record)
    prefix = f"<{jw._JournalPriorityFormatter._PRIORITY[level]}>"
    out_lines = journal.split("\n")
    assert all(line.startswith(prefix) for line in out_lines)
    # A trailing newline is dropped, which the journal does anyway: it ends the
    # record there.
    stripped = "\n".join(line[len(prefix) :] for line in out_lines)
    assert stripped.rstrip("\n") == plain.rstrip("\n")


_host = st.text(alphabet=string.ascii_letters + string.digits + ".-", min_size=1, max_size=20)


@PROPS
@given(
    host=_host,
    port=st.integers(1, 65535),
    slashes=st.integers(0, 3),
    pad=st.sampled_from(["", " ", "\t", "  \n"]),
    upper=st.booleans(),
)
def test_the_scope_namespace_names_the_broker_not_its_spelling(host, port, slashes, pad, upper):
    """Eight hex characters, the same however the URL is padded, slashed or
    cased, and different for a different broker. Seen to fail with the
    normalisation (`strip`/`rstrip("/")`/`lower`) dropped."""
    url = f"http://{host}:{port}"
    ns = jw.scope_namespace(url)
    assert len(ns) == 8
    assert set(ns) <= set("0123456789abcdef")
    spelled = pad + (url.upper() if upper else url) + "/" * slashes + pad
    assert jw.scope_namespace(spelled) == ns
    assert jw.scope_namespace(f"http://{host}:{port % 65535 + 1}") != ns


_procs = st.lists(st.tuples(st.integers(1, 60), st.integers(0, 100_000)), max_size=12)


@PROPS
@given(procs=_procs, owned=st.sets(st.integers(1, 60), max_size=20))
def test_owned_and_unregistered_vram_split_every_holding_between_them(procs, owned):
    """Every MiB NVML lists is this worker's or someone else's, never both or
    neither: the two figures add up to the total (to the 2-dp rounding each
    takes). Seen to fail with `not in` made `in` in compute_unregistered_vram."""
    total = sum(mib for _, mib in procs) / 1024.0
    mine = jw.compute_owned_vram(procs, owned)
    foreign = jw.compute_unregistered_vram(procs, owned)
    assert mine >= 0 and foreign >= 0
    assert abs((mine + foreign) - total) <= 0.01 + 1e-9
    # Positive control: nothing owned means everything is foreign.
    assert jw.compute_unregistered_vram(procs, set()) == round(total, 2)


@pytest.fixture
def clean_in_flight():
    with jw._in_flight_lock:
        saved = dict(jw._in_flight)
        jw._in_flight.clear()
    yield
    with jw._in_flight_lock:
        jw._in_flight.clear()
        jw._in_flight.update(saved)


_ad = st.fixed_dictionaries(
    {},
    optional={
        "vram_gb": st.one_of(st.none(), st.floats(0, 64, allow_nan=False)),
        "ram_gb": st.one_of(st.none(), st.floats(0, 256, allow_nan=False)),
        "cpus": st.one_of(st.none(), st.integers(0, 64)),
    },
)


@PROPS
@given(ads=st.dictionaries(st.integers(1, 10_000), _ad, max_size=8), drop=st.data())
def test_the_reserved_total_is_the_sum_of_what_is_in_flight(clean_in_flight, ads, drop):
    """Registering jobs adds their ads to the total, unregistering takes exactly
    theirs away, and the running count and id list follow. Seen to fail with
    `_unregister_in_flight` made a no-op."""
    with jw._in_flight_lock:
        jw._in_flight.clear()
    for job_id, ad in ads.items():
        jw._register_in_flight({"id": job_id, **ad})
    gone = drop.draw(
        st.sets(st.sampled_from(sorted(ads)), max_size=len(ads)) if ads else st.just(set())
    )
    for job_id in gone:
        jw._unregister_in_flight(job_id)
    left = {k: v for k, v in ads.items() if k not in gone}
    v, r, c = jw._allocations_total()
    assert v == pytest.approx(sum(jw.effective_vram_request_gb_from_job(a) for a in left.values()))
    assert r == pytest.approx(sum(float(a.get("ram_gb") or 0) for a in left.values()))
    assert c == sum(int(a.get("cpus") or 0) for a in left.values())
    assert jw._running_count() == len(left)
    assert jw._in_flight_ids() == sorted(left)


@PROPS
@given(
    argv=st.lists(
        st.text(alphabet=st.characters(blacklist_characters="#"), max_size=8), max_size=5
    ),
    spaces=st.integers(0, 3),
)
def test_the_concurrent_ok_marker_is_found_in_any_argv_shape(argv, spaces):
    """No `#` anywhere: never bypassed. The marker as its own arguments, or
    inside one with any spacing after the `#`: always bypassed. Seen to fail
    with the argv joined by "" instead of " " (`#`, `CONCURRENT_OK`, `AY` then
    reads as one word)."""
    assert jw.command_has_concurrent_ok(argv) is False
    assert jw.command_has_concurrent_ok([*argv, "#", "CONCURRENT_OK"]) is True
    assert jw.command_has_concurrent_ok([*argv, "x #" + " " * spaces + "CONCURRENT_OK"]) is True
    # A longer word is not the marker, but the argument boundary is a word boundary.
    assert jw.command_has_concurrent_ok([*argv, "#", "CONCURRENT_OKAY"]) is False
    assert jw.command_has_concurrent_ok([*argv, "#", "CONCURRENT_OK", "AY"]) is True


@PROPS
@given(samples=st.lists(st.lists(st.integers(0, 50_000), max_size=3), min_size=1, max_size=8))
def test_a_per_process_peak_is_the_largest_sample(samples):
    """Folding per-process samples, the peak is the largest per-sample sum of
    the job's own pids, labelled "process". Seen to fail with `mib > peak` made
    `mib < peak`."""
    job_id, pid = 9001, 424242
    jw._vram_peak_begin(job_id)
    try:
        for held in samples:
            # The job's pid, plus another process that is not the job's.
            procs = tuple((pid, mib) for mib in held) + ((1, 777),)
            jw._observe_vram_peaks(jw.GpuSample(True, procs), {str(job_id): [pid]}, [job_id])
        got = jw._vram_peak_end(job_id)
    finally:
        jw._vram_peak_end(job_id)
    peak = max(sum(held) for held in samples)
    assert got == {"peak_vram_gb": round(peak / 1024.0, 2), "peak_vram_method": "process"}


@PROPS
@given(name=st.text(alphabet=string.ascii_letters + string.digits + "_-.", min_size=1, max_size=12))
def test_a_bare_launcher_name_is_left_to_popen(tmp_path_factory, name):
    """Only a path (`/`, `./`, `../`) is checked here; a bare name is resolved
    on PATH by Popen. A path that is not there is named back. Seen to fail
    with the `startswith` gate dropped."""
    cwd = str(tmp_path_factory.getbasetemp())
    assume(not name.startswith("."))
    assert jw._missing_launcher_path([name], cwd) is None
    assert jw._missing_launcher_path([f"/nonexistent-jobd-dir/{name}"], cwd) == (
        f"/nonexistent-jobd-dir/{name}"
    )
