"""What `resource_snapshot` reports in each heartbeat and /next-job poll, field by field.

The worker tests that reach `resource_snapshot` read the one field each is about
(`free_vram_gb`, the slot counts, the in-flight ids and pids), so the nightly
mutation run (#189) left 44 of its 110 mutants alive: 18 renamings of nine keys no
test reads (host, host_aliases, arch, os, gpu, mount_roots, version, free_ram_gb,
idle_cpus), 15 on the RAM figure (its scale, rounding, clamp and sign), 8 on the idle
CPU count and 3 on the rounding of free VRAM. Here every input is a scripted answer,
so each field is compared whole against a value that can only have come from the one
source it is named for; the real broker's models and the real psutil then check what
the scripts believe.
"""

from __future__ import annotations

import json
import socket
import sys
from types import SimpleNamespace

import psutil
import pytest

import jobd
import jobd.worker.job_worker as jw
from jobd.models import NextJobQuery, WorkerHeartbeat
from jobd.worker.capabilities import Capabilities

GIB = 1024**3


class _Rig:
    """Every input of `resource_snapshot` as a scripted answer, and what it was asked.

    Each figure differs from every other, so a value read from the wrong source cannot
    come out equal to the right one. The pure VRAM sums (`compute_owned_vram`,
    `compute_unregistered_vram`) are the real functions.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The host and the driver.
        self.available_bytes = 12_345_678_901  # 11.4978 GiB: 11.5 at two places
        self.loadavg = (2.5, 7.5, 6.5)  # the 1, 5 and 15 minute averages
        self.cpu_count: int | None = 8
        self.driver_free_gb = 20.0
        self.procs: list[tuple[int, int]] = [(202, 3 * 1024), (404, 2560)]  # (pid, MiB)
        # The worker's registries.
        self.ads: tuple[float, float, int] = (5.557, 1.234, 2)  # vram_gb, ram_gb, cpus
        self.caps = Capabilities(arch="arm64", os="linux", gpu=True, tags=["cuda", "cuda-8gb"])
        # The pids the worker tracks, and the pids it owns (those and the ones in its job scopes).
        self.caller_pids = {7, 8}
        self.owned_pids = {202, 303}
        self.asked_for_owned: object = "never asked"

        monkeypatch.setattr(
            jw,
            "psutil",
            SimpleNamespace(
                virtual_memory=lambda: SimpleNamespace(available=self.available_bytes),
                getloadavg=lambda: self.loadavg,
                cpu_count=lambda: self.cpu_count,
            ),
        )
        monkeypatch.setattr(jw, "nvidia_free_vram_gb", lambda: self.driver_free_gb)
        monkeypatch.setattr(jw, "gpu_sample", lambda **_: jw.GpuSample(True, tuple(self.procs)))
        monkeypatch.setattr(jw, "_allocations_total", lambda: self.ads)
        # No job holds any of its RAM ad yet.
        monkeypatch.setattr(jw, "_unheld_ram_gb", lambda: self.ads[1])
        monkeypatch.setattr(jw, "_effective_owned_pids", self._owned)
        monkeypatch.setattr(jw, "hostname", lambda: "rig-host")
        monkeypatch.setattr(jw, "_configured_aliases", lambda: ["any", "any-gpu", "rig-alias"])
        monkeypatch.setattr(jw, "_caps", lambda: self.caps)
        monkeypatch.setattr(jw, "_adopt_tags", lambda: ["adopt-v1"])
        monkeypatch.setattr(jw, "_detect_mount_roots", lambda: ["/mnt/rig", "/data/rig"])
        monkeypatch.setattr(jw, "_max_concurrent_jobs", lambda: 3)
        monkeypatch.setattr(jw, "_running_count", lambda: 2)
        monkeypatch.setattr(jw, "_in_flight_ids", lambda: [41, 42])
        monkeypatch.setattr(jw, "_in_flight_pid_map", lambda: {"41": [4100, 4101], "42": [4200]})
        monkeypatch.setattr(jw, "_jobd_version", "0.0.0-rig")

    def _owned(self, pids):
        self.asked_for_owned = pids
        return self.owned_pids

    def snapshot(self) -> dict:
        return jw.resource_snapshot(self.caller_pids)


def _reset_registries() -> None:
    with jw._in_flight_lock:
        jw._in_flight.clear()
    with jw._in_flight_pids_lock:
        jw._in_flight_pids.clear()


def test_every_field_is_the_answer_of_the_one_source_it_is_named_for(monkeypatch):
    rig = _Rig(monkeypatch)

    snap = rig.snapshot()

    assert snap == {
        "host": "rig-host",
        # 20.0 free on the card, less 5.557 of ads minus the 3.0 the owned pid already holds
        # (pid 202; pid 404 is not ours and holds 2.5): 17.443, at two places.
        "free_vram_gb": 17.44,
        "unregistered_vram_gb": 2.5,
        # 12_345_678_901 bytes is 11.4978 GiB, 11.5 at two places; less 1.234 of ads, 10.27.
        "free_ram_gb": 10.27,
        # 8 CPUs less a 1 minute load of 2.5 is 5.5, whole: 5; less the 2 CPUs of ads.
        "idle_cpus": 3,
        "host_aliases": ["any", "any-gpu", "rig-alias"],
        "arch": "arm64",
        "os": "linux",
        "gpu": True,
        "tags": ["cuda", "cuda-8gb", "adopt-v1"],
        "mount_roots": ["/mnt/rig", "/data/rig"],
        "max_concurrent": 3,
        "running": 2,
        "in_flight_job_ids": [41, 42],
        "in_flight_pids": {"41": [4100, 4101], "42": [4200]},
        "version": "0.0.0-rig",
    }
    # The wire takes `idle_cpus` as an int and the sizes as floats.
    assert {k: type(snap[k]).__name__ for k in ("free_vram_gb", "free_ram_gb", "idle_cpus")} == {
        "free_vram_gb": "float",
        "free_ram_gb": "float",
        "idle_cpus": "int",
    }
    # The walk for the pids the worker owns is asked about the pids the caller tracks. The VRAM
    # figures above were summed over the pids it answered with: pid 202 is not a tracked one.
    assert rig.asked_for_owned == {7, 8}


# (driver's free GB, GB the ads ask for, GB the owned pids already hold) -> reported free GB
_VRAM = {
    # Nothing held yet: the whole ad is reserved. 20.0 - 5.557 = 14.443, at two places.
    (20.0, 5.557, 0.0): 14.44,
    # 3.0 of the ad is allocated already and the driver's reading shows it: reserve the rest.
    (20.0, 5.557, 3.0): 17.44,
    # Fully allocated: nothing more to reserve, so the driver's reading stands.
    (8.0, 24.0, 24.0): 8.0,
    # Held beyond the ad: still nothing to reserve, not a negative reservation added back.
    (20.0, 5.0, 8.0): 20.0,
    # Ads beyond what is free: none free, not a negative size.
    (4.0, 24.0, 0.0): 0.0,
    # Under 1 GB free is reported as it is.
    (0.5, 0.0, 0.0): 0.5,
}


def test_free_vram_is_the_drivers_reading_less_the_unallocated_part_of_the_ads(monkeypatch):
    rig = _Rig(monkeypatch)
    reported = {}
    for driver_free_gb, ad_gb, held_gb in _VRAM:
        rig.driver_free_gb = driver_free_gb
        rig.ads = (ad_gb, 0.0, 0)
        rig.procs = [(202, int(held_gb * 1024))]
        reported[driver_free_gb, ad_gb, held_gb] = rig.snapshot()["free_vram_gb"]

    assert reported == _VRAM


# (bytes psutil says are available, GB of RAM the ads ask for) -> reported free GB
_RAM = {
    # 11.4978 GiB is 11.5 at two places, and 11.5 - 1.234 = 10.266 is 10.27 at two: the
    # reading is rounded, then the ads are taken off, then it is rounded again.
    (12_345_678_901, 1.234): 10.27,
    (12_345_678_901, 0.0): 11.5,
    # Ads beyond what is available: none free, not a negative size.
    (1 * GIB, 30.0): 0.0,
    # Under 1 GB free is reported as it is.
    (1 * GIB, 0.5): 0.5,
    (0, 0.0): 0.0,
}


def test_free_ram_is_what_is_available_in_gib_less_the_ads(monkeypatch):
    rig = _Rig(monkeypatch)
    reported = {}
    for available_bytes, ad_gb in _RAM:
        rig.available_bytes = available_bytes
        rig.ads = (0.0, ad_gb, 0)
        reported[available_bytes, ad_gb] = rig.snapshot()["free_ram_gb"]

    assert reported == _RAM


# (logical CPUs, the 1, 5 and 15 minute load averages, CPUs the ads ask for) -> idle CPUs
_CPUS = {
    # 8 - 2.5 is 5.5, whole CPUs: 5. Only the 1 minute average counts.
    (8, (2.5, 7.5, 6.5), 0): 5,
    # The ads take their CPUs off that.
    (8, (2.5, 7.5, 6.5), 2): 3,
    (8, (0.0, 3.0, 4.0), 0): 8,
    # A load of 7.9 on 8 CPUs leaves a tenth of one: none whole.
    (8, (7.9, 0.0, 0.0), 0): 0,
    # Load above the CPU count, and ads above what is idle: none idle, not a negative count.
    (4, (9.5, 0.1, 0.2), 0): 0,
    (8, (2.5, 7.5, 6.5), 7): 0,
    # psutil cannot say how many CPUs there are: none, whatever the load.
    (None, (0.0, 0.0, 0.0), 0): 0,
}


def test_idle_cpus_is_the_cpus_less_the_one_minute_load_less_the_ads(monkeypatch):
    rig = _Rig(monkeypatch)
    reported = {}
    for cpu_count, loadavg, ad_cpus in _CPUS:
        rig.cpu_count = cpu_count
        rig.loadavg = loadavg
        rig.ads = (0.0, 0.0, ad_cpus)
        reported[cpu_count, loadavg, ad_cpus] = rig.snapshot()["idle_cpus"]

    assert reported == _CPUS


def test_every_key_is_a_field_the_broker_reads_and_every_field_it_requires_is_sent(monkeypatch):
    sent = set(_Rig(monkeypatch).snapshot())

    # Pydantic drops a key it has no field for, so a misspelt one is a field that silently
    # keeps its default on the broker.
    assert sent - set(WorkerHeartbeat.model_fields) == set()
    # Positive control: a required field that is missing is a 422, and a worker that gets one
    # never registers; every one the two models require is sent.
    for model in (WorkerHeartbeat, NextJobQuery):
        required = {name for name, field in model.model_fields.items() if field.is_required()}
        assert required - sent == set(), model.__name__


def test_the_real_broker_stores_each_field_and_the_poll_claims_by_the_mount_roots(
    client, monkeypatch
):
    snap = _Rig(monkeypatch).snapshot()
    # Two jobs are queued before any worker is online: once one is, /submit refuses a cwd that is
    # under none of its mount roots. The older job is under no root the snapshot names.
    elsewhere = client.post("/submit", json={"project": "p", "cmd": ["true"], "cwd": "/tmp"})
    mounted = client.post("/submit", json={"project": "p", "cmd": ["true"], "cwd": "/mnt/rig/w"})
    assert (elsewhere.status_code, mounted.status_code) == (200, 200)

    heartbeat = client.post("/heartbeat", json=snap)
    assert heartbeat.status_code == 200, heartbeat.text
    (worker,) = client.get("/workers").json()

    # GET /workers has no field for the two in-flight reports; it has one for each other key.
    assert set(snap) - set(worker) == {"in_flight_job_ids", "in_flight_pids"}
    assert set(worker) - set(snap) == {"last_heartbeat", "state"}
    assert {k: v for k, v in worker.items() if k in snap} == {
        k: v for k, v in snap.items() if k in worker
    }
    assert worker["state"] == "online"

    # The poll is the snapshot less its aliases (main(), the loop that sends it). The broker
    # claims the job under a mount root the snapshot names and passes over the older one.
    poll = {k: v for k, v in snap.items() if k != "host_aliases"}
    claimed = client.post("/next-job", json=poll)
    assert claimed.status_code == 200, claimed.text
    assert claimed.json()["id"] == mounted.json()["id"]


class _RealPsutil:
    """The real psutil, noting what each of the three readings the snapshot takes returned."""

    def __init__(self) -> None:
        self.taken: dict[str, object] = {}

    def __getattr__(self, name):
        real = getattr(psutil, name)
        if name not in ("virtual_memory", "getloadavg", "cpu_count"):
            return real

        def read(*args, **kwargs):
            self.taken[name] = real(*args, **kwargs)
            return self.taken[name]

        return read


class _NoDriver:
    """A `pynvml` with no driver behind it, noting every NVML call made to it.

    Where the module is imported, in `job_worker` and in `capabilities` (whose detection probes
    NVML of its own accord, whatever `_NVML_OK` says), it keeps a real or a hung driver out of a
    test and shows the test never asked for one.
    """

    class NVMLError(Exception):
        pass

    def __init__(self) -> None:
        self.called: list[str] = []

    def __getattr__(self, name):
        if not name.startswith("nvml"):
            raise AttributeError(name)

        def call(*args, **kwargs):
            self.called.append(name)
            raise self.NVMLError(name)

        return call


def test_against_the_real_psutil_the_real_registries_and_the_real_models(monkeypatch):
    for name in (
        "JOBD_WORKER_HOST",
        "JOBD_WORKER_ALIASES",
        "JOBD_WORKER_MOUNT_ROOTS",
        "JOBD_WORKER_MAX_CONCURRENT_JOBS",
    ):
        monkeypatch.delenv(name, raising=False)
    # The driver is not asked, and the test shows it: this host may have none, or one that hangs.
    # `pynvml` is a recorder with no driver behind it wherever it is imported, the two NVML
    # readings are off, and `_caps()`, whose detection probes NVML on its own, answers from its cache.
    no_driver = _NoDriver()
    monkeypatch.setitem(sys.modules, "pynvml", no_driver)
    monkeypatch.setattr(jw, "pynvml", no_driver)
    monkeypatch.setattr(jw, "_NVML_OK", False)
    monkeypatch.setattr(
        jw, "_CAPS", Capabilities(arch="rig-arch", os="rig-os", gpu=False, tags=["rig-tag"])
    )
    # Positive control for the check at the end: a call that reaches the stand-in is noted, and fails.
    with pytest.raises(_NoDriver.NVMLError):
        no_driver.nvmlInit()
    assert no_driver.called == ["nvmlInit"]
    no_driver.called.clear()
    monkeypatch.setattr(jw._cgroup_walk, "resolve_user_scope_path", lambda _unit: None)
    meter = _RealPsutil()
    monkeypatch.setattr(jw, "psutil", meter)
    _reset_registries()
    try:
        idle = jw.resource_snapshot(set())
        memory = meter.taken["virtual_memory"]
        cpus, load1 = meter.taken["cpu_count"], meter.taken["getloadavg"][0]
        # GiB, not bytes or MiB: positive, and no more than the machine has.
        assert idle["free_ram_gb"] == round(memory.available / 2**30, 2)
        assert 0 < idle["free_ram_gb"] <= memory.total / 2**30
        assert idle["idle_cpus"] == max(0, int((cpus or 0) - load1))
        assert 0 <= idle["idle_cpus"] <= (cpus or 0)
        assert idle["host"] == socket.gethostname()
        assert idle["host_aliases"] == ["any"]
        assert idle["version"] == jobd.__version__
        assert (idle["max_concurrent"], idle["running"]) == (1, 0)
        assert (idle["in_flight_job_ids"], idle["in_flight_pids"]) == ([], {})
        assert (idle["arch"], idle["os"], idle["gpu"]) == ("rig-arch", "rig-os", False)
        assert idle["tags"] == ["rig-tag", *jw._adopt_tags()]
        assert idle["mount_roots"] == jw._detect_mount_roots()
        assert (idle["free_vram_gb"], idle["unregistered_vram_gb"]) == (0.0, 0.0)

        # The same host with a job in flight: its ads come off the readings of THAT call, and
        # the in-flight reports name it.
        jw._register_in_flight({"id": 77, "vram_gb": 0, "ram_gb": 4.0, "cpus": 3})
        jw._register_in_flight_pid(77, 424242)
        busy = jw.resource_snapshot(set())
        memory = meter.taken["virtual_memory"]
        cpus, load1 = meter.taken["cpu_count"], meter.taken["getloadavg"][0]
        assert busy["free_ram_gb"] == max(0.0, round(round(memory.available / 2**30, 2) - 4.0, 2))
        assert busy["idle_cpus"] == max(0, max(0, int((cpus or 0) - load1)) - 3)
        assert busy["running"] == 1
        assert busy["in_flight_job_ids"] == [77]
        assert busy["in_flight_pids"] == {"77": [424242]}

        # What goes on the wire: JSON that comes back equal, and models that take it.
        for snap in (idle, busy):
            assert json.loads(json.dumps(snap)) == snap
            assert WorkerHeartbeat(**snap).host == snap["host"]
            poll = {k: v for k, v in snap.items() if k != "host_aliases"}
            assert NextJobQuery(**poll).idle_cpus == snap["idle_cpus"]

        # Neither snapshot, nor anything it reached, asked the driver.
        assert no_driver.called == []
    finally:
        _reset_registries()
