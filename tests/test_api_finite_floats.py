"""Every float the broker reads from a request is finite.

Strict JSON (tests/test_api_strict_json.py) keeps the tokens NaN and Infinity
out of a body, but pydantic also reads a float from a STRING, and takes "nan",
"inf", "-inf" and "Infinity" as the non-finite values they spell. So
`{"free_vram_gb": "nan"}` reached the database: a heartbeat answered 500 (the
NOT NULL column refuses NaN), and `/submit` with `"vram_gb": "inf"` inserted the
job and then answered 500, the response being unwritable JSON (found by
tests/property/test_entrypoint_fuzz.py). A float field the broker reads is
`Finite`, which refuses both spellings; the one exception is the worker's
completion report, whose handler drops a non-finite memory peak rather than
lose the job's outcome.
"""

from __future__ import annotations

import math
from typing import Annotated

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from jobd import models

SUBMIT = {"cmd": ["true"], "cwd": "/tmp", "project": "p"}
HEARTBEAT = {"host": "h1", "free_vram_gb": 8, "unregistered_vram_gb": 0, "free_ram_gb": 16,
             "idle_cpus": 4}  # fmt: skip
ADOPT = {"pid": 4242, "start_ticks": 1, "host": "h1", "project": "p", "cmd": ["x"],
         "cwd": "/tmp", "vram_gb": 1}  # fmt: skip
REFUSAL = {"required_gb": 4, "free_gb": 1, "foreign_vram_gb": 3}

SPELLINGS = ["nan", "NaN", "inf", "-inf", "Infinity", "-Infinity"]

CASES = [
    ("/submit", SUBMIT, "vram_gb"),
    ("/adopt", ADOPT, "vram_gb"),
    ("/heartbeat", HEARTBEAT, "free_vram_gb"),
    ("/heartbeat", HEARTBEAT, "unregistered_vram_gb"),
    ("/heartbeat", HEARTBEAT, "free_ram_gb"),
    ("/next-job", HEARTBEAT, "free_vram_gb"),
    ("/next-job", HEARTBEAT, "unregistered_vram_gb"),
    ("/next-job", HEARTBEAT, "free_ram_gb"),
    ("/next-job", HEARTBEAT, "wait_s"),
    ("/jobs/1/refuse-admission", REFUSAL, "required_gb"),
    ("/jobs/1/refuse-admission", REFUSAL, "free_gb"),
    ("/jobs/1/refuse-admission", REFUSAL, "foreign_vram_gb"),
]


@pytest.mark.parametrize("spelling", SPELLINGS)
@pytest.mark.parametrize(("path", "body", "field"), CASES)
def test_a_non_finite_float_spelled_as_a_string_is_refused(client, path, body, field, spelling):
    r = client.post(path, json={**body, field: spelling})
    assert r.status_code == 422, r.text
    [err] = r.json()["detail"]
    assert err["loc"] == ["body", field], err
    assert err["type"] == "finite_number", err
    assert client.get("/jobs").json() == []
    assert client.get("/workers").json() == []


def test_finite_floats_in_strings_and_numbers_still_work(client):
    r = client.post("/heartbeat", json={**HEARTBEAT, "free_vram_gb": "7.5"})
    assert r.status_code == 200, r.text
    [w] = client.get("/workers").json()
    assert w["free_vram_gb"] == 7.5
    r = client.post("/submit", json={**SUBMIT, "vram_gb": "2.5"})
    assert r.status_code == 200, r.text
    assert client.get(f"/jobs/{r.json()['id']}").json()["vram_gb"] == 2.5
    r = client.post("/next-job", json={**HEARTBEAT, "free_vram_gb": 1e300, "wait_s": 0})
    assert r.status_code == 200, r.text


def _reload_profile(client, path, body: str) -> None:
    """Load `odd: {body}` from the real profiles.yaml, which accepts .inf and .nan."""
    path.write_text(f"profiles:\n  odd: {{{body}}}\n")
    r = client.post("/reload")
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("extra", [{}, {"count": 2}, {"dry_run": True}])
@pytest.mark.parametrize("field", ["vram_gb", "ram_gb"])
@pytest.mark.parametrize("bad", [".inf", "-.inf", ".nan"])
def test_a_profile_with_a_non_finite_float_is_refused_by_name_before_the_insert(
    client, sample_profiles_yaml, bad, field, extra
):
    """profiles.yaml `.inf` / `.nan` loads, so a job's floats can come from a
    source `Finite` never reads: an infinity was committed behind a 500."""
    _reload_profile(client, sample_profiles_yaml, f"{field}: {bad}")
    r = client.post("/submit", json={**SUBMIT, "profile": "odd", **extra})
    assert (r.status_code, r.json()) == (
        400,
        {
            "detail": f"profile 'odd' sets {field}: {bad.replace('.', '')}, which must be a finite number; "
            "correct it in the broker's profiles.yaml"
        },
    )
    assert client.get("/jobs").json() == []
    # Positive control: the same profile with a number is applied.
    _reload_profile(client, sample_profiles_yaml, f"{field}: 1.5")
    r = client.post("/submit", json={**SUBMIT, "profile": "odd"})
    assert r.status_code == 200, r.text
    assert r.json()[field] == 1.5


def test_a_request_vram_replaces_the_profiles_non_finite_one(client, sample_profiles_yaml):
    """The refusal reads the value the job gets, not every line of the profile."""
    _reload_profile(client, sample_profiles_yaml, "vram_gb: .inf")
    r = client.post("/submit", json={**SUBMIT, "profile": "odd", "vram_gb": 2})
    assert (r.status_code, r.json()["vram_gb"]) == (200, 2.0), r.text


def _request_models(app) -> dict[str, type[BaseModel]]:
    """The jobd.models classes the broker reads request bodies into, nested ones included."""
    schema = app.openapi()
    bodies = [op["requestBody"] for ops in schema["paths"].values() for op in ops.values()
              if "requestBody" in op]  # fmt: skip

    def refs(node) -> list[str]:
        return [part.split("'")[0] for part in str(node).split("#/components/schemas/")[1:]]

    todo = [name for body in bodies for name in refs(body)]
    found: dict[str, type[BaseModel]] = {}
    while todo:
        name = todo.pop()
        if name in found:
            continue
        found[name] = getattr(models, name)
        todo += refs(schema["components"]["schemas"][name])
    return found


def test_every_float_a_request_body_reads_is_finite(app):
    found = _request_models(app)
    assert {"JobSubmit", "JobAdopt", "WorkerHeartbeat", "NextJobQuery"} <= set(found)
    floats = []
    for name, model in found.items():
        for field_name, info in model.model_fields.items():
            annotation = info.annotation
            if info.metadata:
                annotation = Annotated[annotation, *info.metadata]
            adapter = TypeAdapter(annotation)
            try:
                accepts_a_float = adapter.validate_python(1.5) == 1.5
            except ValidationError:
                continue
            if not accepts_a_float:
                continue
            floats.append(f"{name}.{field_name}")
            if f"{name}.{field_name}" in (
                "CompletePayload.peak_vram_gb",
                "CompletePayload.peak_ram_gb",
            ):
                # The handler drops a non-finite peak (jobd.broker.vram_peaks, ram_peaks):
                # refusing the report would lose the job's outcome.
                assert math.isnan(adapter.validate_python("nan"))
                continue
            for spelling in ("nan", "inf", "-inf"):
                with pytest.raises(ValidationError, match="finite"):
                    adapter.validate_python(spelling)
    assert len(floats) >= 12, floats
