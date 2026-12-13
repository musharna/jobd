"""`resolve_effective_config`: CLI > project_default > profile > global for
every source-tracked field, resolved once for both /submit and /resolve.

The nightly mutation run (#189) left this cascade's tiers read a field or two
at a time: no test put every field on one tier and compared the whole result,
none offered a profile whose values are not pins (`host_hint: any`,
`preemptible: false`), and none used a CLI priority delta of exactly 1. Each
case below compares the whole `EffectiveConfig`.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from jobd.config import EffectiveConfig, ProjectDefaults, ProjectEntry, resolve_effective_config
from jobd.models import FieldResolution, JobRequires, JobSubmit, ProfileSpec

_PROJECT_REQ = JobRequires(arch="x86_64")
_PROFILE_REQ = JobRequires(os="linux")
_CLI_REQ = JobRequires(gpu=True)


def _fr(value, source) -> FieldResolution:
    return FieldResolution(value=value, source=source)


def _req(project="alpha", cwd="/tmp", **kw) -> JobSubmit:
    return JobSubmit(cmd=["true"], cwd=cwd, project=project, **kw)


def _projects(**alpha_defaults) -> dict[str, ProjectEntry]:
    return {
        "_default": ProjectEntry(priority=30),
        "alpha": ProjectEntry(
            priority=60, defaults=ProjectDefaults(**alpha_defaults), roots=["/srv/alpha"]
        ),
    }


_ALL_PROJECT_DEFAULTS = dict(
    max_wall_s=3600,
    idle_timeout_s=600,
    checkpoint_grace_s=90,
    host_pin="proj-host",
    requires=_PROJECT_REQ,
    preemptible=False,  # set, and falsy: still beats the profile's True
    escalate_to_arc=True,
)
_PINNING_PROFILE = ProfileSpec(
    name="big", host_hint="prof-host", preemptible=True, requires=_PROFILE_REQ
)


def _all_global(project: str, warning: str | None) -> EffectiveConfig:
    return EffectiveConfig(
        priority=_fr(30, "global"),
        host_pin=_fr("any", "global"),
        max_wall_s=_fr(None, "global"),
        idle_timeout_s=_fr(None, "global"),
        checkpoint_grace_s=_fr(None, "global"),
        preemptible=_fr(False, "global"),
        requires=_fr(None, "global"),
        escalate_to_arc=_fr(False, "global"),
        unknown_project_warning=warning,
        project=project,
        project_label=project,
        matched_root=None,
    )


def test_an_unknown_project_with_nothing_set_is_global_throughout_and_warned():
    assert resolve_effective_config(_req("nobody"), _projects(), None) == _all_global(
        "nobody", "project 'nobody' has no entry in projects.yaml; using global defaults"
    )


def test_an_unknown_project_with_a_cli_delta_is_still_attributed_to_global():
    got = resolve_effective_config(_req("nobody", priority_delta=-5), _projects(), None)
    assert got == replace(
        _all_global(
            "nobody", "project 'nobody' has no entry in projects.yaml; using global defaults"
        ),
        priority=_fr(25, "global"),
    )


def test_with_no_default_row_an_unknown_project_is_not_warned():
    projects = {"alpha": ProjectEntry(priority=60)}
    got = resolve_effective_config(_req("nobody"), projects, None)
    assert got == replace(_all_global("nobody", None), priority=_fr(40, "global"))
    # Positive control: the same table still prices the project it has.
    assert resolve_effective_config(_req("alpha"), projects, None).priority == _fr(
        60, "project_default"
    )


def test_every_field_given_on_the_cli_wins_over_project_and_profile():
    req = _req(
        priority_delta=1,
        host_pin="cli-host",
        max_wall_s=100,
        idle_timeout_s=200,
        checkpoint_grace_s=30,
        preemptible=True,
        requires=_CLI_REQ,
    )
    got = resolve_effective_config(req, _projects(**_ALL_PROJECT_DEFAULTS), _PINNING_PROFILE)
    assert got == EffectiveConfig(
        priority=_fr(61, "cli"),
        host_pin=_fr("cli-host", "cli"),
        max_wall_s=_fr(100, "cli"),
        idle_timeout_s=_fr(200, "cli"),
        checkpoint_grace_s=_fr(30, "cli"),
        preemptible=_fr(True, "cli"),
        requires=_fr(_CLI_REQ, "cli"),
        escalate_to_arc=_fr(True, "project_default"),  # no CLI flag exists for it
        unknown_project_warning=None,
        project="alpha",
        project_label="alpha",
        matched_root=None,
    )


def test_a_cli_false_preemptible_wins_over_a_project_true():
    got = resolve_effective_config(
        _req(preemptible=False), _projects(preemptible=True), _PINNING_PROFILE
    )
    assert got.preemptible == _fr(False, "cli")


def test_every_project_default_wins_over_the_profile():
    got = resolve_effective_config(_req(), _projects(**_ALL_PROJECT_DEFAULTS), _PINNING_PROFILE)
    assert got == EffectiveConfig(
        priority=_fr(60, "project_default"),
        host_pin=_fr("proj-host", "project_default"),
        max_wall_s=_fr(3600, "project_default"),
        idle_timeout_s=_fr(600, "project_default"),
        checkpoint_grace_s=_fr(90, "project_default"),
        preemptible=_fr(False, "project_default"),
        requires=_fr(_PROJECT_REQ, "project_default"),
        escalate_to_arc=_fr(True, "project_default"),
        unknown_project_warning=None,
        project="alpha",
        project_label="alpha",
        matched_root=None,
    )


def test_a_pinning_profile_supplies_what_the_project_leaves_unset():
    got = resolve_effective_config(_req(), _projects(), _PINNING_PROFILE)
    assert got == EffectiveConfig(
        priority=_fr(60, "project_default"),
        host_pin=_fr("prof-host", "profile"),
        max_wall_s=_fr(None, "global"),  # no profile tier for the three timers
        idle_timeout_s=_fr(None, "global"),
        checkpoint_grace_s=_fr(None, "global"),
        preemptible=_fr(True, "profile"),
        requires=_fr(_PROFILE_REQ, "profile"),
        escalate_to_arc=_fr(False, "global"),
        unknown_project_warning=None,
        project="alpha",
        project_label="alpha",
        matched_root=None,
    )


@pytest.mark.parametrize(
    "profile",
    [
        None,
        ProfileSpec(name="plain"),  # host_hint "any", preemptible False, requires None
        ProfileSpec(name="empty-hint", host_hint=""),
    ],
)
def test_a_profile_that_pins_nothing_leaves_every_field_global(profile):
    got = resolve_effective_config(_req(), _projects(escalate_to_arc=False), profile)
    assert got == replace(_all_global("alpha", None), priority=_fr(60, "project_default"))


@pytest.mark.parametrize(("delta", "source"), [(0, "project_default"), (1, "cli"), (-1, "cli")])
def test_any_nonzero_delta_on_a_known_project_is_attributed_to_the_cli(delta, source):
    got = resolve_effective_config(_req(priority_delta=delta), _projects(), None)
    assert got.priority == _fr(60 + delta, source)


def test_a_registered_name_wins_over_a_cwd_inside_another_root():
    projects = _projects()
    projects["beta"] = ProjectEntry(priority=70)
    got = resolve_effective_config(_req("beta", cwd="/srv/alpha/x"), projects, None)
    assert (got.project, got.project_label, got.matched_root) == ("beta", "beta", None)
    assert got.priority == _fr(70, "project_default")


def test_a_folded_name_is_priced_and_recorded_under_the_registered_spelling():
    got = resolve_effective_config(_req("ALPHA"), _projects(max_wall_s=5), None)
    assert (got.project, got.project_label, got.matched_root) == ("alpha", "ALPHA", None)
    assert got.priority == _fr(60, "project_default")
    assert got.max_wall_s == _fr(5, "project_default")
    assert got.unknown_project_warning is None


def test_an_unregistered_name_takes_its_identity_and_defaults_from_cwd():
    got = resolve_effective_config(
        _req("sweep-7", cwd="/srv/alpha/runs", priority_delta=2),
        _projects(idle_timeout_s=45),
        None,
    )
    assert got == replace(
        _all_global("alpha", None),
        priority=_fr(62, "cli"),
        idle_timeout_s=_fr(45, "project_default"),
        project="alpha",
        project_label="sweep-7",
        matched_root="/srv/alpha",
    )
