"""`_merge_defaults`, `resolve_project_defaults`, `apply_project_overrides`,
`resolve_profile`: the `_default` floor, the runtime priority overlay, and the
profile lookup.

The nightly mutation run (#189) left the floor's edge cases unobserved: a table
with no `_default`, an unknown project when the floor HAS defaults, and the
`_default` row asked about itself. Each case compares the whole
`ProjectDefaults`, so a field taken from the wrong side shows.
"""

from __future__ import annotations

from jobd.config import (
    ProjectDefaults,
    ProjectEntry,
    _merge_defaults,
    apply_project_overrides,
    resolve_profile,
    resolve_project_defaults,
)
from jobd.models import JobRequires, ProfileSpec

_FLOOR = ProjectDefaults(
    max_wall_s=3600,
    idle_timeout_s=600,
    checkpoint_grace_s=30,
    host_pin="floor-host",
    requires=JobRequires(arch="x86_64"),
    preemptible=True,
    priority=10,
    escalate_to_arc=True,
)


def test_merge_takes_every_set_field_from_over_and_the_rest_from_floor():
    over = ProjectDefaults(max_wall_s=7200, host_pin="own-host", preemptible=False)
    assert _merge_defaults(_FLOOR, over) == ProjectDefaults(
        max_wall_s=7200,
        idle_timeout_s=600,
        checkpoint_grace_s=30,
        host_pin="own-host",
        requires=JobRequires(arch="x86_64"),
        preemptible=False,  # a set False wins over the floor's True
        priority=10,
        escalate_to_arc=True,
    )


def test_merge_of_an_empty_over_is_the_floor_and_of_an_empty_floor_is_over():
    over = ProjectDefaults(idle_timeout_s=5, escalate_to_arc=False)
    assert _merge_defaults(_FLOOR, ProjectDefaults()) == _FLOOR
    assert _merge_defaults(ProjectDefaults(), over) == over


def _table() -> dict[str, ProjectEntry]:
    return {
        "_default": ProjectEntry(priority=40, defaults=_FLOOR),
        "alpha": ProjectEntry(priority=60, defaults=ProjectDefaults(max_wall_s=99)),
    }


def test_a_registered_project_gets_its_own_fields_over_the_floor():
    assert resolve_project_defaults(_table(), "alpha") == ProjectDefaults(
        max_wall_s=99,
        idle_timeout_s=600,
        checkpoint_grace_s=30,
        host_pin="floor-host",
        requires=JobRequires(arch="x86_64"),
        preemptible=True,
        priority=10,
        escalate_to_arc=True,
    )


def test_an_unknown_project_gets_the_floor():
    assert resolve_project_defaults(_table(), "nobody") == _FLOOR


def test_the_default_row_asked_about_itself_is_its_own_defaults():
    assert resolve_project_defaults(_table(), "_default") == _FLOOR


def test_with_no_default_row_a_project_keeps_its_own_and_an_unknown_gets_none():
    own = ProjectDefaults(max_wall_s=99)
    projects = {"alpha": ProjectEntry(priority=60, defaults=own)}
    assert resolve_project_defaults(projects, "alpha") == own
    assert resolve_project_defaults(projects, "nobody") == ProjectDefaults()


def test_overrides_reprice_a_known_project_and_mint_an_unknown_one():
    alpha_defaults = ProjectDefaults(max_wall_s=99)
    projects = {
        "_default": ProjectEntry(priority=40),
        "alpha": ProjectEntry(priority=60, defaults=alpha_defaults, roots=["/a"]),
    }
    out = apply_project_overrides(projects, {"alpha": 75, "fresh": 15})
    assert out is projects
    assert out == {
        "_default": ProjectEntry(priority=40),
        # Only the priority changes: defaults and roots are git-owned.
        "alpha": ProjectEntry(priority=75, defaults=alpha_defaults, roots=["/a"]),
        "fresh": ProjectEntry(priority=15),
    }


def test_no_overrides_leave_the_table_as_it_was():
    projects = {"alpha": ProjectEntry(priority=60)}
    assert apply_project_overrides(projects, {}) == {"alpha": ProjectEntry(priority=60)}


def test_resolve_profile_finds_by_name_and_misses_with_none():
    small = ProfileSpec(name="small")
    profiles = {"small": small}
    assert resolve_profile(profiles, "small") is small
    assert resolve_profile(profiles, "large") is None
