"""Property-based checks of `jobd.config`'s main invariants.

The example tests pin chosen inputs; these generate them. Two of the
properties below would have found defects the deep review of this module
fixed by hand: the overlay loader raised OverflowError on `.inf` (property:
any YAML scalar priority loads in [0, 100] or is skipped), and a classifier
rule could load and then make `classify` raise (property: whatever rules load,
`classify` answers every command).
"""

from __future__ import annotations

import os

import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from jobd.classifier import classify
from jobd.config import (
    ProjectDefaults,
    ProjectEntry,
    _merge_defaults,
    _parse_roots,
    _path_is_within,
    canonical_project_name,
    load_classifier_rules,
    load_project_overrides,
    load_projects,
    project_from_cwd,
    project_key,
    resolve_effective_config,
    resolve_priority,
    resolve_project_defaults,
)
from jobd.models import JobSubmit

PROPS = settings(
    max_examples=int(os.environ.get("JOBD_CONFIG_PROP_EXAMPLES", "150")),
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

# Path segments: no `/`, no NUL, not `.` / `..` (which carry path meaning and
# are covered by their own example tests).
SEGMENT = st.text(
    alphabet=st.characters(blacklist_characters="/\x00", blacklist_categories=("Cs",)),
    min_size=1,
    max_size=8,
).filter(lambda s: s not in (".", ".."))
ABS_PATH = st.lists(SEGMENT, min_size=1, max_size=5).map(lambda parts: "/" + "/".join(parts))
NAME = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=12
).filter(lambda s: s != "_default")

# Any scalar YAML can carry. The non-finite floats are listed on their own:
# inside a dictionary, `st.floats()` drew no infinity in 150 examples, so the
# overlay property passed on the code it exists to catch.
YAML_SCALAR = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(10**20), max_value=10**20),
    st.floats(allow_nan=True, allow_infinity=True),
    st.sampled_from([float("inf"), float("-inf"), float("nan")]),
    st.text(max_size=10),
)


# --- project_key / canonical_project_name -------------------------------------


@PROPS
@given(NAME)
def test_project_key_is_idempotent_and_ignores_dash_versus_underscore(name):
    key = project_key(name)
    assert project_key(key) == key
    assert project_key(name.replace("_", "-")) == key
    assert project_key(name.replace("-", "_")) == key
    assert "-" not in key


@PROPS
@given(st.lists(NAME, max_size=6, unique=True), NAME)
def test_canonical_name_is_the_name_or_its_single_registered_fold(registered, name):
    projects = {r: ProjectEntry(priority=50) for r in registered}
    projects["_default"] = ProjectEntry(priority=40)
    got = canonical_project_name(projects, name)
    if name in projects:
        assert got == name  # an exact hit always wins
        return
    folds = [r for r in registered if project_key(r) == project_key(name)]
    assert got == (folds[0] if len(folds) == 1 else name)
    assert got != "_default"


# --- roots and cwd identity ---------------------------------------------------


@PROPS
@given(st.lists(ABS_PATH, min_size=1, max_size=4))
def test_parsed_roots_are_absolute_normal_and_a_fixed_point(raw):
    roots = _parse_roots(raw, "p")
    assert len(roots) == len(raw)
    for root in roots:
        assert root.startswith("/") and not root.startswith("//")
        assert root != "/"
        assert ".." not in root.split("/")
    assert _parse_roots(roots, "p") == roots
    # The trailing-slash and doubled-slash spellings name the same roots.
    assert _parse_roots([r + "/" for r in raw], "p") == roots
    assert _parse_roots(["/" + r for r in raw], "p") == roots


@PROPS
@given(ABS_PATH, st.lists(SEGMENT, max_size=3), SEGMENT)
def test_path_is_within_is_component_wise(root, below, suffix):
    child = "/".join([root, *below])
    assert _path_is_within(root, root)
    assert _path_is_within(child, root)
    # A sibling that merely shares a textual prefix is not inside.
    assert not _path_is_within(root + suffix, root)
    # `..` is collapsed before comparing: a step out of the root is judged
    # where it lands, exactly as the path spelled without it.
    landed = root.rsplit("/", 1)[0] + "/" + suffix
    assert _path_is_within(root + "/../" + suffix, root) is _path_is_within(landed, root)


@PROPS
@given(
    st.dictionaries(NAME, st.lists(ABS_PATH, max_size=3), max_size=4),
    ABS_PATH,
)
def test_project_from_cwd_returns_a_deepest_matching_root_or_nothing(table, cwd):
    projects = {name: ProjectEntry(priority=50, roots=roots) for name, roots in table.items()}
    hit = project_from_cwd(projects, cwd)
    claims = [
        (len(root.strip("/").split("/")), name, root)
        for name, roots in table.items()
        for root in roots
        if _path_is_within(cwd, root)
    ]
    if hit is None:
        if claims:  # nothing returned despite a claim: only when the deepest tie is ambiguous
            best = max(d for d, _, _ in claims)
            assert len({n for d, n, _ in claims if d == best}) > 1
        return
    name, root = hit
    assert root in table[name]
    assert _path_is_within(cwd, root)
    assert len(root.strip("/").split("/")) == max(d for d, _, _ in claims)


# --- priorities -----------------------------------------------------------------


@PROPS
@given(
    st.one_of(st.none(), st.integers(min_value=-1000, max_value=1000)),
    st.integers(min_value=-(2**63), max_value=2**63 - 1),
    NAME,
)
def test_resolved_priority_is_always_in_range(base, delta, name):
    projects = {} if base is None else {"_default": ProjectEntry(priority=base)}
    assert 0 <= resolve_priority(projects, name, delta) <= 100


@PROPS
@given(st.dictionaries(st.text(min_size=1, max_size=8), YAML_SCALAR, max_size=6))
def test_any_overlay_scalar_loads_in_range_or_is_skipped(tmp_path_factory, raw):
    path = tmp_path_factory.mktemp("ov") / "project-priorities.yaml"
    path.write_text(yaml.safe_dump({"priorities": raw}))
    got = load_project_overrides(path)
    assert set(got) <= {str(k) for k in raw}
    assert all(0 <= v <= 100 for v in got.values())


@PROPS
@given(st.dictionaries(NAME, st.integers(min_value=0, max_value=100), max_size=6))
def test_projects_yaml_round_trips_names_and_priorities(tmp_path_factory, table):
    path = tmp_path_factory.mktemp("pj") / "projects.yaml"
    path.write_text(yaml.safe_dump({"projects": {n: {"priority": p} for n, p in table.items()}}))
    got = load_projects(path)
    assert {n: e.priority for n, e in got.items() if n != "_default"} == table
    assert got["_default"].priority == 40


@PROPS
@given(st.dictionaries(st.one_of(NAME, YAML_SCALAR), YAML_SCALAR, max_size=4))
def test_projects_yaml_loads_or_refuses_with_a_value_error(tmp_path_factory, table):
    path = tmp_path_factory.mktemp("pj") / "projects.yaml"
    path.write_text(yaml.safe_dump({"projects": {k: {"priority": v} for k, v in table.items()}}))
    try:
        got = load_projects(path)
    except ValueError:
        return
    assert all(isinstance(name, str) for name in got)
    assert all(isinstance(e.priority, int) for e in got.values())


# --- defaults floor ---------------------------------------------------------------

DEFAULTS = st.builds(
    ProjectDefaults,
    max_wall_s=st.one_of(st.none(), st.integers(1, 10)),
    idle_timeout_s=st.one_of(st.none(), st.integers(1, 10)),
    checkpoint_grace_s=st.one_of(st.none(), st.integers(1, 10)),
    host_pin=st.one_of(st.none(), st.sampled_from(["a", "b", ""])),
    preemptible=st.one_of(st.none(), st.booleans()),
    priority=st.one_of(st.none(), st.integers(0, 100)),
    escalate_to_arc=st.one_of(st.none(), st.booleans()),
)


@PROPS
@given(DEFAULTS, DEFAULTS)
def test_merge_takes_every_set_field_from_over_and_the_rest_from_floor(floor, over):
    merged = _merge_defaults(floor, over)
    for f in vars(merged):
        o = getattr(over, f)
        assert getattr(merged, f) == (o if o is not None else getattr(floor, f))
    assert _merge_defaults(ProjectDefaults(), over) == over
    assert _merge_defaults(floor, ProjectDefaults()) == floor


@PROPS
@given(DEFAULTS, DEFAULTS, NAME)
def test_a_registered_project_never_loses_the_floor(floor, own, name):
    projects = {
        "_default": ProjectEntry(priority=40, defaults=floor),
        name: ProjectEntry(priority=60, defaults=own),
    }
    assert resolve_project_defaults(projects, name) == _merge_defaults(floor, own)
    assert resolve_project_defaults(projects, name + "\x00unregistered") == floor


@PROPS
@given(
    DEFAULTS,
    st.one_of(st.none(), st.integers(1, 100)),
    st.integers(-200, 200),
    st.booleans(),
)
def test_effective_config_sources_agree_with_their_values(defaults, cli_wall, delta, known):
    projects = {"_default": ProjectEntry(priority=40)}
    if known:
        projects["alpha"] = ProjectEntry(priority=55, defaults=defaults)
    req = JobSubmit(
        cmd=["true"], cwd="/nowhere", project="alpha", priority_delta=delta, max_wall_s=cli_wall
    )
    eff = resolve_effective_config(req, projects, None)
    assert 0 <= eff.priority.value <= 100
    assert (eff.priority.source == "global") is (not known)
    assert (eff.unknown_project_warning is None) is known
    if cli_wall is not None:
        assert (eff.max_wall_s.value, eff.max_wall_s.source) == (cli_wall, "cli")
    elif known and defaults.max_wall_s is not None:
        assert eff.max_wall_s.value == defaults.max_wall_s
        assert eff.max_wall_s.source == "project_default"
    else:
        assert (eff.max_wall_s.value, eff.max_wall_s.source) == (None, "global")
    for fr in (eff.idle_timeout_s, eff.checkpoint_grace_s):
        assert (fr.value is None) is (fr.source == "global")


# --- classifier -----------------------------------------------------------------

MATCH_ITEM = st.one_of(
    st.fixed_dictionaries({"command_regex": st.one_of(st.text(max_size=6), YAML_SCALAR)}),
    st.fixed_dictionaries({"command_contains": st.one_of(st.text(max_size=6), YAML_SCALAR)}),
    st.text(max_size=12),
)
RULE = st.fixed_dictionaries(
    {
        "id": st.one_of(st.text(max_size=6), st.none(), st.integers()),
        "suggest_profile": st.one_of(st.text(max_size=6), st.none(), st.integers()),
        "confidence": st.sampled_from(["high", "medium", "low", "huge", ""]),
        "match": st.lists(MATCH_ITEM, max_size=3),
    }
)


@PROPS
@given(st.lists(RULE, max_size=4), st.text(max_size=20))
def test_whatever_rules_load_classify_answers_every_command(tmp_path_factory, rules, cmd):
    path = tmp_path_factory.mktemp("cl") / "classifier.yaml"
    path.write_text(yaml.safe_dump({"rules": rules}))
    try:
        loaded = load_classifier_rules(path)
    except ValueError:
        return  # refused by name: the broker never runs these rules
    # Every loaded rule can be traced: a hit names a string rule id.
    assert all(isinstance(r.id, str) for r in loaded)
    result = classify(cmd, loaded)  # must not raise
    if result.heavy:
        assert isinstance(result.rule_id, str)
        assert result.rule_id in [r.id for r in loaded]
