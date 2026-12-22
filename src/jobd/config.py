"""YAML config loaders for projects, profiles, classifier rules."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path, PurePosixPath
from typing import Literal

import yaml

from jobd.models import (
    FieldResolution,
    JobRequires,
    JobSubmit,
    ProfileSpec,
    ResolutionSource,
)

log = logging.getLogger("jobd.config")


@dataclass
class ClassifierRule:
    id: str
    match_regexes: list[str]
    match_contains: list[str]
    suggest_profile: str
    confidence: Literal["high", "medium", "low"]
    host_aware: bool = False


@dataclass
class ProjectDefaults:
    """Per-project default values for fields that would otherwise be CLI flags
    or fall through to global broker constants.

    EVERY field uses ``None`` as its "unset" sentinel — including the bools.
    That is load-bearing: `_default.defaults` is a fleet-wide FLOOR merged under
    every project (see `resolve_project_defaults`), and a merge can only tell
    "the project said nothing" from "the project said false" if unset is None.
    `escalate_to_arc: bool = False` would have made those two indistinguishable,
    so a project could never opt out of a floor that set it.
    """

    max_wall_s: int | None = None
    idle_timeout_s: int | None = None
    checkpoint_grace_s: int | None = None
    host_pin: str | None = None  # None means "do not override"
    requires: JobRequires | None = None
    preemptible: bool | None = None  # None means "do not override"
    priority: int | None = None
    escalate_to_arc: bool | None = None


@dataclass
class ProjectEntry:
    """One row of projects.yaml: a base priority, optional defaults, optional roots."""

    priority: int
    defaults: ProjectDefaults = field(default_factory=ProjectDefaults)
    # Absolute directories this project owns. A submit whose typed name matches
    # no registered project takes its identity from the deepest root containing
    # its cwd. Top level rather than inside `defaults:` because a root is not a
    # per-job field default — it is how the project is IDENTIFIED.
    roots: list[str] = field(default_factory=list)


# Keys recognized inside `defaults:` — anything else is silently dropped so
# new fields added later don't break old loaders.
_DEFAULTS_KEYS = {
    "max_wall_s",
    "idle_timeout_s",
    "checkpoint_grace_s",
    "host_pin",
    "requires",
    "preemptible",
    "priority",
    "escalate_to_arc",
}

# Bounds mirror JobSubmit (models.py) — YAML values bypass Pydantic, and an
# unvalidated value splits broker/worker semantics (audit 2026-07-15 F3):
# `max_wall_s: 0` reads as "unset" to the worker (`or`-falsy) but "enforce" to
# the sweeper (`is not None`), which then orphans a healthy job as
# wall_clock_exceeded; a STRING value TypeErrors the whole sweep pass every
# 30s. Out-of-bounds/mistyped values are dropped loudly, which also means a
# `0` cannot opt a project out of a _default floor — matching the floor's
# existing "None means unset, and unset gets the floor" contract.
_DEFAULTS_BOUNDS: dict[str, tuple[int, int]] = {
    "max_wall_s": (1, 7 * 24 * 3600),
    "idle_timeout_s": (1, 24 * 3600),
    "checkpoint_grace_s": (1, 300),
    "priority": (0, 100),
}
_DEFAULTS_TYPES: dict[str, type] = {
    "host_pin": str,
    "preemptible": bool,
    "escalate_to_arc": bool,
}


def _parse_defaults(raw: dict | None) -> ProjectDefaults:
    if not isinstance(raw, dict):
        return ProjectDefaults()
    kwargs: dict = {}
    for k in _DEFAULTS_KEYS:
        if k not in raw:
            continue
        v = raw[k]
        if k == "requires":
            if v is None:
                kwargs["requires"] = None
            elif isinstance(v, dict):
                kwargs["requires"] = JobRequires(**v)
            else:
                # Dropped like any other mistyped default, and as loudly: a
                # `requires: [cuda]` that vanished without a word sent GPU
                # work to any host.
                log.warning("projects.yaml defaults.requires=%r is not a mapping — ignoring it", v)
        elif v is not None and k in _DEFAULTS_BOUNDS:
            lo, hi = _DEFAULTS_BOUNDS[k]
            if not isinstance(v, int) or isinstance(v, bool) or not (lo <= v <= hi):
                log.warning(
                    "projects.yaml defaults.%s=%r is not an int in [%d, %d] — ignoring it",
                    k,
                    v,
                    lo,
                    hi,
                )
                continue
            kwargs[k] = v
        elif v is not None and k in _DEFAULTS_TYPES and not isinstance(v, _DEFAULTS_TYPES[k]):
            log.warning(
                "projects.yaml defaults.%s=%r is not a %s — ignoring it",
                k,
                v,
                _DEFAULTS_TYPES[k].__name__,
            )
        else:
            kwargs[k] = v
    return ProjectDefaults(**kwargs)


def _parse_roots(raw: object, project_name: str) -> list[str]:
    """Validate and normalize a project's `roots:` list.

    Raises rather than dropping. `_parse_defaults` silently ignores what it does
    not recognize, which is right for forward-compatible per-job defaults: an
    old broker meeting a new key should keep running. A root is different — it
    is the identity mechanism itself, so a dropped one does not degrade the
    feature, it removes it, and does so invisibly on exactly the machine whose
    config is wrong.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(
            f"projects.yaml {project_name!r}: roots must be a list of absolute paths, "
            f"got {type(raw).__name__}"
        )
    out: list[str] = []
    for r in raw:
        if not isinstance(r, str) or not r.startswith("/"):
            raise ValueError(
                f"projects.yaml {project_name!r}: roots entry {r!r} is not an absolute path"
            )
        # POSIX lets `//x` differ from `/x` and both PurePosixPath and
        # normpath preserve exactly two leading slashes, so `//home/x` was a
        # valid root that could never match a cwd of `/home/x/...`. On Linux
        # they are the same directory; spell the root that way.
        norm = "/" + str(PurePosixPath(r)).lstrip("/")
        if ".." in PurePosixPath(norm).parts:
            # A root is a stable identity boundary, so a `..` in it is a config
            # error, not a path to interpret. Collapsing it silently would
            # accept two spellings of the same boundary and make `matched_root`
            # -- the field an operator reads to learn WHY a job got a priority
            # -- report a directory that is not the one that matched.
            raise ValueError(
                f"projects.yaml {project_name!r}: roots entry {r!r} contains '..'; "
                f"write the directory it denotes"
            )
        if norm == "/":
            # A root of "/" contains every cwd, so this one project would claim
            # every otherwise-unidentified job on the fleet -- including /tmp
            # scratch runs. Always a mistake, and a silent one: it produces a
            # confidently wrong identity rather than no identity.
            raise ValueError(
                f"projects.yaml {project_name!r}: roots entry '/' would match every job"
            )
        out.append(norm)
    return out


def _shaped(value: object, kind: type[dict] | type[list], what: str):
    """`value` as a `kind`, where null is an empty one; any other non-`kind` is
    refused with a ValueError naming `what`. See `_section` for why only null."""
    if value is None:
        return kind()
    if not isinstance(value, kind):
        expected = "mapping" if kind is dict else "list"
        raise ValueError(f"{what} must be a {expected}, got {type(value).__name__}")
    return value


def _section(data: dict, key: str, kind: type[dict] | type[list], where: str):
    """`data[key]` as a `kind`, where absent or null is an empty one.

    Null matters: `projects:` with every entry commented out is the YAML
    `{"projects": None}`, and a `.get(key, {})` default applies only to an
    ABSENT key, so that file crashed the broker at boot. Nothing else is
    coalesced: `x or {}` would also read a typo such as `rules: no` (False) as
    "no rules" and boot without them, so any other non-`kind` value is refused.
    """
    return _shaped(data.get(key), kind, f"{where}: `{key}:`")


def _document(text: str, where: str) -> dict:
    """The YAML document `text` as a mapping, where an empty one is `{}`.

    Every config file is a mapping at the top level. The loaders read it with
    `yaml.safe_load(text) or {}` and then called `.get` on it, so a document
    that parses to a truthy non-mapping (`1`, `true`, `[a]`) raised
    AttributeError, and a falsy one (`0`, `false`, `[]`) loaded as an empty
    file (#212). The top level now follows `_section`'s rule: an empty
    document or one of only comments (null) is empty; anything else that is
    not a mapping is refused as a ValueError naming the file and the type.
    """
    return _shaped(yaml.safe_load(text), dict, f"{where}: the top level")


def _read_config(path: Path | str) -> str:
    """The text of config file `path`, decoded as UTF-8.

    YAML is UTF-8 by spec, and every shipped config file has non-ASCII
    comments. A bare `read_text()` decodes with the locale's encoding, so
    under `LANG=C` (a systemd unit, a minimal container) the same file that
    loads everywhere else raised UnicodeDecodeError and stopped the broker.
    """
    return Path(path).read_text(encoding="utf-8")


# Every way `_read_config` can fail to produce text: the file cannot be opened
# or read (OSError), or its bytes are not UTF-8 (UnicodeDecodeError, which is
# a ValueError, not an OSError). A loader whose contract is "an unreadable file
# must not stop the broker" catches both, or a legacy-encoded file, which a
# locale-encoded read used to accept, stops the broker at boot and on reload.
_UNREADABLE = (OSError, UnicodeDecodeError)


def _priority(value: object, where: str) -> int:
    """A project's top-level `priority:` as an int, as `int()` reads it.

    `int()` refuses a null, a list or a mapping with TypeError and `.inf` with
    OverflowError, which escaped the loader naming neither file nor project
    (and contradicted its "wrong shape is a ValueError"). Every value `int()`
    accepted before is still accepted unchanged, but a fraction `int()`
    truncates (`priority: 7.9` runs at 7) is no longer truncated silently: it
    is logged naming the value it was read as.
    """
    try:
        priority = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{where}: priority {value!r} is not an integer") from None
    if isinstance(value, float) and priority != value:
        log.warning("%s: priority %r is not a whole number — using %d", where, value, priority)
    return priority


def load_projects(path: Path | str) -> dict[str, ProjectEntry]:
    """Load projects.yaml into {name: ProjectEntry}.

    Missing file: log + return a single `_default` entry so the broker can
    still start. Malformed YAML propagates as `yaml.YAMLError`; a document or
    section of the wrong shape is a ValueError. An entry's priority is its
    top-level `priority`, else its `defaults.priority`; an entry with neither
    is not a project and is skipped.
    """
    import logging

    log = logging.getLogger("jobd.config")
    try:
        text = _read_config(path)
    except FileNotFoundError:
        log.info("no projects.yaml found at %s; using global defaults", path)
        return {"_default": ProjectEntry(priority=40)}

    data = _document(text, Path(path).name)
    projects = _section(data, "projects", dict, Path(path).name)
    out: dict[str, ProjectEntry] = {}
    for name, cfg in projects.items():
        if not isinstance(cfg, dict):
            continue
        raw_defaults = cfg.get("defaults")
        # docs/projects-yaml.md §9: the top-level `priority` is canonical and
        # `defaults.priority` applies when it is absent, checked (and refused
        # with a warning) exactly as it is inside `defaults:`. Only an entry
        # with neither is not a project.
        stand_in: int | None = None
        if "priority" not in cfg and isinstance(raw_defaults, dict) and "priority" in raw_defaults:
            stand_in = _parse_defaults({"priority": raw_defaults["priority"]}).priority
        if "priority" not in cfg and stand_in is None:
            if "roots" in cfg:
                # An entry without `priority` is skipped as not-a-project. That
                # skip used to run BEFORE the roots validation, so a project
                # declared as `name: {roots: [...]}` vanished with no log line
                # -- the invisible removal `_parse_roots` exists to prevent
                # (audit 2026-09-02 C-2).
                raise ValueError(
                    f"projects.yaml {name!r}: declares roots but no priority; "
                    f"a project with roots must be a full entry"
                )
            continue
        if not isinstance(name, str):
            # YAML reads an unquoted `2024:` or `null:` as an int or None, and
            # every consumer of the table folds names with `.casefold()`, so
            # such an entry loaded here and then stopped the broker with an
            # AttributeError naming neither file nor key. A submit's project is
            # always a string, so the entry could never have matched anyway.
            raise ValueError(
                f"{Path(path).name}: project name {name!r} is not a string "
                f"({type(name).__name__}); quote it"
            )
        defaults = _parse_defaults(raw_defaults)
        roots = _parse_roots(cfg.get("roots"), name)
        if name == "_default" and roots:
            # `project_from_cwd` skips `_default` on purpose; accepting roots
            # here would validate them and then never consult them.
            raise ValueError(
                "projects.yaml '_default': may not declare roots; it is the fallback "
                "priority row, not a project"
            )
        if stand_in is None:
            priority = _priority(cfg["priority"], f"{Path(path).name} {name!r}")
        else:
            priority = stand_in
        out[name] = ProjectEntry(priority=priority, defaults=defaults, roots=roots)
    if "_default" not in out:
        out["_default"] = ProjectEntry(priority=40)
    return out


# --- runtime priority overrides -------------------------------------------
#
# audit 2026-07-12: `job projects set` / `job projects nudge` used to rewrite
# config/projects.yaml in place. That file is git-owned AND bind-mounted `:ro`
# into the broker container, so every mutation raised OSError → HTTP 500: a
# documented feature was dead in production. Splitting ownership fixes the
# cause rather than widening the mount:
#
#   config/projects.yaml  — STATIC, git-owned, read-only. Declares projects,
#                           their baseline priority, and their `defaults:`.
#   <state>/project-priorities.yaml — MUTABLE runtime state, written by the
#                           broker, living next to the DB (writable, backed up
#                           with it, and never in git's way on a redeploy).
#
# The overlay stores ONLY priorities that differ from the git baseline, so a
# later config-as-code priority change still takes effect for any project that
# was never nudged. And because the endpoints only ever mutate `priority`, the
# `defaults:` blocks stay entirely git-owned — which makes the old
# "one nudge silently erases defaults" round-trip bug structurally impossible.


def load_project_overrides(path: Path | str) -> dict[str, int]:
    """Load the runtime priority-override overlay: {project_name: priority}.

    Missing/empty/malformed file → {} (the overlay is optional state, and
    a broker must always start from its git baseline alone). Malformed covers
    every way the file can fail to become a mapping: bytes that are not UTF-8
    (UnicodeDecodeError), YAML that does not parse (yaml.YAMLError: a write
    cut short, a hand edit), or a document of the wrong shape (ValueError).
    Each is logged naming the file.
    """
    import logging

    log = logging.getLogger("jobd.config")
    try:
        text = _read_config(path)
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError as e:
        log.warning("project-priorities overlay at %s ignored: %s", path, e)
        return {}

    try:
        data = _document(text, Path(path).name)
    except (ValueError, yaml.YAMLError) as e:
        log.warning("project-priorities overlay at %s ignored: %s", path, e)
        return {}
    raw = data.get("priorities", {})
    if not isinstance(raw, dict):
        log.warning("project-priorities overlay at %s has no `priorities:` map; ignoring", path)
        return {}
    out: dict[str, int] = {}
    for name, priority in raw.items():
        try:
            out[str(name)] = max(0, min(100, int(priority)))
        # OverflowError: `int(.inf)`. Without it one hand-edited `.inf` escaped
        # this per-entry skip and the broker could neither boot nor reload.
        except (TypeError, ValueError, OverflowError):
            log.warning("ignoring non-int priority override for %r in %s", name, path)
    return out


def apply_project_overrides(
    projects: dict[str, ProjectEntry], overrides: dict[str, int]
) -> dict[str, ProjectEntry]:
    """Overlay runtime priority overrides onto the git-baseline projects.

    A project present only in the overlay (created at runtime via
    `job projects set <new-name>`) is materialized with that priority. Mutates
    and returns `projects`.
    """
    for name, priority in overrides.items():
        existing = projects.get(name)
        if existing is None:
            projects[name] = ProjectEntry(priority=priority)
        else:
            existing.priority = priority
    return projects


def load_local_projects(path: Path | str) -> dict[str, ProjectEntry]:
    """Optional, gitignored `projects.local.yaml` beside `projects.yaml`.

    The tracked `projects.yaml` is public: it ships in the repo and in the
    image. A project's `roots:` are real directories on the operator's
    machines, and the names themselves can be private, so both belong in a
    file git never sees. Every entry declared here REPLACES the same-named
    baseline entry wholesale (priority, defaults, roots) or adds a new one;
    undeclared names are untouched, and `_default` is only affected if the
    file declares it explicitly (`load_projects` would otherwise mint one).

    Missing file: {} — the baseline stands alone, exactly as before this
    overlay existed.
    """
    p = Path(path)
    if not p.exists():
        return {}
    declared = set(_section(_document(_read_config(p), p.name), "projects", dict, p.name))
    entries = {name: e for name, e in load_projects(p).items() if name in declared}
    if entries:
        log.info("projects.local.yaml at %s overlays %s", p, ", ".join(sorted(entries)))
    return entries


def load_effective_projects(
    projects_path: Path | str, overrides_path: Path | str
) -> tuple[dict[str, ProjectEntry], dict[str, int]]:
    """Load the git baseline, overlay runtime priority overrides, and return
    (effective_projects, baseline_priorities).

    The caller keeps `baseline_priorities` so `_persist_projects` can write back
    only the genuine deltas.
    """
    baseline = load_projects(projects_path)
    baseline.update(load_local_projects(Path(projects_path).with_name("projects.local.yaml")))
    baseline_priorities = {name: entry.priority for name, entry in baseline.items()}
    overrides = load_project_overrides(overrides_path)
    effective = apply_project_overrides(baseline, overrides)
    # Report a table that defeats spelling-insensitive matching. The overlay can
    # mint a project name at runtime (`job projects set <new-name>`), so a clash
    # can appear long after the git baseline was reviewed.
    for key, names in project_key_collisions(effective).items():
        log.warning(
            "projects %s differ only by case or -/_ (fold %r) — submits naming any "
            "other spelling fall back to exact matching; rename or merge them",
            ", ".join(names),
            key,
        )
    return effective, baseline_priorities


def load_profiles(path: Path | str) -> dict[str, ProfileSpec]:
    """Load profiles.yaml into {name: ProfileSpec}.

    Missing file → {}: the README's contract is that all three config files
    are optional, and `load_projects` has honored it since day one — but this
    loader (and the classifier's) hard-crashed instead, so a bare `pip
    install jobd && jobd` on a machine without /app/config died at startup.
    Found by the launch-prep quickstart dry-run in a pristine container;
    invisible before because CI exports JOBD_CONFIG_DIR and the production
    broker runs in Docker where the path exists.

    Catches OSError, not just FileNotFoundError (audit 2026-07-24): an
    unreadable file or a directory in the file's place (PermissionError,
    IsADirectoryError) crashed the broker at startup just as absolutely, which
    is the very failure class this fallback exists to end. The reason is
    logged, so an unreadable-but-present config is not silent. A file whose
    bytes are not UTF-8 cannot be read either, and is skipped the same way.
    """
    try:
        text = _read_config(path)
    except _UNREADABLE as e:
        log.info("no usable profiles.yaml at %s (%s); no profiles defined", path, e)
        return {}
    where = Path(path).name
    data = _document(text, where)
    profiles = _section(data, "profiles", dict, where)
    out: dict[str, ProfileSpec] = {}
    for name, cfg in profiles.items():
        # A profile with no body (`cpu-light:`) is null, which `**` refused with
        # a TypeError; null is an empty mapping everywhere else in these files.
        body = _shaped(cfg, dict, f"{where} profile {name!r}")
        if "name" in body and body["name"] != name:
            raise ValueError(
                f"{where} profile {name!r} sets name: {body['name']!r}; "
                f"a profile is named by its key"
            )
        out[name] = ProfileSpec(**{**body, "name": name})
    return out


def load_classifier_rules(path: Path | str, *, strict: bool = False) -> list[ClassifierRule]:
    """Load classifier.yaml into list of ClassifierRule.

    Missing or unreadable (including not-UTF-8) file → [] — see load_profiles:
    the config files are optional by documented contract, and one that cannot
    be read must not stop the broker.

    `strict` refuses a rule that could never run where a boot drops it. It is
    for `/reload`: the old rules are still answering there, and someone is
    waiting to hear whether the file is good."""
    try:
        text = _read_config(path)
    except _UNREADABLE as e:
        log.info("no usable classifier.yaml at %s (%s); no classifier rules", path, e)
        return []
    where = Path(path).name
    data = _document(text, where)
    rules = _section(data, "rules", list, where)
    out: list[ClassifierRule] = []
    for position, r in enumerate(rules, start=1):
        rule = _classifier_rule(r, position, where, strict=strict)
        if rule is not None:
            out.append(rule)
    return out


_CONFIDENCES = ("high", "medium", "low")
_MATCH_KEYS = ("command_regex", "command_contains")


def _classifier_rule(
    r: object, position: int, where: str, *, strict: bool
) -> ClassifierRule | None:
    """One `rules:` entry as a ClassifierRule, or None when it is dropped.

    Two kinds of bad rule, two answers. A rule this loader could never build
    (not a mapping, no `id` / `suggest_profile` / `confidence`) stopped the
    broker before, and still does, now as a ValueError naming it. A rule it
    DID build but `classify` cannot run -- a regex that does not compile, a
    pattern or id that is not a string, a confidence `ClassifyResult` refuses
    -- loaded fine and then made every `/classify` that reached it a 500. That
    rule is dropped here with a warning naming why, so the broker that booted
    with it still boots and every other rule still answers. Under `strict`
    it is a ValueError like the first kind.
    """
    if not isinstance(r, dict):
        raise ValueError(
            f"{where} rule #{position} {r!r} must be a mapping, got {type(r).__name__}"
        )
    label = repr(r["id"]) if isinstance(r.get("id"), str) else f"#{position}"
    for key in ("id", "suggest_profile", "confidence"):
        if key not in r:
            raise ValueError(f"{where} rule {label} is missing {key}")

    # `id` must be a string: it is what a `/classify` hit reports and what
    # every message here names the rule by, and a null one answered
    # `rule_id: null`. `suggest_profile` may be null (ClassifyResult allows
    # it): a rule that flags a command heavy without suggesting a profile.
    problems: list[str] = []
    if not isinstance(r["id"], str):
        problems.append(f"id {r['id']!r} is not a string")
    if r["suggest_profile"] is not None and not isinstance(r["suggest_profile"], str):
        problems.append(f"suggest_profile {r['suggest_profile']!r} is not a string")
    if r["confidence"] not in _CONFIDENCES:
        problems.append(f"confidence {r['confidence']!r} is not one of {', '.join(_CONFIDENCES)}")

    match_regexes: list[str] = []
    match_contains: list[str] = []
    for m in _section(r, "match", list, f"{where} rule {label}"):
        if not isinstance(m, dict):
            # The old loader asked `"command_regex" in m`. On a string or a
            # list that is a membership test, False unless a key name is in
            # it, so such an item was skipped and the broker booted: it still
            # is, now with a warning. Anything else (a number, a null, a
            # string or list holding a key name) raised TypeError and stopped
            # the broker, and still does, as a ValueError naming the rule.
            if isinstance(m, (str, list)) and not any(k in m for k in _MATCH_KEYS):
                log.warning(
                    "%s rule %s match item %r is not a mapping — ignoring it", where, label, m
                )
                continue
            raise ValueError(
                f"{where} rule {label} match item {m!r} must be a mapping, got {type(m).__name__}"
            )
        if "command_regex" in m:
            pattern = m["command_regex"]
            if not isinstance(pattern, str):
                problems.append(f"command_regex {pattern!r} is not a string")
            else:
                try:
                    re.compile(pattern)
                except re.error as e:
                    problems.append(f"command_regex {pattern!r} does not compile: {e}")
                else:
                    match_regexes.append(pattern)
        if "command_contains" in m:
            substr = m["command_contains"]
            if not isinstance(substr, str):
                problems.append(f"command_contains {substr!r} is not a string")
            else:
                match_contains.append(substr)

    if problems:
        if strict:
            raise ValueError(f"{where} rule {label}: {'; '.join(problems)}")
        log.warning("%s rule %s ignored: %s", where, label, "; ".join(problems))
        return None
    return ClassifierRule(
        id=r["id"],
        match_regexes=match_regexes,
        match_contains=match_contains,
        suggest_profile=r["suggest_profile"],
        confidence=r["confidence"],
        host_aware=r.get("host_aware", False),
    )


def project_key(name: str) -> str:
    """Fold a project name to the key used for spelling-insensitive matching.

    Case and `-`/`_` only. Deliberately NOT fuzzy: `kappa` is not folded
    onto `kappa-fm`, nor `leaf-assay` onto `leaf_assay_analysis`.
    Those differ by a SUFFIX, and treating them as the same project would be a
    guess that silently routes work at another project's priority — the exact
    failure this matching is meant to end, inverted. If two such names really
    are one project, that is a registration decision, not a string operation.
    """
    return name.casefold().replace("-", "_")


def canonical_project_name(projects: dict[str, ProjectEntry], name: str) -> str:
    """Return the registered spelling of `name`, else `name` unchanged.

    Project names are free text typed at submit time and were matched with a
    bare `name in projects`, so a REGISTERED project silently lost its priority
    whenever the submitter typed it differently: measured 2026-08-30, jobs
    submitted as `epsilon` ran at `_default` 40 while `epsilon` was
    deliberately registered at 65 — a difference of case alone, with no error
    and no way to see it except by reading the warning nothing consumed.

    An exact hit always wins, so a project that genuinely wants a distinct
    name keeps it. A name matching nothing is returned untouched: a brand-new
    project must still be able to submit under the name its owner chose.
    """
    if name in projects:
        return name
    key = project_key(name)
    matches = [r for r in projects if r != "_default" and project_key(r) == key]
    if len(matches) == 1:
        return matches[0]
    if matches:
        # Two registered projects fold together, so there is no single right
        # answer. Say so and route as before rather than pick one — guessing
        # here would run someone's jobs at a neighbour's priority, which is a
        # worse version of the bug this matching exists to fix.
        log.warning(
            "project %r folds onto more than one registered project (%s) — "
            "matching it exactly instead; rename or merge them",
            name,
            ", ".join(sorted(matches)),
        )
    return name


def _path_is_within(cwd: str, root: str) -> bool:
    """True when `cwd` is `root` or lives underneath it, compared COMPONENT-WISE.

    Not `cwd.startswith(root)`: that says `/home/user/beta2` is inside
    `/home/user/beta`, which would hand a sibling project its
    neighbour's priority. Comparing tuples of path components makes the
    boundary structural rather than textual.

    `..` is collapsed first, LEXICALLY (`os.path.normpath`). Without it the
    components lied about where the job runs: measured against the shipped
    config, `/home/user/beta/../../tmp` matched a root of
    `/home/user/beta`, so a job actually running in /tmp priced at
    beta's 78. `--cwd` is a free-text CLI flag and `JobSubmit.cwd` is a
    bare `str` with no normalization, so that path is caller-reachable.

    Lexical is the RIGHT normalization here, not a weaker stand-in for
    `Path.resolve()`: the broker matches paths belonging to a worker's
    filesystem, which it cannot see, so resolving symlinks would be both
    unavailable and wrong (it would answer for the broker's disk). Collapsing
    `..` needs no filesystem and is correct on any. Symlinks and bind mounts
    remain unresolved by design — see docs/projects-yaml.md.
    """
    c = PurePosixPath(_normalize_abs(cwd)).parts
    r = PurePosixPath(_normalize_abs(root)).parts
    return len(c) >= len(r) and c[: len(r)] == r


def _normalize_abs(path: str) -> str:
    """`os.path.normpath`, plus collapsing a leading `//` (which POSIX and
    normpath both preserve) onto `/`. A relative path is returned as normpath
    leaves it; it will match no absolute root, which is the right answer."""
    norm = os.path.normpath(path)
    return "/" + norm.lstrip("/") if norm.startswith("/") else norm


def project_from_cwd(projects: dict[str, ProjectEntry], cwd: str) -> tuple[str, str] | None:
    """Identify a project by the directory a job runs in.

    Returns (project_name, matched_root), or None when nothing matches or the
    match is ambiguous. The DEEPEST root wins, so a sub-project nested inside a
    parent's tree keeps its own identity.

    `_default` is skipped: it is the fallback priority row, not a project, and
    letting it carry roots would silently convert every unmatched job into a
    confidently-identified one.
    """
    matches: list[tuple[int, str, str]] = []
    for name, entry in projects.items():
        if name == "_default":
            continue
        for root in entry.roots:
            if _path_is_within(cwd, root):
                matches.append((len(PurePosixPath(root).parts), name, root))
    if not matches:
        return None

    best = max(depth for depth, _, _ in matches)
    finalists = sorted({(name, root) for depth, name, root in matches if depth == best})
    distinct_projects = {name for name, _ in finalists}
    if len(distinct_projects) > 1:
        # Two projects claim the same directory, so there is no single right
        # answer. Say so and yield nothing, exactly as canonical_project_name
        # does for an ambiguous fold: guessing here runs someone's jobs at a
        # neighbour's priority, which is the failure this matching prevents.
        log.warning(
            "cwd %r is claimed by more than one project (%s) — no cwd identity "
            "applied; narrow their roots or merge the projects",
            cwd,
            ", ".join(sorted(distinct_projects)),
        )
        return None
    return finalists[0]


def project_key_collisions(projects: dict[str, ProjectEntry]) -> dict[str, list[str]]:
    """Registered names that differ only by case or `-`/`_`, keyed by their fold.

    Reported at load so a table that defeats spelling-insensitive matching is
    visible, without raising: a broker that refuses to start over a config typo
    strands every queued job, and `canonical_project_name` already degrades to
    exact matching for the affected names.
    """
    by_key: dict[str, list[str]] = {}
    for name in projects:
        if name == "_default":
            continue
        by_key.setdefault(project_key(name), []).append(name)
    return {k: sorted(v) for k, v in by_key.items() if len(v) > 1}


def resolve_priority(projects: dict[str, ProjectEntry], name: str, delta: int) -> int:
    """Compute effective priority: project_default + delta, clamped to [0,100].

    Unknown projects fall through to projects['_default'].
    """
    entry = projects.get(name) or projects.get("_default")
    base = entry.priority if entry is not None else 40
    return max(0, min(100, base + delta))


def resolve_profile(profiles: dict[str, ProfileSpec], name: str) -> ProfileSpec | None:
    """Return the named profile, or None if not found."""
    return profiles.get(name)


def _merge_defaults(floor: ProjectDefaults, over: ProjectDefaults) -> ProjectDefaults:
    """Field-wise merge: `over`'s set fields win, everything else falls to `floor`.

    Derived from `dataclasses.fields`, never a hand-written key list — a new
    field added to ProjectDefaults inherits the floor automatically. Hand-listing
    here is exactly the "forgetting is what fails" shape: the field that gets
    forgotten is the one that silently stops being inherited.
    """
    merged = {}
    for f in fields(ProjectDefaults):
        value = getattr(over, f.name)
        merged[f.name] = value if value is not None else getattr(floor, f.name)
    return ProjectDefaults(**merged)


def resolve_project_defaults(
    projects: dict[str, ProjectEntry], project_name: str
) -> ProjectDefaults:
    """Return the effective defaults for a project: its own, over `_default`'s.

    `_default.defaults` is a FLOOR, not a fallback. It is inherited by EVERY
    project, and a project overrides it one key at a time.

    This used to be `projects.get(name) or projects.get("_default")` — an
    either/or. So `_default.defaults` reached only projects that were NOT in
    projects.yaml, and the moment a project got an entry (even a bare
    `{priority: 60}` written by `job projects set`) it silently lost the whole
    block. The block in question is the zombie hang-guard — idle_timeout_s /
    max_wall_s — which exists *because* a silent job once held a desktop GPU for
    six days. So the guard covered precisely the projects nobody had configured,
    and dropped off the ones anybody cared about. On 2026-07-14, registering 32
    real projects to give them priorities disarmed the hang-guard on all 32,
    including the very project whose zombie created it.

    A default that a project can silently un-inherit is not a default.
    """
    floor = projects.get("_default")
    entry = projects.get(project_name)
    if entry is None:
        return floor.defaults if floor is not None else ProjectDefaults()
    if floor is None or floor is entry:
        return entry.defaults
    return _merge_defaults(floor.defaults, entry.defaults)


@dataclass
class EffectiveConfig:
    """Resolved (value, source) for every field whose precedence is shared by
    POST /submit and POST /resolve. The precedence — CLI > project_default >
    profile > global (docs/projects-yaml.md §3) — lives ONCE here so the two
    endpoints cannot drift (they did: /resolve carried a `!= "any"` guard on
    the profile host_pin branch that /submit lacked).

    `requires.value` is the JobRequires OBJECT (or None): /submit serializes it
    to requires_json, /resolve model_dumps it for the API. `submit`-only fields
    (vram_gb/ram_gb/cpus/fast_path) are NOT here — they have no source label and
    only one consumer, so no duplication to unify. `escalate_to_arc` is reported
    by /resolve and currently ignored by /submit (no Job column)."""

    priority: FieldResolution
    host_pin: FieldResolution
    max_wall_s: FieldResolution
    idle_timeout_s: FieldResolution
    checkpoint_grace_s: FieldResolution
    preemptible: FieldResolution
    requires: FieldResolution  # value: JobRequires | None
    escalate_to_arc: FieldResolution
    unknown_project_warning: str | None
    # The registered spelling of req.project, or req.project when nothing
    # matched. Both /submit (which STORES it on the Job row) and /resolve read
    # this rather than req.project, so a name that resolved to a registered
    # project cannot be recorded under one spelling and priced under another.
    project: str
    # The name exactly as the caller typed it. `project` above may differ: by
    # folding (rule 1), or because cwd supplied the identity (rule 2). Kept so
    # the Job row can record what a human will search for.
    project_label: str
    # The root that supplied the identity, when cwd did. None when the typed
    # name was already registered, or when nothing matched.
    matched_root: str | None


def resolve_effective_config(
    req: JobSubmit,
    projects: dict[str, ProjectEntry],
    profile_spec: ProfileSpec | None,
) -> EffectiveConfig:
    """Resolve every source-tracked field once, applying CLI > project_default
    > profile > global. Callers resolve `profile_spec` themselves (the unknown-
    profile 404 is an HTTP concern) and pass it in.

    The returned FieldResolution objects are what /resolve surfaces verbatim;
    /submit reads only `.value`. This is the single source of truth for the
    precedence cascade both endpoints used to hand-encode separately."""
    # Resolve the name ONCE, here, before anything reads it. Every field below
    # and the Job row /submit writes then agree by construction; matching in
    # each consumer instead is how `epsilon` got priced as an unknown
    # project while `epsilon` sat registered at 65.
    project_label = req.project
    project = canonical_project_name(projects, project_label)
    matched_root: str | None = None
    if project not in projects:
        hit = project_from_cwd(projects, req.cwd)
        if hit is not None:
            project, matched_root = hit
    proj_defaults = resolve_project_defaults(projects, project)
    known_project = project in projects

    # priority: value from resolve_priority; source mirrors /resolve's rule
    # (unknown project always attributes to global, even with a CLI delta).
    priority_value = resolve_priority(projects, project, req.priority_delta)
    priority_source: ResolutionSource
    if not known_project:
        priority_source = "global"
    elif req.priority_delta != 0:
        priority_source = "cli"
    else:
        priority_source = "project_default"

    # host_pin: the `!= "any"` guard on the profile branch is the divergence
    # this dedup removes — a profile host_hint of "any" is not a real pin, so it
    # must not be attributed to (or override toward) the profile.
    host_pin_source: ResolutionSource
    if req.host_pin != "any":
        host_pin_value = req.host_pin
        host_pin_source = "cli"
    elif proj_defaults.host_pin:
        host_pin_value = proj_defaults.host_pin
        host_pin_source = "project_default"
    elif profile_spec and profile_spec.host_hint and profile_spec.host_hint != "any":
        host_pin_value = profile_spec.host_hint
        host_pin_source = "profile"
    else:
        host_pin_value = "any"
        host_pin_source = "global"

    # max_wall_s / idle_timeout_s / checkpoint_grace_s: CLI > project > global
    # (None). No profile-level default for these.
    max_wall_source: ResolutionSource
    if req.max_wall_s is not None:
        max_wall_value = req.max_wall_s
        max_wall_source = "cli"
    elif proj_defaults.max_wall_s is not None:
        max_wall_value = proj_defaults.max_wall_s
        max_wall_source = "project_default"
    else:
        max_wall_value = None
        max_wall_source = "global"

    idle_source: ResolutionSource
    if req.idle_timeout_s is not None:
        idle_value = req.idle_timeout_s
        idle_source = "cli"
    elif proj_defaults.idle_timeout_s is not None:
        idle_value = proj_defaults.idle_timeout_s
        idle_source = "project_default"
    else:
        idle_value = None
        idle_source = "global"

    ckpt_source: ResolutionSource
    if req.checkpoint_grace_s is not None:
        ckpt_value = req.checkpoint_grace_s
        ckpt_source = "cli"
    elif proj_defaults.checkpoint_grace_s is not None:
        ckpt_value = proj_defaults.checkpoint_grace_s
        ckpt_source = "project_default"
    else:
        ckpt_value = None
        ckpt_source = "global"

    # preemptible: profile only contributes when truthy (matches both prior
    # copies' resolved value; False/None from a profile falls through to global).
    pre_source: ResolutionSource
    if req.preemptible is not None:
        pre_value = req.preemptible
        pre_source = "cli"
    elif proj_defaults.preemptible is not None:
        pre_value = proj_defaults.preemptible
        pre_source = "project_default"
    elif profile_spec is not None and profile_spec.preemptible:
        pre_value = profile_spec.preemptible
        pre_source = "profile"
    else:
        pre_value = False
        pre_source = "global"

    # requires: value is the JobRequires OBJECT (or None); callers serialize.
    req_source: ResolutionSource
    req_value: JobRequires | None
    if req.requires is not None:
        req_value = req.requires
        req_source = "cli"
    elif proj_defaults.requires is not None:
        req_value = proj_defaults.requires
        req_source = "project_default"
    elif profile_spec is not None and profile_spec.requires is not None:
        req_value = profile_spec.requires
        req_source = "profile"
    else:
        req_value = None
        req_source = "global"

    # escalate_to_arc: project_default or global only.
    arc_source: ResolutionSource
    if proj_defaults.escalate_to_arc:
        arc_value = True
        arc_source = "project_default"
    else:
        arc_value = False
        arc_source = "global"

    unknown_project_warning: str | None = None
    if not known_project and "_default" in projects:
        unknown_project_warning = (
            f"project {project!r} has no entry in projects.yaml; using global defaults"
        )

    return EffectiveConfig(
        priority=FieldResolution(value=priority_value, source=priority_source),
        host_pin=FieldResolution(value=host_pin_value, source=host_pin_source),
        max_wall_s=FieldResolution(value=max_wall_value, source=max_wall_source),
        idle_timeout_s=FieldResolution(value=idle_value, source=idle_source),
        checkpoint_grace_s=FieldResolution(value=ckpt_value, source=ckpt_source),
        preemptible=FieldResolution(value=pre_value, source=pre_source),
        requires=FieldResolution(value=req_value, source=req_source),
        escalate_to_arc=FieldResolution(value=arc_value, source=arc_source),
        unknown_project_warning=unknown_project_warning,
        project=project,
        project_label=project_label,
        matched_root=matched_root,
    )
