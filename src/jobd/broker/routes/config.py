"""Config surface: /classify, /projects..., /reload, /resolve.

Stage-3 split (backlog 2026-07-15): endpoint bodies are VERBATIM from
app.py's build_app — build_router unpacks BrokerDeps into the same local
names the closures always captured, so the move is byte-identical at the
body level and the whole suite passes unchanged. Since then set/nudge publish
a new projects table instead of mutating the live one, and /reload loads every
file before it assigns any (see `_commit_priority` and `reload_config`).
"""

from __future__ import annotations

import dataclasses
import logging

from fastapi import APIRouter, HTTPException

from jobd.broker.context import BrokerDeps
from jobd.broker.projects import (
    _persist_projects,
    _projects_to_jsonable,
    projects_mutation_lock,
)
from jobd.broker.routes.strict import StrictJSONRoute
from jobd.config import (
    ProjectEntry,
    canonical_project_name,
    load_classifier_rules,
    load_effective_projects,
    load_profiles,
    resolve_effective_config,
    resolve_profile,
)
from jobd.models import (
    ClassifyRequest,
    ClassifyResult,
    FieldResolution,
    JobSubmit,
    NudgePriorityRequest,
    ResolvedConfig,
    SetPriorityRequest,
)

log = logging.getLogger("jobd")


def _write_result(name: str, state) -> dict:
    """Report the name a write LANDED ON, beside the resulting table.

    The write path folds a spelling onto the registered project, so the name the
    caller sent may not be a key in the table at all -- `job projects set
    leaf_assay 65` re-prices `leaf-assay`. Returning the bare table left the
    caller to guess which key it wrote, and the CLI guessed the name it had
    typed: KeyError, mid-registration, after the write had already landed.

    Guessing the other way would have been worse than the crash. Falling back to
    the typed name would print it beside the canonical entry's priority and so
    report a project set that does not exist. The resolved name is not
    derivable by the caller -- folding is server-side -- so the server has to
    say it. /resolve already does exactly this for the read path.
    """
    return {"project": name, "projects": _projects_to_jsonable(state["projects"])}


def build_router(deps: BrokerDeps) -> APIRouter:
    router = APIRouter(route_class=StrictJSONRoute)
    state = deps.state

    @router.post("/classify", response_model=ClassifyResult)
    def classify_endpoint(req: ClassifyRequest) -> ClassifyResult:
        from jobd.classifier import classify as _classify

        return _classify(req.cmd, state["classifier"])

    @router.get("/projects")
    def list_projects():
        return _projects_to_jsonable(state["projects"])

    def _commit_priority(name: str, priority: int) -> dict:
        """Publish `name` at `priority` as a NEW table, once the overlay holds it.

        Caller holds `projects_mutation_lock`. Copy-on-write, for two reasons:

        - Every reader iterates `state["projects"]` WITHOUT the lock (GET
          /projects, /resolve, /submit, /events, /adopt), so a write that
          inserted into that dict raised "dictionary changed size during
          iteration" in whichever reader was mid-loop. A published table is now
          never changed again; a reader keeps the one it took.
        - The overlay is written from the whole table. The old code changed the
          live table first, so a failed write answered 500 while the change
          stayed live, and the NEXT successful write persisted it. Now a write
          that cannot be persisted is not published at all.

        The entry is replaced, not mutated, so its `defaults` and `roots` carry
        over and the published entry object stays unchanged too.
        """
        current = state["projects"]
        existing = current.get(name)
        staged = dict(current)
        staged[name] = (
            ProjectEntry(priority=priority)
            if existing is None
            else dataclasses.replace(existing, priority=priority)
        )
        _persist_projects({**state, "projects": staged})
        state["projects"] = staged
        return _write_result(name, state)

    @router.post("/projects/{name}")
    def set_project_priority(name: str, payload: SetPriorityRequest):
        # Lock: these endpoints run on the threadpool; it serializes the
        # writers, so two concurrent writes cannot last-write-win the overlay
        # (F7). Readers need no lock: see _commit_priority.
        with projects_mutation_lock:
            # Resolve the spelling first, so `job projects set epsilon 65`
            # RE-PRICES the registered `epsilon` instead of minting a second
            # entry that folds onto it. Without this the write path could still
            # create the very collision the read path has to warn about.
            name = canonical_project_name(state["projects"], name)
            return _commit_priority(name, max(0, min(100, payload.priority)))

    @router.post("/projects/{name}/nudge")
    def nudge_project_priority(name: str, payload: NudgePriorityRequest):
        with projects_mutation_lock:
            projects = state["projects"]
            name = canonical_project_name(projects, name)
            existing = projects.get(name)
            if existing is None:
                base_entry = projects.get("_default")
                base = base_entry.priority if base_entry is not None else 40
            else:
                base = existing.priority
            return _commit_priority(name, max(0, min(100, base + payload.delta)))

    @router.post("/reload")
    def reload_config():
        # Re-read the git baseline AND re-apply the runtime overrides overlay, so
        # a `git pull` of projects.yaml takes effect without discarding priorities
        # set at runtime via `job projects set/nudge` (audit 2026-07-12).
        #
        # Under the writers' lock: set/nudge read `state["projects"]`, stage a
        # copy and publish it; a swap between that read and the publish would
        # put the pre-reload table back and the reload would vanish (audit
        # 2026-09-02 L-1). The loads run inside the lock too, so a failed load
        # leaves state untouched and the lock released.
        with projects_mutation_lock:
            # Every file loads BEFORE anything is assigned. Assigning each as it
            # loaded left a reload that failed on profiles.yaml or
            # classifier.yaml half-applied behind its 500: the new projects
            # table live beside the old profiles and rules.
            try:
                projects, base_priorities = load_effective_projects(
                    state["paths"]["projects"], state["paths"]["project_overrides"]
                )
                profiles = load_profiles(state["paths"]["profiles"])
                classifier = load_classifier_rules(state["paths"]["classifier"], strict=True)
            except ValueError as e:
                # The loaders name the file and the entry; a bare 500 kept that
                # in the broker's log, away from whoever just edited the file.
                log.error("/reload refused: %s", e)
                raise HTTPException(
                    status_code=500, detail=f"{e}. Nothing was reloaded; the old config still runs."
                ) from e
            state["projects"] = projects
            state["base_priorities"] = base_priorities
            state["profiles"] = profiles
            state["classifier"] = classifier
        return {"reloaded": True}

    @router.post("/resolve", response_model=ResolvedConfig)
    def resolve_job(req: JobSubmit) -> ResolvedConfig:
        """Dry-run submit: return the effective resolved config without
        enqueuing a job. Sources are tagged so callers can see *why* each
        field landed where it did.
        """
        profile_spec = None
        if req.profile:
            profile_spec = resolve_profile(state["profiles"], req.profile)
            if profile_spec is None:
                raise HTTPException(status_code=404, detail=f"unknown profile: {req.profile}")

        eff = resolve_effective_config(req, state["projects"], profile_spec)
        # requires is carried as the JobRequires OBJECT internally (so /submit
        # can serialize it); the API surfaces it model_dumped. Every other field
        # is the shared FieldResolution verbatim — same precedence /submit runs.
        requires_value = eff.requires.value
        return ResolvedConfig(
            # The resolved name, so a caller previewing `epsilon` is told it
            # will run as the registered `epsilon` rather than being handed
            # its own spelling back beside that project's priority.
            project=eff.project,
            project_label=eff.project_label,
            matched_root=eff.matched_root,
            effective_priority=eff.priority,
            effective_host_pin=eff.host_pin,
            effective_max_wall_s=eff.max_wall_s,
            effective_idle_timeout_s=eff.idle_timeout_s,
            effective_checkpoint_grace_s=eff.checkpoint_grace_s,
            effective_preemptible=eff.preemptible,
            effective_requires=FieldResolution(
                value=requires_value.model_dump() if requires_value is not None else None,
                source=eff.requires.source,
            ),
            effective_escalate_to_arc=eff.escalate_to_arc,
            submit_warning=eff.unknown_project_warning,
        )

    return router
