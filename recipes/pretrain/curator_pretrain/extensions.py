# SPDX-License-Identifier: Apache-2.0
"""Versioned contributor bindings; factories return existing NeMo stages."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .contracts import ContractError, canonical_json, file_sha256, validate_id

if TYPE_CHECKING:
    from nemo_curator.stages.base import ProcessingStage

SLOTS = frozenset(
    {"cleaner", "after_clean", "dedup", "decontamination", "quality", "domains", "tokenizer", "data_mix"}
)
ACTIVE_SLOTS = frozenset({"cleaner", "after_clean"})
_REGISTRY: dict[tuple[str, str, str], ComponentSpec] = {}


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    version: str
    slot: str
    factory: Callable[[dict[str, Any]], list[ProcessingStage]]
    parameter_definitions: Mapping[str, str]
    defaults: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not isinstance(self.version, str):
            msg = "A component needs string name and version"
            raise ContractError(msg)
        validate_id(self.name)
        validate_id(self.version)
        if self.slot not in SLOTS or not inspect.isfunction(self.factory):
            msg = "A component needs a declared slot and a named Python factory function"
            raise ContractError(msg)
        try:
            inspect.signature(self.factory).bind({})
        except TypeError as exc:
            msg = "A component factory must accept one effective-parameter dictionary"
            raise ContractError(msg) from exc
        if not isinstance(self.parameter_definitions, Mapping) or not isinstance(self.defaults, Mapping):
            msg = "Component definitions and defaults must be mappings"
            raise ContractError(msg)
        if set(self.defaults) - set(self.parameter_definitions) or any(
            not isinstance(key, str) or not key or not isinstance(value, str) or not value.strip()
            for key, value in self.parameter_definitions.items()
        ):
            msg = "Every component parameter, including defaults, needs a nonempty definition"
            raise ContractError(msg)
        try:
            canonical_json(dict(self.defaults))
        except (TypeError, ValueError) as exc:
            msg = "Component defaults must be finite JSON values"
            raise ContractError(msg) from exc
        object.__setattr__(self, "defaults", deepcopy(dict(self.defaults)))
        object.__setattr__(self, "parameter_definitions", dict(self.parameter_definitions))


@dataclass(frozen=True)
class BoundComponent:
    spec: ComponentSpec
    parameters: dict[str, Any]

    def describe(self) -> dict[str, Any]:
        source = inspect.getsourcefile(self.spec.factory)
        if source is None:
            msg = "Component factories need inspectable project source"
            raise ContractError(msg)
        return {
            "name": self.spec.name,
            "version": self.spec.version,
            "slot": self.spec.slot,
            "parameters": deepcopy(self.parameters),
            "parameter_definitions": dict(self.spec.parameter_definitions),
            "factory": f"{self.spec.factory.__module__}.{self.spec.factory.__qualname__}",
            "factory_source_sha256": file_sha256(Path(source)),
        }

    def build(self) -> list[ProcessingStage]:
        from nemo_curator.stages.base import ProcessingStage

        stages = self.spec.factory(deepcopy(self.parameters))
        if (
            not isinstance(stages, list)
            or not stages
            or any(not isinstance(stage, ProcessingStage) for stage in stages)
        ):
            msg = "A contributor factory must return a nonempty list of NeMo ProcessingStage instances"
            raise ContractError(msg)
        return stages


def register_component(spec: ComponentSpec) -> None:
    key = (spec.slot, spec.name, spec.version)
    if key in _REGISTRY:
        msg = f"Component identity is already registered: {key}"
        raise ContractError(msg)
    _REGISTRY[key] = spec


def resolve_component(slot: str, selection: dict[str, Any]) -> BoundComponent:
    key = (slot, selection["name"], selection["version"])
    if key not in _REGISTRY:
        msg = f"Unregistered component: {key}; import its registration module explicitly"
        raise ContractError(msg)
    spec = _REGISTRY[key]
    supplied = selection.get("parameters", {})
    effective = {**deepcopy(dict(spec.defaults)), **deepcopy(supplied)}
    if set(effective) != set(spec.parameter_definitions):
        msg = "Component parameters contain unknown keys or omit required values"
        raise ContractError(msg)
    canonical_json(effective)
    return BoundComponent(spec, effective)


def resolve_extensions(config: dict[str, Any], recipe_dir: Path) -> dict[str, list[BoundComponent]]:
    from .profiles import common_policy

    settings = config.get("extensions", {})
    for module in settings.get("modules", []):
        try:
            module_spec = importlib.util.find_spec(module)
        except (ModuleNotFoundError, ValueError) as exc:
            msg = f"Cannot find the contribution registration module: {module}"
            raise ContractError(msg) from exc
        if (
            module_spec is None
            or not module_spec.origin
            or not Path(module_spec.origin).resolve().is_relative_to(recipe_dir)
        ):
            msg = "Contribution modules must live under the tracked recipe source directory"
            raise ContractError(msg)
        importlib.import_module(module)
    cleaner = deepcopy(settings.get("cleaner") or {"name": "marin_whitespace", "version": "1", "parameters": {}})
    if (cleaner["name"], cleaner["version"]) == ("marin_whitespace", "1"):
        cleaner.setdefault("parameters", {}).setdefault(
            "max_whitespace_run_chars", common_policy(config)["normalize"]["max_whitespace_run_chars"]
        )
    selected = {"cleaner": [resolve_component("cleaner", cleaner)]}
    for slot in SLOTS - {"cleaner"}:
        value = settings.get(slot, [] if slot == "after_clean" else None)
        selections = value if slot == "after_clean" else ([value] if value else [])
        selected[slot] = [resolve_component(slot, item) for item in selections]
    for bindings in selected.values():
        for binding in bindings:
            source = inspect.getsourcefile(binding.spec.factory)
            if source is None or not Path(source).resolve().is_relative_to(recipe_dir):
                msg = "A component factory must be captured in the recipe source snapshot"
                raise ContractError(msg)
    return selected


def component_catalog(config: dict[str, Any], recipe_dir: Path) -> dict[str, Any]:
    selected = resolve_extensions(config, recipe_dir)
    return {
        "active_slots": sorted(ACTIVE_SLOTS),
        "reserved_slots": sorted(SLOTS - ACTIVE_SLOTS),
        "factories_instantiated": False,
        "registered": [
            {
                "slot": spec.slot,
                "name": spec.name,
                "version": spec.version,
                "parameter_definitions": dict(spec.parameter_definitions),
                "defaults": dict(spec.defaults),
                "required_parameters": sorted(set(spec.parameter_definitions) - set(spec.defaults)),
            }
            for _, spec in sorted(_REGISTRY.items())
        ],
        "selected": {slot: [binding.describe() for binding in bindings] for slot, bindings in selected.items()},
    }


def _build_marin_whitespace(parameters: dict[str, Any]) -> list[ProcessingStage]:
    from nemo_curator.stages.text.modifiers.modifier import Modify

    from .curator_stages import MarinWhitespaceModifier

    return [Modify(modifier_fn=MarinWhitespaceModifier(parameters["max_whitespace_run_chars"]))]


register_component(
    ComponentSpec(
        name="marin_whitespace",
        version="1",
        slot="cleaner",
        factory=_build_marin_whitespace,
        parameter_definitions={
            "max_whitespace_run_chars": "Positive integer Unicode characters retained per whitespace run; default 128 from the pinned Marin profile; changing it changes formatting semantics."
        },
        defaults={"max_whitespace_run_chars": 128},
    )
)
