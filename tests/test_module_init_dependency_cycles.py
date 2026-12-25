"""Keep core package imports acyclic during module initialization."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("agents", "api", "spatial", "vision")


class _ModuleImportVisitor(ast.NodeVisitor):
    def __init__(self):
        self.imports: list[ast.Import | ast.ImportFrom] = []

    def visit_FunctionDef(self, node):
        return None

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Import(self, node):
        self.imports.append(node)

    def visit_ImportFrom(self, node):
        self.imports.append(node)


def _core_modules() -> dict[str, Path]:
    modules = {}
    for package in PACKAGES:
        for path in (ROOT / package).rglob("*.py"):
            if "vendor" in path.parts:
                continue
            parts = list(path.relative_to(ROOT).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            modules[".".join(parts)] = path
    return modules


def _dependencies(module: str, path: Path, known: set[str]) -> set[str]:
    visitor = _ModuleImportVisitor()
    visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    dependencies = set()

    for node in visitor.imports:
        if isinstance(node, ast.Import):
            imported_modules = [alias.name for alias in node.names]
        else:
            if node.level:
                parts = package.split(".") if package else []
                base = ".".join(parts[:max(0, len(parts) - node.level + 1)])
                if node.module:
                    base = ".".join(filter(None, (base, node.module)))
            else:
                base = node.module or ""
            imported_modules = [base] if base else []
            imported_modules.extend(
                f"{base}.{alias.name}" for alias in node.names
                if base and alias.name != "*"
            )

        for imported in imported_modules:
            dependencies.update(
                candidate for candidate in known
                if imported == candidate or imported.startswith(candidate + ".")
            )
    return dependencies


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    state: dict[str, int] = {}
    active: list[str] = []

    def visit(module: str) -> list[str] | None:
        state[module] = 1
        active.append(module)
        for dependency in sorted(graph[module]):
            if state.get(dependency, 0) == 0:
                cycle = visit(dependency)
                if cycle:
                    return cycle
            elif state[dependency] == 1:
                return active[active.index(dependency):] + [dependency]
        active.pop()
        state[module] = 2
        return None

    for module in sorted(graph):
        if state.get(module, 0) == 0:
            cycle = visit(module)
            if cycle:
                return cycle
    return None


def test_cycle_detector_reports_a_closed_import_path():
    assert _find_cycle({"agents.alpha": {"agents.beta"},
                        "agents.beta": {"agents.alpha"}}) == [
        "agents.alpha", "agents.beta", "agents.alpha",
    ]


def test_core_packages_have_no_module_initialization_import_cycles():
    modules = _core_modules()
    known = set(modules)
    graph = {
        module: _dependencies(module, path, known)
        for module, path in modules.items()
    }

    cycle = _find_cycle(graph)

    assert cycle is None, "module-level import cycle found: " + " -> ".join(cycle or [])


def test_agent_modules_do_not_import_api_routes_even_inside_functions():
    offenders = []
    for path in (ROOT / "agents").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported = node.module or ""
                if imported == "api.routes" or imported.startswith("api.routes."):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
            elif isinstance(node, ast.Import):
                offenders.extend(
                    f"{path.relative_to(ROOT)}:{node.lineno}"
                    for alias in node.names
                    if alias.name == "api.routes" or alias.name.startswith("api.routes.")
                )

    assert not offenders, "agent modules import the API route layer: " + ", ".join(offenders)


def test_road_clue_submission_service_does_not_import_the_api_routes_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.road_clue_submission",
        modules["api.road_clue_submission"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_road_clue_adoption_service_does_not_import_the_api_routes_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.road_clue_adoption",
        modules["api.road_clue_adoption"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_road_condition_rebind_service_does_not_import_the_api_routes_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.road_condition_rebind",
        modules["api.road_condition_rebind"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_vision_candidate_clue_submission_does_not_import_the_api_routes_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.vision_candidate_clue_submission",
        modules["api.vision_candidate_clue_submission"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_vision_upload_request_parser_does_not_import_the_api_routes_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.vision_upload_request",
        modules["api.vision_upload_request"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_route_execution_does_not_import_the_api_routes_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.route_execution",
        modules["api.route_execution"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_legacy_route_response_does_not_import_the_api_routes_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.legacy_route_response",
        modules["api.legacy_route_response"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_replan_request_builder_does_not_import_the_api_routes_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.replan_request",
        modules["agents.replan_request"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_agent_route_audit_does_not_import_the_tools_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.tool_route_audit",
        modules["agents.tool_route_audit"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_route_snapshot_service_does_not_import_the_tools_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.route_snapshot",
        modules["agents.route_snapshot"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_route_comparison_service_does_not_import_the_tools_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.route_comparison",
        modules["agents.route_comparison"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_itinerary_handler_does_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.itinerary_tool_handlers",
        modules["agents.itinerary_tool_handlers"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_reachability_handler_does_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.reachability_tools",
        modules["agents.reachability_tools"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_tour_handler_does_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.tour_tool_handlers",
        modules["agents.tour_tool_handlers"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_poi_handler_does_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.poi_tool_handlers",
        modules["agents.poi_tool_handlers"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_conditional_route_metrics_do_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.conditional_route_metrics",
        modules["agents.conditional_route_metrics"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_route_scenario_handler_does_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.route_scenario_handler",
        modules["agents.route_scenario_handler"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_direct_route_handler_does_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.direct_route_handler",
        modules["agents.direct_route_handler"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_via_route_handler_does_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.via_route_handler",
        modules["agents.via_route_handler"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_multimodal_route_handler_does_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.multimodal_route_tools",
        modules["agents.multimodal_route_tools"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_planner_route_preflight_does_not_import_the_planner_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.planner_route_preflight",
        modules["agents.planner_route_preflight"],
        set(modules),
    )

    assert "agents.planner" not in dependencies


def test_road_condition_tool_does_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.road_condition_tool",
        modules["agents.road_condition_tool"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_route_payload_does_not_import_the_tool_registry_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "agents.route_payload",
        modules["agents.route_payload"],
        set(modules),
    )

    assert "agents.tools" not in dependencies


def test_road_condition_query_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.road_condition_query",
        modules["api.road_condition_query"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_route_publication_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.route_publication",
        modules["api.route_publication"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_legacy_route_endpoints_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.legacy_route_endpoints",
        modules["api.legacy_route_endpoints"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_road_condition_creation_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.road_condition_creation",
        modules["api.road_condition_creation"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_vision_status_response_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.vision_status_response",
        modules["api.vision_status_response"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_vision_scene_request_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.vision_scene_request",
        modules["api.vision_scene_request"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_vision_resumable_upload_request_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.vision_resumable_upload_request",
        modules["api.vision_resumable_upload_request"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_vision_scene_road_links_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.vision_scene_road_links",
        modules["api.vision_scene_road_links"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_road_condition_snap_request_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.road_condition_snap_request",
        modules["api.road_condition_snap_request"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_road_condition_update_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.road_condition_update",
        modules["api.road_condition_update"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_road_clue_candidate_update_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.road_clue_candidate_update",
        modules["api.road_clue_candidate_update"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_vision_upload_storage_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.vision_upload_storage",
        modules["api.vision_upload_storage"],
        set(modules),
    )

    assert "api.routes" not in dependencies


def test_vision_scene_resolution_does_not_import_the_api_route_module():
    modules = _core_modules()
    dependencies = _dependencies(
        "api.vision_scene_resolution",
        modules["api.vision_scene_resolution"],
        set(modules),
    )

    assert "api.routes" not in dependencies
