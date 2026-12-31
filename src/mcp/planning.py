"""Read-only discovery and draft plans for common materials questions."""

import re

from canvas.cli.discovery import describe_operation
from canvas.workflow.artifacts import digest
from canvas.workflow.schema import reference

from .topics import CATALOG


# Terms map research vocabulary to existing operation IDs.
TOPICS = {
    "relax": ("structure", "relaxed_structure", "relaxation|优化|弛豫"),
    "eos": ("structure", "bulk_modulus", "bulk modulus|equation of state|体模量|状态方程"),
    "soec": ("structure", "bulk_modulus elastic_constants",
             "bulk modulus|elastic|体模量|弹性"),
    "phonon": ("structure", "phonon_spectrum", "phonon|imaginary|声子|虚频"),
    "qha": ("structure", "thermal_expansion", "thermal expansion|热膨胀"),
    "md.rdf": ("trajectory", "rdf", "rdf|radial distribution|径向分布"),
    "md.rdf_2d": ("trajectory", "rdf", "rdf|radial distribution|径向分布|面内"),
    "md.trajectory_quality": ("trajectory", "trajectory_quality",
                              "trajectory|diffusion|轨迹|扩散"),
    "md.msd": ("trajectory", "msd", "msd|diffusion|位移|扩散"),
    "md.diffusion_diagnostics": ("trajectory", "diffusion", "diffusion|扩散"),
    "md.diffusion_coefficient": ("trajectory", "diffusion", "diffusion|扩散"),
    "md.arrhenius": ("table", "activation_energy", "arrhenius|activation|激活能"),
    "replot": ("plot_data", "figure", "plot|color|重绘|配色"),
    "workflow.make_supercell": ("structure", "structure", "supercell|超胞"),
}

NOTES = {
    "relax": "Choose ionic and cell degrees of freedom and constraints.",
    "eos": "Bulk modulus from the energy–volume curve near equilibrium.",
    "soec": "Bulk modulus and elastic response from the elastic tensor.",
    "md.rdf": "Three-dimensional radial distribution.",
    "md.rdf_2d": "In-plane radial distribution with two-dimensional normalization.",
    "md.diffusion_coefficient": "Requires calibrated time and a diffusive fit window.",
    "replot": "Requires a saved plot archive. Reuses existing numerical data.",
}


def guidance(entry):
    """Describe input and output hints without changing the native request."""
    name = entry["operation"]
    default_input = {"md_analysis": "trajectory",
                     "workflow_node": "structure"}
    kind, outputs, _ = TOPICS.get(name, CATALOG.get(
        name, (default_input.get(entry["family"]), "", ""),
    ))
    return {"input_kind": kind, "output_quantities": outputs.split(),
            "notes": NOTES.get(name, entry["description"]),
            "requires_parent_workflow": not entry["standalone"]}


def search(entries, *, family=None, query=None, input_kind=None,
           output_quantity=None, standalone_only=False, limit=None, cursor=None):
    """Filter a stable catalog and bind pagination to the matching IDs."""
    rows = []
    for entry in entries:
        if family is not None and entry["family"] != family:
            continue
        if standalone_only and not entry["standalone"]:
            continue
        info = guidance(entry)
        if input_kind is not None and info["input_kind"] != input_kind:
            continue
        if output_quantity is not None and output_quantity not in info["output_quantities"]:
            continue
        score, matches = 0, []
        if query is not None and query.strip():
            needle = " ".join(query.casefold().split())
            operation = entry["operation"]
            terms = TOPICS.get(operation, CATALOG.get(operation, ("", "", "")))[2]
            terms = set(terms.split("|")) | {operation.rsplit(".", 1)[-1].replace("_", " ")}
            matches = sorted(t for t in terms if t and (
                t in needle if not t.isascii() else
                re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", needle)
            ))
            if needle == operation:
                score = 100
                matches = [operation]
            elif matches:
                score = 10 + max(map(len, matches)) + len(matches)
                if needle in matches:
                    score += 10
                if entry["family"] == "md_analysis" and any(
                    term in needle for term in ("已有", "saved", "existing", "offline")
                ):
                    score += 30
            elif needle in entry["description"].casefold() or needle in operation:
                score = 1
                matches = [needle]
            else:
                continue
        rows.append((score, {**entry, **info, "matched_terms": matches}))
    rows.sort(key=lambda row: (-row[0], row[1]["operation"]))
    identity = digest([family, query, input_kind, output_quantity, standalone_only,
                       [row[1]["operation"] for row in rows]])
    offset = 0
    if cursor is not None:
        match = re.fullmatch(r"([a-f0-9]{64}):([0-9]{1,8})", cursor)
        if match is None or match[1] != identity or int(match[2]) >= len(rows):
            raise ValueError("Invalid cursor for this operation search.")
        offset = int(match[2])
    end = min(len(rows), offset + (limit if limit is not None else len(rows)))
    return {"operations": [row for _, row in rows[offset:end]], "total": len(rows),
            "next_cursor": f"{identity}:{end}" if end < len(rows) else None}


def compact_template(entry):
    """Return a draft with explicit inputs and native schema defaults identified."""
    document = entry["template"]
    pending = []
    if entry["family"] == "calculation":
        from canvas.core.task_policy import _requires_no_potential

        name = entry["operation"]
        pending = [f"{section}.{key}" for section, fields in entry["sections"].items()
                   for key, info in fields.items()
                   if info["path"] and key in {"input_structure", "final_structure"}
                   and document.get(section, {}).get(key)]
        if not _requires_no_potential(name, document.get(name, {})):
            pending.append("potential")
        document = {key: value for key, value in document.items() if key != "potential"}
        if name in {"single_point", "relax", "eos", "soec", "phonon", "qha"}:
            document = {"schema_version": document["schema_version"],
                        "system": {"task_type": name, "input_structure": "POSCAR"},
                        name: {}}
    elif entry["family"] == "md_analysis":
        document = {key: value for key, value in document.items()
                    if key in {"md_analysis_version", "analysis", "trajectories",
                               "analysis_params"}}
        pending = ["trajectories"] if document["trajectories"] else [
            "analysis_params.filename"]
    return {"request": document, "standalone": entry["standalone"],
            "operation": entry["operation"], "draft": True,
            "pending_inputs": pending, "defaults_source": "describe_operation"}


def plan_template(name):
    """Preview native and client-managed dependencies using registered operations."""
    if name == "materials_properties":
        steps = [
            ("relax", "relax", "@inputs.structure", "Converged structure", "model"),
            ("eos", "eos", "@relax.structure", "Energy–volume fit", "model"),
            ("soec", "soec", "@relax.structure", "Elastic tensor", "stress"),
            ("phonon", "phonon", "@relax.structure", "Bands and DOS", "forces"),
            ("qha", "qha", "@relax.structure", "Thermal properties", "forces"),
        ]
        assumptions = ["Confirm the model, cell degrees of freedom and pressure.",
                       "Variable-cell relaxation requires verified model stress.",
                       "QHA requires separate phonons at multiple volumes.",
                       "Check phonon stability before starting QHA."]
    elif name == "supercell_relax":
        steps = [
            ("supercell", "workflow.make_supercell", "@inputs.structure",
             "Supercell", None),
            ("relax", "relax", "@supercell.structure", "Converged structure", "model"),
        ]
        assumptions = ["Confirm the supercell matrix and relaxation constraints."]
    else:
        steps = [
            ("quality", "md.trajectory_quality", "@inputs.trajectories",
             "Time and sampling diagnostics", None),
            ("msd", "md.msd", "@inputs.trajectories", "MSD", None),
            ("diffusion", "md.diffusion_diagnostics", "@inputs.trajectories",
             "Fit-window and diffusion diagnostics", None),
            ("arrhenius", "md.arrhenius", "@inputs.diffusion_table",
             "Activation energy for comparable temperatures", None),
        ]
        assumptions = [
            "Confirm atom selection, time calibration and fit window.",
            "Fit Arrhenius only after comparing phase, mechanism, and independent "
            "replicates across temperatures. Preserve exclusions.",
        ]
    nodes, native = [], []
    for key, operation, source, output, need in steps:
        entry = describe_operation(operation)
        if name != "trajectory_diffusion":
            if entry["standalone"]:
                node = {"id": key, "node_type": "calculation", "task_type": operation,
                        "inputs": {"structure": source}, "parameters": {}}
            else:
                node = {**entry["template"], "id": key, "inputs": {"structure": source}}
            if key == "qha":
                node["when"] = {"ref": "@phonon.phonon_result",
                                "field": "is_dynamically_stable",
                                "op": "eq", "value": True}
            native.append(node)
        after = []
        if name == "trajectory_diffusion":
            after = {"msd": ["quality"], "diffusion": ["quality", "msd"],
                     "arrhenius": ["diffusion"]}.get(key, [])
        else:
            refs = [*node["inputs"].values()]
            if "when" in node:
                refs.append(node["when"]["ref"])
            for ref in refs:
                upstream = reference(ref)[0]
                if upstream != "inputs" and upstream not in after:
                    after.append(upstream)
        nodes.append({"id": key, "operation": operation, "input": source,
                      "output": output, "requires": need,
                      "scope": "workflow_node" if not entry["standalone"] else (
                          "client" if name == "trajectory_diffusion"
                          else "workflow"),
                      "resources": ("Offline analysis of existing files" if
                                    name == "trajectory_diffusion" else
                                    "Determine counts from the supplied inputs at preflight"),
                      "after": after,
                      "template": compact_template(entry)["request"]})
    result = {"plan": name, "draft": True, "steps": nodes, "assumptions": assumptions,
              "blocked_dependency_policy": "skip_dependent_steps"}
    if native:
        result["workflow_draft"] = {
            "workflow_version": "1.0", "workflow_name": name,
            "failure_policy": "continue_independent",
            "inputs": {"structure": {"file": "POSCAR", "lattice_dim": "3D"}},
            "nodes": native,
        }
        result["pending_inputs"] = ["inputs.structure", "defaults.potential"]
    return result


def research_plan(question, *, input_kind=None, phase_dimension=None):
    """Route common research intents to editable plans without running engines."""
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 2000:
        raise ValueError("Provide a research question of up to 2,000 characters.")
    if phase_dimension is not None and (
        type(phase_dimension) is not int or not 0 <= phase_dimension <= 3
    ):
        raise ValueError("phase_dimension must be 0, 1, 2 or 3.")
    text = question.casefold().strip()

    def mentions(pattern):
        return bool(re.search(pattern, text))

    families = []
    if mentions(r"\b(supercell|super cell)\b|超胞") and mentions(
        r"\brelax\w*\b|弛豫|优化"
    ):
        families.append("supercell_relax")
    if mentions(r"\b(thermal expansion|qha|thermodynamic\w*)\b|热膨胀|热力学") and (
        mentions(r"\b(elastic\w*|mechanical|bulk modulus)\b|力学|弹性|体模量")
    ):
        families.append("materials_properties")
    if mentions(r"\b(diffusion|diffusivity|msd|arrhenius)\b|扩散|均方位移"):
        families.append("trajectory_diffusion")
    if mentions(r"\b(rdf|radial distribution)\b|径向分布"):
        families.append("rdf")
    if mentions(r"\b(replot|redraw)\b|重绘"):
        families.append("replot")
    if mentions(r"\b(no|not|without|exclude|skip)\b|不要|排除|无需"):
        return {"status": "needs_clarification", "candidates": families,
                "reason": "Confirm exclusions and required operations explicitly."}
    standalone = {
        "eos": r"\b(eos|equation of state)\b|状态方程",
        "soec": r"\b(soec|elastic constants)\b|二阶弹性",
        "phonon": r"\bphonon (dispersion|spectrum|dos)\b|声子谱",
        "qha": r"\b(qha|thermal expansion)\b|热膨胀",
    }
    if not families:
        families.extend(task for task, pattern in standalone.items() if mentions(pattern))
    if len(families) != 1:
        from canvas.cli.discovery import operations

        matches = search(operations().values(), query=question, input_kind=input_kind,
                         standalone_only=True, limit=6)
        return {"status": "needs_clarification" if families or matches["total"]
                else "unsupported", "candidates": families,
                "matching_operations": [row["operation"] for row in matches["operations"]]}
    family = families[0]
    kind = {"supercell_relax": "structure", "materials_properties": "structure",
            "trajectory_diffusion": "trajectory", "rdf": "trajectory",
            "replot": "plot_data"}.get(family, "structure")
    if input_kind is not None and input_kind != kind:
        return {"status": "needs_clarification", "candidates": families,
                "required_input_kind": kind, "provided_input_kind": input_kind}
    if family in {"rdf", "replot", *standalone}:
        if family == "rdf" and phase_dimension not in (2, 3):
            return {"status": "needs_clarification", "candidates": families,
                    "reason": "Provide 2D or 3D normalization for RDF.",
                    "required_input_kind": kind}
        operation = ("md.rdf_2d" if phase_dimension == 2 else "md.rdf") if family == "rdf" else family
        plan = compact_template(describe_operation(operation))
        if operation == "replot":
            plan["pending_inputs"] = ["plots"]
    else:
        if family == "materials_properties" and phase_dimension in (0, 1, 2):
            return {"status": "needs_clarification", "candidates": families,
                    "reason": "The combined material-property preset assumes a 3D bulk cell."}
        plan = plan_template(family)
        if family == "trajectory_diffusion":
            plan["pending_inputs"] = ["trajectories", "atom_selection", "time_calibration"]
            if mentions(r"\b(arrhenius|activation energy|temperatures)\b|活化能|多温"):
                plan["pending_inputs"].append("diffusion_table")
            else:
                plan["steps"].pop()
        if family == "supercell_relax":
            plan["pending_inputs"].append("supercell_matrix")
    return {"status": "draft", "required_input_kind": kind, "result": plan,
            "budget": {"executed_jobs": 0, "runtime_estimate": None,
                       "basis": "Validate concrete inputs to estimate native work counts."}}
