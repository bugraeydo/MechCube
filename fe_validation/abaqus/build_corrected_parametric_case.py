from __future__ import print_function

import importlib.util
import json
import os
import sys
import builtins
import traceback
import types

from abaqus import mdb
from abaqusConstants import (
    ANALYSIS,
    CPS6M,
    CPS8R,
    DEFAULT,
    EXCLUDE,
    FROM_SECTION,
    GENERAL,
    K_FACTORS,
    MIDDLE_SURFACE,
    MEDIAL_AXIS,
    OFF,
    PERCENTAGE,
    Q_VECTORS,
    QUAD,
    SET,
    SINGLE,
    SINGLE_NODE,
    STANDARD,
    TRI,
    UNIFORM,
    UNSET,
)
import mesh
import regionToolset
import math


SOURCE_ROOT = os.environ.get(
    "MECHCUBE_LEGACY_GENERATOR_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "legacy_generators"),
)
FAMILY_CONFIG = {
    "NoHoles_EC": {
        "source": r"edge_crack_cases\parameterized_edge_angled_crack_analysis.py",
        "kind": "EC",
        "random_holes": False,
    },
    "NoHoles_HC": {
        "source": r"hole_crack_cases\parameterized_hole_crack_analysis.py",
        "kind": "HC",
        "random_holes": False,
    },
    "NoHoles_IC": {
        "source": r"internal_crack_cases"
        r"\parameterized_internal_angled_crack_analysis.py",
        "kind": "IC",
        "random_holes": False,
    },
    "Holes_EC": {
        "source": r"edge_crack_cases_with_holes"
        r"\holes_parameterized_edge_angled_crack_analysis_with_random_holes.py",
        "kind": "EC",
        "random_holes": True,
    },
    "Holes_HC": {
        "source": r"hole_crack_cases_with_holes"
        r"\parameterized_hole_crack_with_holes_analysis.py",
        "kind": "HC",
        "random_holes": False,
    },
    "Holes_IC": {
        "source": r"internal_crack_cases_holes"
        r"\parameterized_internal_angled_crack_analysis_holes.py",
        "kind": "IC",
        "random_holes": False,
    },
}


def parse_arguments():
    # Abaqus passes arguments after "--" to the noGUI script. Reading the last
    # eight tokens also works across minor launcher variations.
    if len(sys.argv) < 9:
        raise SystemExit(
            "usage: abaqus cae noGUI=script.py -- "
            "FAMILY ANGLE LOAD LENGTH MESH_TAG MESH_SIZE RNG_SEED OUTPUT_DIR"
        )
    family, angle, load, length, mesh_tag, mesh_size, rng_seed, output_dir = (
        sys.argv[-8:]
    )
    if family not in FAMILY_CONFIG:
        raise SystemExit("Unknown family: " + family)
    return {
        "family": family,
        "angle": int(float(angle)),
        "load": int(float(load)),
        "length": int(float(length)),
        "mesh_tag": mesh_tag,
        "mesh_size": float(mesh_size),
        "rng_seed": int(rng_seed),
        "output_dir": os.path.abspath(output_dir),
    }


def load_module(case):
    config = FAMILY_CONFIG[case["family"]]
    source_path = os.path.join(SOURCE_ROOT, config["source"])
    module_name = "legacy_{}_{}_{}_{}".format(
        case["family"].lower(),
        case["angle"],
        case["load"],
        case["length"],
    )
    if config["kind"] == "IC":
        # Abaqus mask strings encode transient GUI entity indices. At exactly
        # 45 degrees the geometry is equivalent but the vertex order changes,
        # so the archived hard-coded crack-tip masks select an empty sequence.
        # Select the physical endpoints already computed by the source instead.
        with open(source_path, "r", encoding="utf-8") as stream:
            source = stream.read()
        replacements = {
            "verts1 = v1.getSequenceFromMask(mask=('[#4000 ]', ), )":
                "verts1 = v1.findAt(((crack_left_end[0], crack_left_end[1], 0.0),))",
            "verts1 = v1.getSequenceFromMask(mask=('[#2 ]', ), )":
                "verts1 = v1.findAt(((crack_right_end[0], crack_right_end[1], 0.0),))",
            "verts1 = v1.getSequenceFromMask(mask=('[#4000000 ]', ), )":
                "verts1 = v1.findAt(((crack_left_end[0], crack_left_end[1], 0.0),))",
            "verts1 = v1.getSequenceFromMask(mask=('[#400000 ]', ), )":
                "verts1 = v1.findAt(((crack_right_end[0], crack_right_end[1], 0.0),))",
        }
        replacement_count = 0
        for old, new in replacements.items():
            if old in source:
                source = source.replace(old, new)
                replacement_count += 1
        if replacement_count < 2:
            raise RuntimeError("Expected IC crack-tip masks were not found")
        module = types.ModuleType(module_name)
        module.__file__ = source_path
        exec(compile(source, source_path, "exec"), module.__dict__)
    else:
        spec = importlib.util.spec_from_file_location(module_name, source_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    if config["random_holes"]:
        # This legacy source contains Unicode arrows in two diagnostic messages.
        # Abaqus/CAE inherits a non-UTF-8 Windows locale, so replace only its
        # module-level print function with an ASCII-safe equivalent.
        def ascii_safe_print(*args, **kwargs):
            safe_args = [
                str(value).encode("ascii", "replace").decode("ascii")
                for value in args
            ]
            builtins.print(*safe_args, **kwargs)

        module.print = ascii_safe_print
    if config["random_holes"]:
        # The original generator leaves rng_seed=None. Seeding its imported
        # random module here makes the new benchmark geometry deterministic and
        # identical across coarse/reference/fine builds.
        module.random.seed(case["rng_seed"])
    return module


def invoke_legacy_geometry(case, module, model_name, legacy_job_name, output_dir):
    kind = FAMILY_CONFIG[case["family"]]["kind"]
    try:
        if kind == "EC":
            module.create_edge_angled_crack_model(
                case["length"],
                case["load"],
                case["angle"],
                model_name,
                legacy_job_name,
            )
        elif kind == "HC":
            module.create_crack_model(
                case["angle"],
                case["load"],
                case["length"],
                model_name,
            )
        elif kind == "IC":
            module.create_internal_angled_crack_model(
                case["angle"],
                case["length"],
                case["load"],
                model_name,
                legacy_job_name,
            )
        else:
            raise RuntimeError("Unsupported family kind: " + kind)
    except Exception as error:
        # EC/IC legacy functions submit from inside the geometry builder. In
        # noGUI that subprocess can fail after model construction. Preserve the
        # completed model and replace its job; propagate genuine build failures.
        error_text = repr(error)
        with open(
            os.path.join(output_dir, "legacy_exception_{}.log".format(model_name)),
            "w",
        ) as stream:
            stream.write(traceback.format_exc())
        if model_name not in mdb.models:
            raise
        if "FileNotFoundError" not in error_text and "No such file" not in error_text:
            raise
        print("LEGACY_SUBMIT_SKIPPED {}".format(repr(error)))


def delete_jobs_for_model(model_name):
    for job_name in list(mdb.jobs.keys()):
        if mdb.jobs[job_name].model == model_name:
            del mdb.jobs[job_name]


def point_segment_distance(point, start, end):
    px, py = point
    ax, ay = start
    bx, by = end
    abx = bx - ax
    aby = by - ay
    denominator = abx * abx + aby * aby
    if denominator <= 0.0:
        return math.hypot(px - ax, py - ay)
    fraction = ((px - ax) * abx + (py - ay) * aby) / denominator
    fraction = max(0.0, min(1.0, fraction))
    closest = (ax + fraction * abx, ay + fraction * aby)
    return math.hypot(px - closest[0], py - closest[1])


def repair_random_holes_edge_crack(model, case):
    """Rebuild Holes_EC seam/contour regions without topology masks.

    The legacy random-hole generator selects the seam, crack front and crack
    tip with masks recorded before holes were partitioned.  Those masks change
    meaning with every stochastic topology, so jobs can solve without any K
    history.  Re-identify the entities from physical coordinates instead.
    """
    if case["family"] != "Holes_EC":
        return None

    angle_rad = math.radians(float(case["angle"]))
    direction = (math.cos(angle_rad), math.sin(angle_rad))
    start = (-100.0, 0.0)
    tip = (
        start[0] + float(case["length"]) * direction[0],
        start[1] + float(case["length"]) * direction[1],
    )
    assembly = model.rootAssembly
    instance = assembly.instances["Part-1-1"]

    # Remove contour requests before replacing the invalid legacy crack object.
    for request_name in list(model.historyOutputRequests.keys()):
        request = model.historyOutputRequests[request_name]
        if getattr(request, "contourIntegral", ""):
            del model.historyOutputRequests[request_name]
    cracks = assembly.engineeringFeatures.cracks
    for crack_name in list(cracks.keys()):
        del cracks[crack_name]

    # The legacy post-hole mask can assign a seam to an arbitrary hole edge.
    # Remove every existing seam assignment before selecting the physical crack
    # line; otherwise duplicated free nodes appear on a random hole boundary.
    try:
        assembly.engineeringFeatures.deleteSeam(
            regions=regionToolset.Region(edges=instance.edges)
        )
    except Exception as error:
        print("LEGACY_SEAM_DELETE_NOTE {}".format(repr(error)))

    seam_edges = []
    for edge in instance.edges:
        try:
            point = edge.pointOn[0]
        except Exception:
            continue
        xy = (float(point[0]), float(point[1]))
        if point_segment_distance(xy, start, tip) > 1.0e-5:
            continue
        # The plate's left boundary has a representative point at the crack
        # mouth and must not be mistaken for the crack seam.
        if math.hypot(xy[0] - start[0], xy[1] - start[1]) < 1.0e-5:
            continue
        # Ignore any degenerate entity exactly at the tip, but retain all crack
        # segments split by the two circular refinement rings.
        if math.hypot(xy[0] - tip[0], xy[1] - tip[1]) < 1.0e-7:
            continue
        seam_edges.append(edge)
    if not seam_edges:
        raise RuntimeError("Coordinate-based Holes_EC seam selection found no edges")
    print(
        "CORRECTED_HOLES_EC_SEAM edge_count={} points={}".format(
            len(seam_edges),
            [tuple(float(value) for value in edge.pointOn[0][:2]) for edge in seam_edges],
        )
    )
    seam_probe_arguments = tuple(
        ((float(edge.pointOn[0][0]), float(edge.pointOn[0][1]), 0.0),)
        for edge in seam_edges
    )
    seam_edge_sequence = instance.edges.findAt(*seam_probe_arguments)
    seam_region = regionToolset.Region(edges=seam_edge_sequence)
    try:
        assembly.engineeringFeatures.assignSeam(regions=seam_region)
    except Exception as error:
        # Some or all correctly selected edges may already carry the legacy
        # seam. Continue only for that harmless duplicate-assignment case.
        print("CORRECTED_SEAM_ASSIGNMENT_NOTE {}".format(repr(error)))

    tip_vertices = instance.vertices.findAt(((tip[0], tip[1], 0.0),))
    if len(tip_vertices) != 1:
        raise RuntimeError(
            "Expected one Holes_EC crack-tip vertex, found {}".format(
                len(tip_vertices)
            )
        )
    # Abaqus' working legacy EC definition uses the innermost ring face just
    # behind the tip and to one side of the seam as the 2D crack-front region.
    # Probe that physical face directly; random holes are excluded from a 6 mm
    # no-go radius and cannot change this selection.
    normal = (-direction[1], direction[0])
    front_probe = (
        tip[0] - 1.0 * direction[0] + 0.25 * normal[0],
        tip[1] - 1.0 * direction[1] + 0.25 * normal[1],
        0.0,
    )
    front_faces = instance.faces.findAt((front_probe,))
    if len(front_faces) != 1:
        raise RuntimeError(
            "Expected one Holes_EC crack-front face, found {}".format(
                len(front_faces)
            )
        )
    crack_front = regionToolset.Region(faces=front_faces)
    crack_tip = regionToolset.Region(vertices=tip_vertices)
    assembly.engineeringFeatures.ContourIntegral(
        name="Crack-1",
        symmetric=OFF,
        crackFront=crack_front,
        crackTip=crack_tip,
        extensionDirectionMethod=Q_VECTORS,
        qVectors=(
            (
                (0.0, 0.0, 0.0),
                (direction[0], direction[1], 0.0),
            ),
        ),
        midNodePosition=0.25,
        collapsedElementAtTip=SINGLE_NODE,
    )
    model.HistoryOutputRequest(
        name="H-Output-K-Corrected",
        createStepName="Step-1",
        contourIntegral="Crack-1",
        contourType=K_FACTORS,
        sectionPoints=DEFAULT,
        rebar=EXCLUDE,
        numberOfContours=4,
    )

    # Rebuild the far-field traction from physical boundary coordinates. The
    # legacy [#41] mask can otherwise apply pressure to a random hole edge,
    # placing surface loads inside the contour domain and destroying path
    # independence.
    for load_name in list(model.loads.keys()):
        del model.loads[load_name]
    for surface_name in list(assembly.surfaces.keys()):
        del assembly.surfaces[surface_name]
    traction_edges = []
    for edge in instance.edges:
        try:
            point = edge.pointOn[0]
        except Exception:
            continue
        if abs(abs(float(point[1])) - 150.0) <= 1.0e-5:
            traction_edges.append(edge)
    if len(traction_edges) != 2:
        raise RuntimeError(
            "Expected two top/bottom Holes_EC traction edges, found {}".format(
                len(traction_edges)
            )
        )
    top_edge = max(traction_edges, key=lambda edge: float(edge.pointOn[0][1]))
    bottom_edge = min(traction_edges, key=lambda edge: float(edge.pointOn[0][1]))
    top_sequence = instance.edges.findAt(
        ((float(top_edge.pointOn[0][0]), float(top_edge.pointOn[0][1]), 0.0),)
    )
    bottom_sequence = instance.edges.findAt(
        ((float(bottom_edge.pointOn[0][0]), float(bottom_edge.pointOn[0][1]), 0.0),)
    )
    top_surface = assembly.Surface(
        name="CorrectedTopTractionSurface", side1Edges=top_sequence
    )
    bottom_surface = assembly.Surface(
        name="CorrectedBottomTractionSurface", side1Edges=bottom_sequence
    )
    model.SurfaceTraction(
        name="Load-Top-Corrected",
        createStepName="Step-1",
        region=top_surface,
        distributionType=UNIFORM,
        field="",
        magnitude=float(case["load"]),
        traction=GENERAL,
        follower=OFF,
        directionVector=((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    )
    model.SurfaceTraction(
        name="Load-Bottom-Corrected",
        createStepName="Step-1",
        region=bottom_surface,
        distributionType=UNIFORM,
        field="",
        magnitude=float(case["load"]),
        traction=GENERAL,
        follower=OFF,
        directionVector=((0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    )
    annulus_probe = (
        tip[0] - 3.0 * direction[0] + 0.25 * normal[0],
        tip[1] - 3.0 * direction[1] + 0.25 * normal[1],
        0.0,
    )
    annulus_faces = instance.faces.findAt((annulus_probe,))
    assembly.setMeshControls(regions=front_faces, elemShape=TRI)
    assembly.setMeshControls(
        regions=annulus_faces, elemShape=QUAD, algorithm=MEDIAL_AXIS
    )
    return {
        "seam_edge_count": len(seam_edges),
        "tip": tip,
        "direction": direction,
        "front_probe": front_probe,
        "front_face_point": tuple(
            float(value) for value in front_faces[0].pointOn[0]
        ),
        "annulus_probe": annulus_probe,
        "annulus_face_point": tuple(
            float(value) for value in annulus_faces[0].pointOn[0]
        ),
        "traction_edge_count": len(traction_edges),
    }


def rebuild_remote_traction(model, case):
    """Apply the same physical top/bottom tensile traction to every family.

    The legacy scripts use GUI-recorded edge masks. Those masks are not a
    controlled definition after topology changes, so the validation campaign
    resolves the two remote boundaries from their y coordinates.
    """
    assembly = model.rootAssembly
    instance = assembly.instances["Part-1-1"]
    for load_name in list(model.loads.keys()):
        del model.loads[load_name]
    for surface_name in list(assembly.surfaces.keys()):
        del assembly.surfaces[surface_name]

    traction_edges = []
    for edge in instance.edges:
        try:
            point = edge.pointOn[0]
        except Exception:
            continue
        if abs(abs(float(point[1])) - 150.0) <= 1.0e-5:
            traction_edges.append(edge)
    if len(traction_edges) != 2:
        raise RuntimeError(
            "Expected two physical top/bottom traction edges, found {}".format(
                len(traction_edges)
            )
        )
    top_edge = max(traction_edges, key=lambda edge: float(edge.pointOn[0][1]))
    bottom_edge = min(traction_edges, key=lambda edge: float(edge.pointOn[0][1]))
    top_sequence = instance.edges.findAt(
        ((float(top_edge.pointOn[0][0]), float(top_edge.pointOn[0][1]), 0.0),)
    )
    bottom_sequence = instance.edges.findAt(
        ((float(bottom_edge.pointOn[0][0]), float(bottom_edge.pointOn[0][1]), 0.0),)
    )
    top_surface = assembly.Surface(
        name="ControlledTopTractionSurface", side1Edges=top_sequence
    )
    bottom_surface = assembly.Surface(
        name="ControlledBottomTractionSurface", side1Edges=bottom_sequence
    )
    for name, surface, direction in (
        ("ControlledTopTraction", top_surface, (0.0, 1.0, 0.0)),
        ("ControlledBottomTraction", bottom_surface, (0.0, -1.0, 0.0)),
    ):
        model.SurfaceTraction(
            name=name,
            createStepName="Step-1",
            region=surface,
            distributionType=UNIFORM,
            field="",
            magnitude=float(case["load"]),
            traction=GENERAL,
            follower=OFF,
            directionVector=((0.0, 0.0, 0.0), direction),
        )
    return {
        "definition": "coordinate-resolved equal outward top/bottom traction",
        "magnitude_mpa": float(case["load"]),
        "edge_count": len(traction_edges),
    }


def crack_tip_coordinates(case):
    angle = math.radians(float(case["angle"]))
    length = float(case["length"])
    kind = FAMILY_CONFIG[case["family"]]["kind"]
    if kind == "EC":
        return [(-100.0 + length * math.cos(angle), length * math.sin(angle))]
    if kind == "HC":
        radius = 15.0 + length
        return [(-radius * math.cos(angle), radius * math.sin(angle))]
    if kind == "IC":
        return [
            (-length * math.cos(angle), length * math.sin(angle)),
            (length * math.cos(angle), -length * math.sin(angle)),
        ]
    raise RuntimeError("Unsupported family kind: " + kind)


def minimum_tip_nodal_spacings(instance, tips):
    spacings = []
    for tip in tips:
        distances = []
        for node in instance.nodes:
            distance = math.hypot(
                float(node.coordinates[0]) - tip[0],
                float(node.coordinates[1]) - tip[1],
            )
            # Seam duplication can create distinct node labels at coordinates
            # that differ only by floating-point sketch tolerance. Exclude
            # those coincident tip nodes from the physical spacing measure.
            if distance > 1.0e-4:
                distances.append(distance)
        spacings.append(min(distances) if distances else None)
    return spacings


def main():
    case = parse_arguments()
    os.makedirs(case["output_dir"], exist_ok=True)
    family_token = case["family"].lower()
    case_token = "{}_a{}_l{}_c{}".format(
        family_token,
        case["angle"],
        case["load"],
        case["length"],
    )
    model_name = "Corrected_{}_{}".format(case_token, case["mesh_tag"])
    job_name = "fe_{}_{}".format(case_token, case["mesh_tag"])
    legacy_job_name = "legacy_" + job_name

    module = load_module(case)
    invoke_legacy_geometry(
        case, module, model_name, legacy_job_name, case["output_dir"]
    )
    delete_jobs_for_model(model_name)

    model = mdb.models[model_name]
    topology_repair = repair_random_holes_edge_crack(model, case)
    controlled_traction = rebuild_remote_traction(model, case)
    contour_requests = [
        request
        for request in model.historyOutputRequests.values()
        if getattr(request, "contourIntegral", "")
    ]
    if not contour_requests:
        raise RuntimeError("Legacy geometry has no contour-integral history request")
    assembly = model.rootAssembly
    instance = assembly.instances["Part-1-1"]
    instances = (instance,)

    # Random-hole partitioning can create faces after the legacy section set was
    # defined. Reassign the existing solid section to every surviving face at
    # assembly level so no elements are left without material properties.
    section_names = list(model.sections.keys())
    if not section_names:
        raise RuntimeError("Legacy model has no section definition")
    part = model.parts["Part-1"]
    all_faces = part.Set(name="CorrectedAllFaces", faces=part.faces)
    part.SectionAssignment(
        region=all_faces,
        sectionName=section_names[0],
        offset=0.0,
        offsetType=MIDDLE_SURFACE,
        offsetField="",
        thicknessAssignment=FROM_SECTION,
    )
    assembly.regenerate()

    bottom_left = instance.vertices.findAt(((-100.0, -150.0, 0.0),))
    top_left = instance.vertices.findAt(((-100.0, 150.0, 0.0),))
    model.DisplacementBC(
        name="BC-RigidTranslation",
        createStepName="Initial",
        region=regionToolset.Region(vertices=bottom_left),
        u1=SET,
        u2=SET,
        ur3=UNSET,
    )
    model.DisplacementBC(
        name="BC-RigidRotation",
        createStepName="Initial",
        region=regionToolset.Region(vertices=top_left),
        u1=SET,
        u2=UNSET,
        ur3=UNSET,
    )

    assembly.deleteMesh(regions=instances)
    quadratic_quad = mesh.ElemType(elemCode=CPS8R, elemLibrary=STANDARD)
    quadratic_tri = mesh.ElemType(elemCode=CPS6M, elemLibrary=STANDARD)
    assembly.setElementType(
        regions=(instance.faces,),
        elemTypes=(quadratic_quad, quadratic_tri),
    )
    # Keep the crack-tip rings topologically comparable across global seed
    # sizes. Without an explicit quad control Abaqus changes some fine meshes
    # to true CPS6M triangles, which can produce internally converged but
    # physically spurious K-factor contours. Degenerate CPS8R crack-tip
    # elements are retained by the all-quad medial-axis mesh.
    assembly.setMeshControls(
        regions=instance.faces,
        elemShape=QUAD,
        algorithm=MEDIAL_AXIS,
    )
    assembly.seedPartInstance(
        regions=instances,
        size=case["mesh_size"],
        deviationFactor=0.1,
        minSizeFactor=0.1,
    )
    assembly.generateMesh(regions=instances)

    tip_coordinates = crack_tip_coordinates(case)
    tip_nodal_spacings = minimum_tip_nodal_spacings(instance, tip_coordinates)

    type_counts = {}
    for element in instance.elements:
        element_type = str(element.type)
        type_counts[element_type] = type_counts.get(element_type, 0) + 1
    if "CPS4R" in type_counts:
        raise RuntimeError("Linear elements remain: " + str(type_counts))
    if "CPS6M" in type_counts:
        raise RuntimeError(
            "True triangular elements remain in crack mesh: " + str(type_counts)
        )
    if not any(name in type_counts for name in ("CPS8R", "CPS6M")):
        raise RuntimeError("Quadratic mesh assignment failed: " + str(type_counts))

    mdb.Job(
        name=job_name,
        model=model_name,
        type=ANALYSIS,
        memory=90,
        memoryUnits=PERCENTAGE,
        getMemoryFromAnalysis=True,
        explicitPrecision=SINGLE,
        nodalOutputPrecision=SINGLE,
        echoPrint=OFF,
        modelPrint=OFF,
        contactPrint=OFF,
        historyPrint=OFF,
        numCpus=1,
        numGPUs=0,
    )

    previous_directory = os.getcwd()
    try:
        os.chdir(case["output_dir"])
        mdb.jobs[job_name].writeInput(consistencyChecking=OFF)
    finally:
        os.chdir(previous_directory)

    summary = dict(case)
    summary.update(
        {
            "model_name": model_name,
            "job_name": job_name,
            "element_types": type_counts,
            "element_count": len(instance.elements),
            "node_count": len(instance.nodes),
            "crack_tip_coordinates_mm": tip_coordinates,
            "minimum_tip_nodal_spacings_mm": tip_nodal_spacings,
            "minimum_relevant_tip_dimension_mm": min(tip_nodal_spacings),
            "tip_partition_radii_mm": [2.0, 4.0],
            "controlled_traction": controlled_traction,
            "input_path": os.path.join(case["output_dir"], job_name + ".inp"),
            "topology_repair": topology_repair,
        }
    )
    summary_path = os.path.join(case["output_dir"], job_name + "_build.json")
    with open(summary_path, "w") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
