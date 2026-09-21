# -*- coding: utf-8 -*-

from abaqus import *
from abaqusConstants import *
import section
import regionToolset
import part
import material
import assembly
import step
import interaction
import load
import mesh
import job
import sketch
import visualization
import xyPlot
import displayGroupOdbToolset as dgo
import connectorBehavior
from odbAccess import openOdb
import numpy as np
import os
from abaqus import session
import math
import glob
import random

# =========================================================
# Utilities
# =========================================================

def cleanup_job_files(job_name):
    """Delete temporary files for a completed job"""
    extensions = ['.com', '.prt', '.sim', '.inp', '.log', '.sta', '.msg', '.rpy', '.res', '.ipm']
    for ext in extensions:
        for file in glob.glob(job_name + ext):
            try:
                os.remove(file)
                print('Deleted file: {}'.format(file))
            except Exception as e:
                print('Error deleting file {}: {}'.format(file, str(e)))

def dist_point_to_segment(px, py, ax, ay, bx, by):
    """Distance from point P to segment AB."""
    apx, apy = px - ax, py - ay
    abx, aby = bx - ax, by - ay
    ab2 = abx*abx + aby*aby
    if ab2 == 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (apx*abx + apy*aby) / ab2))
    cx, cy = ax + t*abx, ay + t*aby
    return math.hypot(px - cx, py - cy)

def inside_plate(px, py, x_min, x_max, y_min, y_max, r, margin=0.0):
    """Check the circle (px,py,r) fully lies inside the rectangular plate."""
    return (px - r - margin >= x_min and px + r + margin <= x_max and
            py - r - margin >= y_min and py + r + margin <= y_max)

# =========================================================
# Random holes for 2D shell: Partition + Remove Faces
# =========================================================

def add_random_holes(mdb, model_name, part_name,
                     plate_bounds,      # (x_min,x_max,y_min,y_max)
                     crack_seg,         # (x1,y1,x2,y2)
                     crack_tip,         # (cx,cy)
                     angle_rad,
                     no_go_tip_R,
                     n_holes_range=(3, 6),
                     r_range=(1.5, 3.5),
                     min_gap_crack=3.0,
                     min_gap_between=2.0,
                     local_box=(50.0, 40.0),
                     max_trials=800,
                     seed=None):
    """
    Create circular holes near the crack on a 2D shell by:
      1) Partitioning the plate face with circle sketches
      2) Removing the circular faces to leave true holes
    Guards ensure circles are inside plate, away from the crack segment/tip, and non-overlapping.
    """
    if seed is not None:
        random.seed(seed)

    x_min, x_max, y_min, y_max = plate_bounds
    ax, ay, bx, by = crack_seg
    tx, ty = crack_tip

    # Unit vectors along / perpendicular to crack direction
    ux, uy = math.cos(angle_rad), math.sin(angle_rad)
    vx, vy = -uy, ux  # +90°
    L_forward, L_perp = local_box

    n_holes = random.randint(n_holes_range[0], n_holes_range[1])
    holes = []
    trials = 0

    while len(holes) < n_holes and trials < max_trials:
        trials += 1
        s = random.uniform(5.0, L_forward)      # forward from tip along crack
        t = random.uniform(-L_perp, L_perp)     # lateral
        cx = tx + s*ux + t*vx
        cy = ty + s*uy + t*vy
        r  = random.uniform(r_range[0], r_range[1])

        # Guards
        if not inside_plate(cx, cy, x_min, x_max, y_min, y_max, r, margin=0.5):
            continue
        if dist_point_to_segment(cx, cy, ax, ay, bx, by) < (r + min_gap_crack):
            continue
        if math.hypot(cx - tx, cy - ty) < (r + no_go_tip_R):
            continue
        if any(math.hypot(cx - px, cy - py) < (r + pr + min_gap_between) for (px, py, pr) in holes):
            continue

        holes.append((cx, cy, r))

    if not holes:
        print('[Holes] No valid hole found; skipping.')
        return

    # --- Partition the face by sketching all circles at once ---
    p = mdb.models[model_name].parts[part_name]
    f = p.faces
    tform = p.MakeSketchTransform(sketchPlane=f[0], sketchPlaneSide=SIDE1, origin=(0.0, 0.0, 0.0))
    sH = mdb.models[model_name].ConstrainedSketch(name='__holes__', sheetSize=400.0, transform=tform)
    p.projectReferencesOntoSketch(sketch=sH, filter=COPLANAR_EDGES)

    for (cx, cy, r) in holes:
        sH.CircleByCenterPerimeter(center=(cx, cy), point1=(cx + r, cy))

    p.PartitionFaceBySketch(faces=f, sketch=sH)
    sH.unsetPrimaryObject()
    del mdb.models[model_name].sketches['__holes__']

    # --- Robust pick of the circular faces and remove them ---
    picked = []
    for (cx, cy, r) in holes:
        face_obj = None
        # 1) try center
        try:
            face_obj = p.faces.findAt(((cx, cy, 0.0),))
        except:
            face_obj = None
        # 2) progressively larger boxes
        if face_obj is None:
            for k in (0.6, 0.9, 1.2):
                bb = p.faces.getByBoundingBox(cx - k*r, cy - k*r, -1.0, cx + k*r, cy + k*r, 1.0)
                if len(bb) == 1:
                    face_obj = bb[0]
                    break
                elif len(bb) > 1:
                    try:
                        face_obj = sorted(bb, key=lambda ff: ff.getSize())[0]
                    except:
                        face_obj = bb[0]
                    break
        if face_obj is None:
            print('[Holes] WARN: could not locate circular face at (%.3f, %.3f); skipping.' % (cx, cy))
        else:
            picked.append(face_obj)

    if not picked:
        print('[Holes] No circular faces picked → nothing to remove.')
        return

    # de-duplicate by label and pass as tuple
    uniq = {}
    for fobj in picked:
        try:
            uniq[fobj.label] = fobj
        except AttributeError:
            pass
    face_list = tuple(uniq.values())
    if len(face_list) == 0:
        print('[Holes] No entities after dedupe → skip RemoveFaces.')
        return

    p.RemoveFaces(faceList=face_list, deleteCells=False)
    print('[Holes] Created %d holes.' % len(face_list))

# =========================================================
# Core model builder
# =========================================================

def create_edge_angled_crack_model(crack_length, load_value, angle_deg, model_name, job_name):
    part_name = 'Part-1'
    material_name = 'Material-1'
    section_name = 'Section-1'
    sheet_size = 300.0

    # Plate dimensions
    rect_point1 = (-100.0, 150.0)
    rect_point2 = (100.0, -150.0)
    plate_bounds = (rect_point1[0], rect_point2[0], rect_point2[1], rect_point1[1])  # (xmin,xmax,ymin,ymax)

    # Masks from your original script
    partition_face_mask = ('[#1 ]',)
    section_assignment_mask = ('[#7 ]',)
    mesh_seed_size = 2.0

    # Crack parameters
    angle_rad = math.radians(angle_deg)
    crack_line_start_orig = (-100.0, 0.0)
    crack_line_end_x = crack_line_start_orig[0] + crack_length * math.cos(angle_rad)
    crack_line_end_y = crack_line_start_orig[1] + crack_length * math.sin(angle_rad)
    crack_line_start = crack_line_start_orig
    crack_line_end = (crack_line_end_x, crack_line_end_y)
    circle_center = crack_line_end
    circle_radius_1 = 2.0
    circle_radius_2 = 4.0   # outer ring used as "no-go" anchor

    # --- Hole parameters (tune as needed) ---
    n_holes_range = (3, 6)          # min/max holes
    hole_radius_range = (1.5, 3.5)  # [mm]
    min_gap_crack = 3.0             # clearance to crack segment [mm]
    min_gap_between = 2.0           # clearance between holes [mm]
    no_go_tip_R = circle_radius_2 + 2.0  # stay outside the outer ring + buffer
    local_box = (50.0, 40.0)        # (forward along crack, ±perp) window [mm]
    rng_seed = None                 # set int for reproducible sampling

    # Model
    mdb.Model(name=model_name, modelType=STANDARD_EXPLICIT)

    # Plate sketch
    s = mdb.models[model_name].ConstrainedSketch(name='__profile__', sheetSize=sheet_size)
    s.rectangle(point1=rect_point1, point2=rect_point2)

    # Part
    p = mdb.models[model_name].Part(name=part_name, dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    p.BaseShell(sketch=s)
    s.unsetPrimaryObject()
    del mdb.models[model_name].sketches['__profile__']
    p = mdb.models[model_name].parts[part_name]
    f, e, d1 = p.faces, p.edges, p.datums

    # Crack + tip rings
    t = p.MakeSketchTransform(sketchPlane=f[0], sketchPlaneSide=SIDE1, origin=(0.0, 0.0, 0.0))
    s1 = mdb.models[model_name].ConstrainedSketch(name='__profile__', sheetSize=141.0, gridSpacing=3.52, transform=t)
    p.projectReferencesOntoSketch(sketch=s1, filter=COPLANAR_EDGES)

    crack_line = s1.Line(point1=crack_line_start, point2=crack_line_end)

    # Best-effort constraints (safe if they fail)
    try:
        geo_entities = s1.geometry
        vert_entities = s1.vertices
        s1.PerpendicularConstraint(entity1=geo_entities[crack_line.id], entity2=geo_entities[6], addUndoState=False)
        s1.CoincidentConstraint(entity1=vert_entities[4], entity2=geo_entities[crack_line.id], addUndoState=False)
        s1.EqualDistanceConstraint(entity1=s1.vertices[1], entity2=s1.vertices[2], midpoint=s1.vertices[4], addUndoState=False)
    except Exception:
        pass

    angle_perp = angle_rad + math.pi/2.0
    circle_point1 = (circle_center[0] + circle_radius_1 * math.cos(angle_perp),
                     circle_center[1] + circle_radius_1 * math.sin(angle_perp))
    circle_point2 = (circle_center[0] + circle_radius_2 * math.cos(angle_perp),
                     circle_center[1] + circle_radius_2 * math.sin(angle_perp))
    s1.CircleByCenterPerimeter(center=circle_center, point1=circle_point1)
    s1.CircleByCenterPerimeter(center=circle_center, point1=circle_point2)

    p.PartitionFaceBySketch(faces=f.getSequenceFromMask(mask=partition_face_mask), sketch=s1)
    s1.unsetPrimaryObject()
    del mdb.models[model_name].sketches['__profile__']

    # ---- Add random holes (partition + remove faces) ----
    add_random_holes(
        mdb=mdb,
        model_name=model_name,
        part_name=part_name,
        plate_bounds=plate_bounds,
        crack_seg=(crack_line_start[0], crack_line_start[1], crack_line_end[0], crack_line_end[1]),
        crack_tip=(circle_center[0], circle_center[1]),
        angle_rad=angle_rad,
        no_go_tip_R=no_go_tip_R,
        n_holes_range=n_holes_range,
        r_range=hole_radius_range,
        min_gap_crack=min_gap_crack,
        min_gap_between=min_gap_between,
        local_box=local_box,
        max_trials=800,
        seed=rng_seed
    )

    # Material & Section
    mdb.models[model_name].Material(name=material_name)
    mdb.models[model_name].materials[material_name].Elastic(table=((210000.0, 0.27),))
    mdb.models[model_name].HomogeneousSolidSection(name=section_name, material=material_name, thickness=None)
    region = p.Set(faces=f.getSequenceFromMask(mask=('#7',) if isinstance(section_assignment_mask, str) else section_assignment_mask), name='Set-1')
    p.SectionAssignment(region=region, sectionName=section_name, offset=0.0, offsetType=MIDDLE_SURFACE,
                        offsetField='', thicknessAssignment=FROM_SECTION)

    # Assembly
    a1 = mdb.models[model_name].rootAssembly
    a1.DatumCsysByDefault(CARTESIAN)
    a1.Instance(name='Part-1-1', part=p, dependent=OFF)

    # Step
    mdb.models[model_name].StaticStep(name='Step-1', previous='Initial')

    # Seam (select edges at the crack; original mask retained)
    a = mdb.models[model_name].rootAssembly
    e1 = a.instances['Part-1-1'].edges
    edges1 = e1.getSequenceFromMask(mask=('[#904 ]',), )
    pickedRegions = a.Set(edges=edges1, name='Set-1')
    a.engineeringFeatures.assignSeam(regions=pickedRegions)

    # Contour Integral
    f1 = a.instances['Part-1-1'].faces
    faces1 = f1.getSequenceFromMask(mask=('[#2 ]',), )
    crackFront = regionToolset.Region(faces=faces1)
    v1 = a.instances['Part-1-1'].vertices
    verts1 = v1.getSequenceFromMask(mask=('[#100 ]',), )
    crackTip = regionToolset.Region(vertices=verts1)
    a.engineeringFeatures.ContourIntegral(name='Crack-1', symmetric=OFF,
        crackFront=crackFront, crackTip=crackTip,
        extensionDirectionMethod=Q_VECTORS,
        qVectors=(((0.0, 0.0, 0.0), (math.cos(angle_rad), math.sin(angle_rad), 0.0)), ),
        midNodePosition=0.25, collapsedElementAtTip=SINGLE_NODE)

    # History Output (K factors, 4 contours)
    mdb.models[model_name].historyOutputRequests['H-Output-1'].setValues(
        contourIntegral='Crack-1', sectionPoints=DEFAULT, rebar=EXCLUDE, numberOfContours=4, contourType=K_FACTORS)
    mdb.models[model_name].HistoryOutputRequest(name='H-Output-2',
        createStepName='Step-1', contourIntegral='Crack-1', sectionPoints=DEFAULT, rebar=EXCLUDE, numberOfContours=4)

    # Load (pressure on masked edges)
    s1 = a.instances['Part-1-1'].edges
    side1Edges1 = s1.getSequenceFromMask(mask=('[#41 ]',), )
    region = a.Surface(side1Edges=side1Edges1, name='Surf-1')
    mdb.models[model_name].Pressure(name='Load-1', createStepName='Step-1',
        region=region, distributionType=UNIFORM, field='', magnitude=-load_value, amplitude=UNSET)

    # Mesh controls
    f1 = a.instances['Part-1-1'].faces
    pickedRegions = f1.getSequenceFromMask(mask=('[#2 ]',), )
    a.setMeshControls(regions=pickedRegions, elemShape=TRI)
    f1 = a.instances['Part-1-1'].faces
    pickedRegions = f1.getSequenceFromMask(mask=('[#5 ]',), )
    a.setMeshControls(regions=pickedRegions, elemShape=QUAD, algorithm=MEDIAL_AXIS)

    partInstances = (a.instances['Part-1-1'],)
    a.seedPartInstance(regions=partInstances, size=mesh_seed_size, deviationFactor=0.1, minSizeFactor=0.1)
    a.generateMesh(regions=partInstances)

    # Job
    mdb.Job(name=job_name, model=model_name, description='', type=ANALYSIS,
        atTime=None, waitMinutes=0, waitHours=0, queue=None, memory=90,
        memoryUnits=PERCENTAGE, getMemoryFromAnalysis=True,
        explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE, echoPrint=OFF,
        modelPrint=OFF, contactPrint=OFF, historyPrint=OFF, userSubroutine='',
        scratch='', resultsFormat=ODB, multiprocessingMode=DEFAULT, numCpus=1,
        numGPUs=0)
    mdb.jobs[job_name].submit(consistencyChecking=OFF)
    mdb.jobs[job_name].waitForCompletion()
    print('Completed job: {}'.format(job_name))

# =========================================================
# Driver
# =========================================================

def main():
    # Parameter ranges
    loads = list(range(1, 31))
    crack_lengths = list(range(18, 19, 1))
    angles = list(range(2, 3, 1))

    for load in loads:
        for crack_length in crack_lengths:
            for angle in angles:
                model_name = 'Model_EC_angle{}_load{}_length{}'.format(angle, load, crack_length)
                job_name = 'EC_angle{}_load{}_length{}'.format(angle, load, crack_length)
                create_edge_angled_crack_model(crack_length, load, angle, model_name, job_name)
                cleanup_job_files(job_name)
                print('Completed and cleaned up job: {}'.format(job_name))

if __name__ == '__main__':
    main()
