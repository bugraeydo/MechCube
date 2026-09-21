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


def cleanup_job_files(job_name):
    """Delete temporary files for a completed job"""
    extensions = ['.com', '.prt', '.sim', '.inp', '.log', '.sta', '.msg', '.rpy', '.res', '.ipm']
    for ext in extensions:
        file_pattern = job_name + ext
        for file in glob.glob(file_pattern):
            try:
                os.remove(file)
                print('Deleted file: {}'.format(file))
            except Exception as e:
                print('Error deleting file {}: {}'.format(file, str(e)))


def _add_near_tip_holes(p, model_name, tip_xy, t_hat, n_hat,
                        row1=[(-5.0, 10.0), (-15.0, 5.0), (-25.0, 15.0)],
                        row2=[(-10.0, -10.0), (-20.0, -15.0), (-30.0, -5.0)],
                        hole_r=[3.0, 3.0, 3.0]):
    """
    Add two staggered rows of circular holes near a given crack tip.
    Positions are defined in local (s, n) where:
      s: along -tip direction (negative is away from tip toward crack interior)
      n: normal offset (+ above, - below)
    t_hat, n_hat are unit vectors in global XY.
    """
    # Build all centers (global XY)
    centers = []
    for (s, n), r in zip(row1, hole_r):
        cx = tip_xy[0] + s * t_hat[0] + n * n_hat[0]
        cy = tip_xy[1] + s * t_hat[1] + n * n_hat[1]
        centers.append((cx, cy, r))
    for (s, n), r in zip(row2, hole_r):
        cx = tip_xy[0] + s * t_hat[0] + n * n_hat[0]
        cy = tip_xy[1] + s * t_hat[1] + n * n_hat[1]
        centers.append((cx, cy, r))

    # Sketch & cut the holes
    sH = mdb.models[model_name].ConstrainedSketch(name='__holes__', sheetSize=700.0, gridSpacing=18.0)
    sH.setPrimaryObject(option=SUPERIMPOSE)
    p.projectReferencesOntoSketch(sketch=sH, filter=COPLANAR_EDGES)

    for (cx, cy, r) in centers:
        # Use a vertical offset for point-on-circle; orientation doesn’t matter for circles
        sH.CircleByCenterPerimeter(center=(cx, cy), point1=(cx, cy + r))

    p.Cut(sketch=sH)
    sH.unsetPrimaryObject()
    del mdb.models[model_name].sketches['__holes__']


def create_internal_angled_crack_model(angle_deg, crack_length, load_value, model_name, job_name):
    part_name = 'Part-1'
    material_name = 'Material-1'
    section_name = 'Section-1'
    sheet_size = 300.0

    # Plate dimensions
    rect_point1 = (-100.0, 150.0)
    rect_point2 = (100.0, -150.0)

    # Crack parameters
    crack_y_center = 0.0
    angle_rad = math.radians(angle_deg)

    # Left & Right crack endpoints
    crack_left_start  = (0.0, crack_y_center)
    crack_left_end    = (-crack_length * math.cos(angle_rad),  crack_length * math.sin(angle_rad))
    crack_right_start = (0.0, crack_y_center)
    crack_right_end   = ( crack_length * math.cos(angle_rad), -crack_length * math.sin(angle_rad))

    # Near-tip concentric circles (for mesh/partition near tip)
    circle_radius_1 = 2.0
    circle_radius_2 = 4.0
    circle_center_left  = crack_left_end
    circle_center_right = crack_right_end

    # Create Model
    mdb.Model(name=model_name, modelType=STANDARD_EXPLICIT)

    # Base plate
    s = mdb.models[model_name].ConstrainedSketch(name='profile', sheetSize=sheet_size)
    s.rectangle(point1=rect_point1, point2=rect_point2)
    p = mdb.models[model_name].Part(name=part_name, dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    p.BaseShell(sketch=s)
    s.unsetPrimaryObject()
    del mdb.models[model_name].sketches['profile']
    p = mdb.models[model_name].parts[part_name]
    f, e, d1 = p.faces, p.edges, p.datums

    # Crack lines + near-tip rings in one partition sketch
    t = p.MakeSketchTransform(sketchPlane=f[0], sketchPlaneSide=SIDE1, origin=(0.0, 0.0, 0.0))
    s1 = mdb.models[model_name].ConstrainedSketch(name='crack_profile', sheetSize=141.0, gridSpacing=3.52, transform=t)
    p.projectReferencesOntoSketch(sketch=s1, filter=COPLANAR_EDGES)

    # Left crack
    s1.Line(point1=crack_left_start,  point2=crack_left_end)
    s1.CircleByCenterPerimeter(center=circle_center_left,
                               point1=(circle_center_left[0] + circle_radius_1 * math.cos(angle_rad + math.pi/2),
                                       circle_center_left[1] + circle_radius_1 * math.sin(angle_rad + math.pi/2)))
    s1.CircleByCenterPerimeter(center=circle_center_left,
                               point1=(circle_center_left[0] + circle_radius_2 * math.cos(angle_rad + math.pi/2),
                                       circle_center_left[1] + circle_radius_2 * math.sin(angle_rad + math.pi/2)))

    # Right crack
    s1.Line(point1=crack_right_start, point2=crack_right_end)
    s1.CircleByCenterPerimeter(center=circle_center_right,
                               point1=(circle_center_right[0] + circle_radius_1 * math.cos(angle_rad + math.pi/2),
                                       circle_center_right[1] + circle_radius_1 * math.sin(angle_rad + math.pi/2)))
    s1.CircleByCenterPerimeter(center=circle_center_right,
                               point1=(circle_center_right[0] + circle_radius_2 * math.cos(angle_rad + math.pi/2),
                                       circle_center_right[1] + circle_radius_2 * math.sin(angle_rad + math.pi/2)))

    p.PartitionFaceBySketch(faces=f.getSequenceFromMask(mask=('[#1 ]',)), sketch=s1)
    s1.unsetPrimaryObject()
    del mdb.models[model_name].sketches['crack_profile']

    # ------------------------------------------------------------------
    # >>> Add near-tip holes (two rows) around BOTH tips, like your first code
    # Define local frames for each tip:
    #   t_hat: from tip back toward center (origin)
    #   n_hat: rotate t_hat by +90 degrees = (-ty, tx)
    # ------------------------------------------------------------------
    # Left tip local frame
    t_hat_left = ( math.cos(angle_rad), -math.sin(angle_rad) )
    n_hat_left = ( -t_hat_left[1],      t_hat_left[0]       )  # (-ty, tx)

    # Right tip local frame
    t_hat_right = ( -math.cos(angle_rad),  math.sin(angle_rad) )
    n_hat_right = ( -t_hat_right[1],        t_hat_right[0]     )  # (-ty, tx)

    # Add holes near left tip
    _add_near_tip_holes(p, model_name, crack_left_end,  t_hat_left,  n_hat_left)

    # Add holes near right tip
    _add_near_tip_holes(p, model_name, crack_right_end, t_hat_right, n_hat_right)
    # ------------------------------------------------------------------

    # Material and Section
    mdb.models[model_name].Material(name=material_name)
    mdb.models[model_name].materials[material_name].Elastic(table=((210000.0, 0.27),))
    mdb.models[model_name].HomogeneousSolidSection(name=section_name, material=material_name, thickness=None)
    faces_all = p.faces[:]  # after cutting holes, assign section to all remaining faces
    region = p.Set(faces=faces_all, name='Set-1')
    p.SectionAssignment(region=region, sectionName=section_name, offset=0.0,
                        offsetType=MIDDLE_SURFACE, offsetField='', thicknessAssignment=FROM_SECTION)

    # Assembly
    a1 = mdb.models[model_name].rootAssembly
    a1.DatumCsysByDefault(CARTESIAN)
    a1.Instance(name='Part-1-1', part=p, dependent=OFF)

    # Step
    mdb.models[model_name].StaticStep(name='Step-1', previous='Initial')

    # Seam and Contour Integrals (kept your masks)
    a = mdb.models[model_name].rootAssembly
    e1 = a.instances['Part-1-1'].edges
    edges1 = e1.getSequenceFromMask(mask=('[#28000040 ]', ), )
    #edges1 = e1.getSequenceFromMask(mask=('[#280c9 ]', ), )
    pickedRegions = a.Set(edges=edges1, name='Set-1')
    mdb.models[model_name].rootAssembly.engineeringFeatures.assignSeam(regions=pickedRegions)


    f1 = a.instances['Part-1-1'].faces
    faces1 = f1.getSequenceFromMask(mask=('[#10 ]', ), )
    crackFront = regionToolset.Region(faces=faces1)
    v1 = a.instances['Part-1-1'].vertices
    verts1 = v1.getSequenceFromMask(mask=('[#4000000 ]', ), )
    #verts1 = v1.getSequenceFromMask(mask=('[#4000 ]', ), )
    crackTip = regionToolset.Region(vertices=verts1)
    a.engineeringFeatures.ContourIntegral(name='Crack-1', symmetric=OFF,
        crackFront=crackFront, crackTip=crackTip,
        extensionDirectionMethod=Q_VECTORS,
        qVectors=(((0.0, 0.0, 0.0), (-math.cos(angle_rad), math.sin(angle_rad), 0.0)), ),
        midNodePosition=0.25, collapsedElementAtTip=SINGLE_NODE)




    # Seam and Contour Integrals (kept your masks)
    a = mdb.models[model_name].rootAssembly
    e1 = a.instances['Part-1-1'].edges
    edges1 = e1.getSequenceFromMask(mask=('[#2400080 ]', ), )
    pickedRegions = a.Set(edges=edges1, name='Set-2')
    mdb.models[model_name].rootAssembly.engineeringFeatures.assignSeam(regions=pickedRegions)

    f1 = a.instances['Part-1-1'].faces
    faces1 = f1.getSequenceFromMask(mask=('[#2 ]', ), )
    #faces1 = f1.getSequenceFromMask(mask=('[#1 ]', ), )
    crackFront = regionToolset.Region(faces=faces1)
    v1 = a.instances['Part-1-1'].vertices
    verts1 = v1.getSequenceFromMask(mask=('[#400000 ]', ), )
    #verts1 = v1.getSequenceFromMask(mask=('[#2 ]', ), )
    crackTip = regionToolset.Region(vertices=verts1)
    a.engineeringFeatures.ContourIntegral(name='Crack-2', symmetric=OFF,
        crackFront=crackFront, crackTip=crackTip,
        extensionDirectionMethod=Q_VECTORS,
        qVectors=(((0.0, 0.0, 0.0), (math.cos(angle_rad), -math.sin(angle_rad), 0.0)), ),
        midNodePosition=0.25, collapsedElementAtTip=SINGLE_NODE)

    # History Output
    mdb.models[model_name].historyOutputRequests['H-Output-1'].setValues(
        contourIntegral='Crack-1', sectionPoints=DEFAULT, rebar=EXCLUDE, numberOfContours=4, contourType=K_FACTORS)
    mdb.models[model_name].HistoryOutputRequest(name='H-Output-2',
        createStepName='Step-1', contourIntegral='Crack-2', sectionPoints=DEFAULT,
        rebar=EXCLUDE, numberOfContours=4, contourType=K_FACTORS)

    # Load
    s1 = a1.instances['Part-1-1'].edges
    side1Edges1 = s1.getSequenceFromMask(mask=('[#5000 ]', ), )
    #side1Edges1 = s1.getSequenceFromMask(mask=('[#1400 ]', ), )
    region = a1.Surface(side1Edges=side1Edges1, name='Surf-1')
    mdb.models[model_name].Pressure(name='Load-1', createStepName='Step-1',
        region=region, distributionType=UNIFORM, field='', magnitude=-load_value, amplitude=UNSET)

    # Mesh controls
    f1 = a1.instances['Part-1-1'].faces
    pickedRegions = f1.getSequenceFromMask(mask=('[#12 ]', ), )
    #pickedRegions = f1.getSequenceFromMask(mask=('[#11 ]', ), )
    a1.setMeshControls(regions=pickedRegions, elemShape=TRI)
    f1 = a1.instances['Part-1-1'].faces
    pickedRegions = f1.getSequenceFromMask(mask=('[#d ]', ), )
    #pickedRegions = f1.getSequenceFromMask(mask=('[#e ]', ), )
    a1.setMeshControls(regions=pickedRegions, elemShape=QUAD, algorithm=MEDIAL_AXIS)
    partInstances = (a1.instances['Part-1-1'], )
    a1.seedPartInstance(regions=partInstances, size=2.0, deviationFactor=0.1, minSizeFactor=0.1)
    a1.generateMesh(regions=partInstances)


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


def main():
    # Define parameter ranges
    loads = list(range(10, 11))
    crack_lengths = list(range(10, 11, 1))
    angles = [a for a in range(0, 1, 1) if a != 45]


    # Generate and submit jobs for all combinations
    for angle in angles:
        for load in loads:
            for crack_length in crack_lengths:
                model_name = 'Model_IC_angle{}_load{}_length{}'.format(angle, load, crack_length)
                job_name   = 'Holes_IC_angle{}_load{}_length{}'.format(angle, load, crack_length)
                create_internal_angled_crack_model(angle, crack_length, load, model_name, job_name)
                cleanup_job_files(job_name)
                print('Completed and cleaned up job: {}'.format(job_name))


if __name__ == '__main__':
    main()
