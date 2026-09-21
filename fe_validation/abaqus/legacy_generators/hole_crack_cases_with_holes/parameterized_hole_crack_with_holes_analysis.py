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

def create_crack_model(angle_deg, load_magnitude, crack_length, model_name):
    # Parameters
    part_name = 'Part-1'
    material_name = 'Material-1'
    section_name = 'Section-1'
    sheet_size = 300.0

    # Plate dimensions
    rect_point1 = (-100.0, 150.0)
    rect_point2 = (100.0, -150.0)

    # Central Hole Properties
    hole_radius = 15.0
    hole_center = (0.0, 0.0)

    # Crack parameters
    crack_y_center = 0.0                      # Middle of the plate
    crack_angle_rad = math.radians(angle_deg)
    crack_distance = crack_length + hole_radius  # from hole edge to crack tip

    # Crack start (on hole edge) and tip
    crack_left_start = (0.0, crack_y_center)
    crack_left_end = (-crack_distance * math.cos(crack_angle_rad),
                       crack_distance * math.sin(crack_angle_rad))

    # Tip rings
    circle_radius_1 = 2.0
    circle_radius_2 = 4.0
    circle_center_left = crack_left_end

    # Create Model
    mdb.Model(name=model_name, modelType=STANDARD_EXPLICIT)

    # Plate sketch
    s = mdb.models[model_name].ConstrainedSketch(name='profile', sheetSize=sheet_size)
    s.rectangle(point1=rect_point1, point2=rect_point2)

    # Part from sketch
    p = mdb.models[model_name].Part(name=part_name, dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    p.BaseShell(sketch=s)
    s.unsetPrimaryObject()
    del mdb.models[model_name].sketches['profile']
    p = mdb.models[model_name].parts[part_name]
    f, e, d1 = p.faces, p.edges, p.datums

    # Central hole (true cut)
    s1 = mdb.models[model_name].ConstrainedSketch(name='__profile__', sheetSize=700.0, gridSpacing=18.0)
    s1.setPrimaryObject(option=SUPERIMPOSE)
    p.projectReferencesOntoSketch(sketch=s1, filter=COPLANAR_EDGES)
    s1.CircleByCenterPerimeter(center=hole_center, point1=(hole_center[0] + hole_radius, hole_center[1]))
    p.Cut(sketch=s1)
    s1.unsetPrimaryObject()
    del mdb.models[model_name].sketches['__profile__']

    # Angled crack: partition by line
    t = p.MakeSketchTransform(sketchPlane=f[0], sketchPlaneSide=SIDE1, origin=(0.0, 0.0, 0.0))
    s = mdb.models[model_name].ConstrainedSketch(name='__profile__', sheetSize=700.0, gridSpacing=18.0, transform=t)
    s.setPrimaryObject(option=SUPERIMPOSE)
    p.projectReferencesOntoSketch(sketch=s, filter=COPLANAR_EDGES)
    s.Line(point1=crack_left_start, point2=crack_left_end)
    p.PartitionFaceBySketch(faces=f.getSequenceFromMask(mask=('[#1 ]',),), sketch=s)
    s.unsetPrimaryObject()
    del mdb.models[model_name].sketches['__profile__']

    # Tip rings: partition around crack tip
    t = p.MakeSketchTransform(sketchPlane=f[0], sketchPlaneSide=SIDE1, origin=(0.0, 0.0, 0.0))
    s1 = mdb.models[model_name].ConstrainedSketch(name='__profile__', sheetSize=700.0, gridSpacing=18.0, transform=t)
    s1.setPrimaryObject(option=SUPERIMPOSE)
    p.projectReferencesOntoSketch(sketch=s1, filter=COPLANAR_EDGES)
    s1.CircleByCenterPerimeter(center=circle_center_left,
                               point1=(circle_center_left[0], circle_center_left[1] + circle_radius_1))
    s1.CircleByCenterPerimeter(center=circle_center_left,
                               point1=(circle_center_left[0], circle_center_left[1] + circle_radius_2))
    p.PartitionFaceBySketch(faces=f.getSequenceFromMask(mask=('[#1 ]',),), sketch=s1)
    s1.unsetPrimaryObject()
    del mdb.models[model_name].sketches['__profile__']

    # ------------------------------------------------------------------
    # >>> Fixed “near-tip” holes (same logic as your edge-crack script)
    #     Two staggered rows relative to crack tip, then CUT.
    # ------------------------------------------------------------------
    sH = mdb.models[model_name].ConstrainedSketch(name='__profile__', sheetSize=700.0, gridSpacing=18.0)
    sH.setPrimaryObject(option=SUPERIMPOSE)
    p.projectReferencesOntoSketch(sketch=sH, filter=COPLANAR_EDGES)

    crack_tip_x, crack_tip_y = crack_left_end

    # Row 1 (closer to tip)
    sH.CircleByCenterPerimeter(center=(crack_tip_x - 5.0,  crack_tip_y + 10.0),
                               point1=(crack_tip_x - 5.0,  crack_tip_y + 13.0))
    sH.CircleByCenterPerimeter(center=(crack_tip_x - 15.0, crack_tip_y + 5.0),
                               point1=(crack_tip_x - 15.0, crack_tip_y + 8.0))
    sH.CircleByCenterPerimeter(center=(crack_tip_x - 25.0, crack_tip_y + 15.0),
                               point1=(crack_tip_x - 25.0, crack_tip_y + 18.0))

    # Row 2 (a bit further / below)
    sH.CircleByCenterPerimeter(center=(crack_tip_x - 10.0, crack_tip_y - 10.0),
                               point1=(crack_tip_x - 10.0, crack_tip_y - 7.0))
    sH.CircleByCenterPerimeter(center=(crack_tip_x - 20.0, crack_tip_y - 15.0),
                               point1=(crack_tip_x - 20.0, crack_tip_y - 12.0))
    sH.CircleByCenterPerimeter(center=(crack_tip_x - 30.0, crack_tip_y - 5.0),
                               point1=(crack_tip_x - 30.0, crack_tip_y - 2.0))

    p.Cut(sketch=sH)
    sH.unsetPrimaryObject()
    del mdb.models[model_name].sketches['__profile__']

    # ------------------------------------------------------------------

    # Material
    mdb.models[model_name].Material(name=material_name)
    mdb.models[model_name].materials[material_name].Elastic(table=((210000.0, 0.27),))
    mdb.models[model_name].HomogeneousSolidSection(name=section_name, material=material_name, thickness=None)
    faces = p.faces.getSequenceFromMask(mask=('[#7 ]',),)
    region = p.Set(faces=faces, name='Set-1')
    p.SectionAssignment(region=region, sectionName=section_name, offset=0.0,
                        offsetType=MIDDLE_SURFACE, offsetField='', thicknessAssignment=FROM_SECTION)

    # Assembly
    a = mdb.models[model_name].rootAssembly
    a.DatumCsysByDefault(CARTESIAN)
    a.Instance(name='Part-1-1', part=p, dependent=OFF)

    # Step
    mdb.models[model_name].StaticStep(name='Step-1', previous='Initial')

    # Crack setup (seam)
    e1 = a.instances['Part-1-1'].edges
    edges1 = e1.getSequenceFromMask(mask=('[#60040 ]', ), )
    # = e1.getSequenceFromMask(mask=('[#1804 ]',),)
    pickedRegions = a.Set(edges=edges1, name='Set-2')
    a.engineeringFeatures.assignSeam(regions=pickedRegions)


    e1 = a.instances['Part-1-1'].edges
    edges1 = e1.getSequenceFromMask(mask=('[#60040 ]', ), )
    pickedRegions = a.Set(edges=edges1, name='Set-5')
    mdb.models[model_name].rootAssembly.engineeringFeatures.assignSeam(
        regions=pickedRegions)

    # Contour integral
    f1 = a.instances['Part-1-1'].faces
    faces1 = f1.getSequenceFromMask(mask=('[#4 ]',),)
    crackFront = regionToolset.Region(faces=faces1)
    v1 = a.instances['Part-1-1'].vertices
    verts1 = v1.getSequenceFromMask(mask=('[#10000 ]', ), )
    #verts1 = v1.getSequenceFromMask(mask=('[#400 ]',),)
    crackTip = regionToolset.Region(vertices=verts1)
    a.engineeringFeatures.ContourIntegral(
        name='Crack-1', symmetric=OFF, crackFront=crackFront, crackTip=crackTip,
        extensionDirectionMethod=Q_VECTORS,
        qVectors=(((0.0, 0.0, 0.0), (-math.cos(crack_angle_rad), math.sin(crack_angle_rad), 0.0)),),
        midNodePosition=0.25, collapsedElementAtTip=SINGLE_NODE)


    # History output
    mdb.models[model_name].historyOutputRequests['H-Output-1'].setValues(
        contourIntegral='Crack-1', sectionPoints=DEFAULT, rebar=EXCLUDE, numberOfContours=4, contourType=K_FACTORS)

    # Load
    s1 = a.instances['Part-1-1'].edges
    side1Edges1 = s1.getSequenceFromMask(mask=('[#5 ]', ), )
    #side1Edges1 = s1.getSequenceFromMask(mask=('[#a0 ]',),)
    region = a.Surface(side1Edges=side1Edges1, name='Surf-1')
    mdb.models[model_name].Pressure(name='Load-1', createStepName='Step-1',
        region=region, distributionType=UNIFORM, field='', magnitude=-load_magnitude, amplitude=UNSET)


    # Mesh
    f1 = a.instances['Part-1-1'].faces
    pickedRegions = f1.getSequenceFromMask(mask=('[#4 ]',),)
    a.setMeshControls(regions=pickedRegions, elemShape=TRI)
    f1 = a.instances['Part-1-1'].faces
    pickedRegions = f1.getSequenceFromMask(mask=('[#3 ]',),)
    a.setMeshControls(regions=pickedRegions, elemShape=QUAD, algorithm=MEDIAL_AXIS)
    partInstances = (a.instances['Part-1-1'],)
    a.seedPartInstance(regions=partInstances, size=2.0, deviationFactor=0.1, minSizeFactor=0.1)
    a.generateMesh(regions=partInstances)

    # Job
    job_name = 'Holes_HC_angle{}_load{}_length{}'.format(angle_deg, load_magnitude, crack_length)
    mdb.Job(name=job_name, model=model_name, description='', type=ANALYSIS,
            atTime=None, waitMinutes=0, waitHours=0, queue=None, memory=90,
            memoryUnits=PERCENTAGE, getMemoryFromAnalysis=True,
            explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE, echoPrint=OFF,
            modelPrint=OFF, contactPrint=OFF, historyPrint=OFF, userSubroutine='',
            scratch='', resultsFormat=ODB, multiprocessingMode=DEFAULT, numCpus=1, numGPUs=0)
    return job_name

def main():
    loads = list(range(10, 11)) 
    crack_lengths = list(range(10, 11,1)) 
    angles = list(range(0, 1, 1)) 
    
    for angle in angles:
        for load in loads:
            for crack_length in crack_lengths:
                model_name = 'Model_HC_angle{}_load{}_length{}'.format(angle, load, crack_length)
                job_name = create_crack_model(angle, load, crack_length, model_name)
                mdb.jobs[job_name].submit(consistencyChecking=OFF)
                mdb.jobs[job_name].waitForCompletion()
                cleanup_job_files(job_name)
                print('Completed and cleaned up job: {}'.format(job_name))

if __name__ == "__main__":
    main()
