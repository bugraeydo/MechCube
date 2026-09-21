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


def create_edge_angled_crack_model(crack_length, load_value, angle_deg, model_name, job_name):
    part_name = 'Part-1'
    material_name = 'Material-1'
    section_name = 'Section-1'
    sheet_size = 300.0

    # Plate dimensions
    rect_point1 = (-100.0, 150.0)
    rect_point2 = (100.0, -150.0)

    # Masks from reference script
    partition_face_mask = ('[#1 ]',)
    section_assignment_mask = ('[#7 ]',)
    mesh_seed_size = 2

    # Crack parameters
    angle_rad = math.radians(angle_deg)
    crack_line_start_orig = (-100, 0.0)
    crack_line_end_x = crack_line_start_orig[0] + crack_length * math.cos(angle_rad)
    crack_line_end_y = crack_line_start_orig[1] + crack_length * math.sin(angle_rad)
    crack_line_start = crack_line_start_orig
    crack_line_end = (crack_line_end_x, crack_line_end_y)
    circle_center = crack_line_end
    circle_radius_1 = 2
    circle_radius_2 = 4

    # Create Model
    mdb.Model(name=model_name, modelType=STANDARD_EXPLICIT)

    # Create Sketch for the Part
    s = mdb.models[model_name].ConstrainedSketch(name='__profile__', sheetSize=sheet_size)
    s.rectangle(point1=rect_point1, point2=rect_point2)

    # Create Part from Sketch
    p = mdb.models[model_name].Part(name=part_name, dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    p.BaseShell(sketch=s)
    s.unsetPrimaryObject()
    del mdb.models[model_name].sketches['__profile__']
    p = mdb.models[model_name].parts[part_name]
    f, e, d1 = p.faces, p.edges, p.datums

    # Create Crack and Circles Sketch
    t = p.MakeSketchTransform(sketchPlane=f[0], sketchPlaneSide=SIDE1, origin=(0.0, 0.0, 0.0))
    s1 = mdb.models[model_name].ConstrainedSketch(name='__profile__', sheetSize=141.0, gridSpacing=3.52, transform=t)
    p.projectReferencesOntoSketch(sketch=s1, filter=COPLANAR_EDGES)

    # Draw the angled crack line
    crack_line = s1.Line(point1=crack_line_start, point2=crack_line_end)

    # Apply constraints
    geo_entities = s1.geometry
    vert_entities = s1.vertices
    s1.PerpendicularConstraint(entity1=geo_entities[crack_line.id], entity2=geo_entities[6], addUndoState=False)
    s1.CoincidentConstraint(entity1=vert_entities[4], entity2=geo_entities[crack_line.id], addUndoState=False)
    s1.EqualDistanceConstraint(entity1=s1.vertices[1], entity2=s1.vertices[2], midpoint=s1.vertices[4], addUndoState=False)

    # Draw circles
    circle_point1 = (circle_center[0] + circle_radius_1 * math.cos(angle_rad + math.pi/2), 
                    circle_center[1] + circle_radius_1 * math.sin(angle_rad + math.pi/2))
    circle_point2 = (circle_center[0] + circle_radius_2 * math.cos(angle_rad + math.pi/2), 
                    circle_center[1] + circle_radius_2 * math.sin(angle_rad + math.pi/2))
    s1.CircleByCenterPerimeter(center=circle_center, point1=circle_point1)
    s1.CircleByCenterPerimeter(center=circle_center, point1=circle_point2)

    # Partition
    p.PartitionFaceBySketch(faces=f.getSequenceFromMask(mask=partition_face_mask), sketch=s1)
    s1.unsetPrimaryObject()
    del mdb.models[model_name].sketches['__profile__']

    # Material and Section
    mdb.models[model_name].Material(name=material_name)
    mdb.models[model_name].materials[material_name].Elastic(table=((210000.0, 0.27),))
    mdb.models[model_name].HomogeneousSolidSection(name=section_name, material=material_name, thickness=None)
    region = p.Set(faces=f.getSequenceFromMask(mask=section_assignment_mask), name='Set-1')
    p.SectionAssignment(region=region, sectionName=section_name, offset=0.0, offsetType=MIDDLE_SURFACE, offsetField='', thicknessAssignment=FROM_SECTION)

    # Assembly
    a1 = mdb.models[model_name].rootAssembly
    a1.DatumCsysByDefault(CARTESIAN)
    a1.Instance(name='Part-1-1', part=p, dependent=OFF)

    # Step
    mdb.models[model_name].StaticStep(name='Step-1', previous='Initial')

    # Seam
    a = mdb.models[model_name].rootAssembly
    e1 = a.instances['Part-1-1'].edges
    edges1 = e1.getSequenceFromMask(mask=('[#904 ]', ), )
    pickedRegions = a.Set(edges=edges1, name='Set-1')
    a.engineeringFeatures.assignSeam(regions=pickedRegions)

    # Contour Integral
    f1 = a.instances['Part-1-1'].faces
    faces1 = f1.getSequenceFromMask(mask=('[#2 ]', ), )
    crackFront = regionToolset.Region(faces=faces1)
    v1 = a.instances['Part-1-1'].vertices
    verts1 = v1.getSequenceFromMask(mask=('[#100 ]', ), )
    crackTip = regionToolset.Region(vertices=verts1)
    a.engineeringFeatures.ContourIntegral(name='Crack-1', symmetric=OFF,
        crackFront=crackFront, crackTip=crackTip,
        extensionDirectionMethod=Q_VECTORS, qVectors=(((0.0, 0.0, 0.0), (math.cos(angle_rad), math.sin(angle_rad), 0.0)), ),
        midNodePosition=0.25, collapsedElementAtTip=SINGLE_NODE)

    # History Output
    mdb.models[model_name].historyOutputRequests['H-Output-1'].setValues(
        contourIntegral='Crack-1', sectionPoints=DEFAULT, rebar=EXCLUDE, numberOfContours=4, contourType=K_FACTORS)
    mdb.models[model_name].HistoryOutputRequest(name='H-Output-2',
        createStepName='Step-1', contourIntegral='Crack-1', sectionPoints=DEFAULT, rebar=EXCLUDE, numberOfContours=4)

    # Load
    s1 = a.instances['Part-1-1'].edges
    side1Edges1 = s1.getSequenceFromMask(mask=('[#41 ]', ), )
    region = a.Surface(side1Edges=side1Edges1, name='Surf-1')
    mdb.models[model_name].Pressure(name='Load-1', createStepName='Step-1',
        region=region, distributionType=UNIFORM, field='', magnitude=-load_value, amplitude=UNSET)

    # Mesh controls
    f1 = a.instances['Part-1-1'].faces
    pickedRegions = f1.getSequenceFromMask(mask=('[#2 ]', ), )
    a.setMeshControls(regions=pickedRegions, elemShape=TRI)
    f1 = a.instances['Part-1-1'].faces
    pickedRegions = f1.getSequenceFromMask(mask=('[#5 ]', ), )
    a.setMeshControls(regions=pickedRegions, elemShape=QUAD, algorithm=MEDIAL_AXIS)
    partInstances =(a.instances['Part-1-1'], )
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

def main():
    # Define parameter ranges
    loads = list(range(10, 11)) 
    crack_lengths = list(range(10, 11,1)) 
    angles = list(range(0, 61, 30)) 
    
    # Generate and submit jobs for all combinations
    for load in loads:
        for crack_length in crack_lengths:
            for angle in angles:
                model_name = 'Model_EC_angle{}_load{}_length{}'.format(angle, load, crack_length)
                job_name = 'EC_angle{}_load{}_length{}'.format(angle, load, crack_length)
                create_edge_angled_crack_model(crack_length, load, angle, model_name, job_name)
                                # Clean up temporary files after job completion
                cleanup_job_files(job_name)
                print('Completed and cleaned up job: {}'.format(job_name))




if __name__ == '__main__':
    main() 