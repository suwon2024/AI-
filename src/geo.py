import numpy as np
import pandas as pd
import os
# from scipy.spatial import KDTree
from OCCUtils.Topology import Topo
from OCCUtils.face import Face
from OCCUtils.Common import minimum_distance
from OCC.Core.gp import gp_Pnt, gp_Dir, gp_Lin, gp_Vec

from OCCUtils.Construct import make_vertex
from OCCUtils.Common import minimum_distance, intersect_shape_by_line
from OCCUtils.Common import center_boundingbox
from OCC.Core.IntCurvesFace import IntCurvesFace_ShapeIntersector

from OCC.Core.BRepBndLib import brepbndlib_Add
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepIntCurveSurface import BRepIntCurveSurface_Inter

from OCCUtils.STEP_load import load_step

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape

def sample_points_and_normals(shape, u_samples=32, v_samples=32):
    """
    Topo와 Face 클래스를 활용한 포인트 및 법선 벡터 샘플링
    
    :param shape: 샘플링할 원본 모델(TopoDS_Shape)
    :param u_samples: U 방향 샘플링 개수
    :param v_samples: V 방향 샘플링 개수
    :return: (pts, normals) 형태의 Numpy 배열 튜플
    """
    points = []
    normals = []
    

    topo_shape = Topo(shape)
    
    for occ_face in topo_shape.faces():

        face_obj = Face(occ_face)
        
        u_min, u_max, v_min, v_max = face_obj.domain()
        
        u_vals = np.linspace(u_min, u_max, u_samples)
        v_vals = np.linspace(v_min, v_max, v_samples)
        
        for u in u_vals:
            for v in v_vals:

                if not face_obj.on_trimmed(u, v):
                    continue
                
                try:
                    norm = face_obj.DiffGeom.normal(u, v)
                    
                    pnt = face_obj.parameter_to_point(u, v)
                    
                    points.append([pnt.X(), pnt.Y(), pnt.Z()])
                    normals.append([norm.X(), norm.Y(), norm.Z()])
                    
                except ValueError:
                    continue
                    
    return np.array(points), np.array(normals)

def calculate_delta(before_pts, before_normals, after_shape):
    """ 
    NullObject 발생 시 최근접(Nearest) 거리로 대체
    """
    deltas = []
    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(after_shape, 1e-6)
    
    total = len(before_pts)
    miss_count = 0 
    error_count = 0 # C++ 에러 발생 횟수 카운트
    MAX_DIST = 1e6 
    
    print(f"[INFO] 총 {total}개 포인트 변형량 계산 시작...")
    
    for i, (p, n) in enumerate(zip(before_pts, before_normals)):
        if (i + 1) % 10000 == 0:
            print(f" -> 진행 중: {i + 1} / {total} ({(i + 1) / total * 100:.1f}%)")
            
        if np.linalg.norm(n) < 1e-6:
            deltas.append([0.0, 0.0, 0.0])
            continue
            
        pnt = gp_Pnt(float(p[0]), float(p[1]), float(p[2]))
        dir_vec = gp_Dir(float(n[0]), float(n[1]), float(n[2]))
        ray = gp_Lin(pnt, dir_vec)
        
        hit_success = False
        
        try:
            intersector.Perform(ray, -MAX_DIST, MAX_DIST)
            if intersector.IsDone() and intersector.NbPnt() > 0:
                hit_success = True
        except RuntimeError:
            error_count += 1
            hit_success = False
            
        if hit_success:
            hit_pnt = intersector.Pnt(1)
            dx = hit_pnt.X() - p[0]
            dy = hit_pnt.Y() - p[1]
            dz = hit_pnt.Z() - p[2]
            deltas.append([dx, dy, dz])
        else:
            miss_count += 1
            vertex = BRepBuilderAPI_MakeVertex(pnt).Shape()
            extrema = BRepExtrema_DistShapeShape(vertex, after_shape)
            extrema.Perform()
            
            if extrema.IsDone() and extrema.NbSolution() > 0:
                nearest_pnt = extrema.PointOnShape2(1)
                dx = nearest_pnt.X() - p[0]
                dy = nearest_pnt.Y() - p[1]
                dz = nearest_pnt.Z() - p[2]
                deltas.append([dx, dy, dz])
            else:
                deltas.append([0.0, 0.0, 0.0])
                
    print("\n[INFO] 변형량 계산 완료!")
    print(f" - C++ 기하학 에러 우회: {error_count}개")
    print(f" - 외곽 수축으로 인한 최근접점 대체: {miss_count}개")
    
    return np.array(deltas)


def process_batch_to_single_csv(file_pairs, output_csv_path):
    all_dataframes = []
    
    for file_id, (before_path, after_path) in enumerate(file_pairs):
        print(f"[{file_id+1}/{len(file_pairs)}] 데이터 처리 중: {before_path} ...")
        
        shape_before = load_step(before_path)
        shape_after = load_step(after_path)
        
        before_pts, before_normals = sample_points_and_normals(shape_before)
        
        deltas = calculate_delta(before_pts, before_normals, shape_after)
        
        center_pnt = center_boundingbox(shape_before)
        cx, cy, cz = center_pnt.X(), center_pnt.Y(), center_pnt.Z()
        centered_pts = before_pts - np.array([cx, cy, cz])
        
        df = pd.DataFrame({
            'file_id': file_id,               
            'x': centered_pts[:, 0],
            'y': centered_pts[:, 1],
            'z': centered_pts[:, 2],
            'nx': before_normals[:, 0],
            'ny': before_normals[:, 1],
            'nz': before_normals[:, 2],
            'dx': deltas[:, 0],   
            'dy': deltas[:, 1],   
            'dz': deltas[:, 2]   	               
        })
        
        all_dataframes.append(df)
        
    final_df = pd.concat(all_dataframes, ignore_index=True)
    
    final_df.to_csv(output_csv_path, index=False)
    print(f"완료! 총 {len(final_df)}개의 포인트가 {output_csv_path}에 저장되었습니다.")
    
    return final_df

    