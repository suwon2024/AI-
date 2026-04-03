import streamlit as st
import numpy as np
import torch
import pickle
import os
import tempfile
import io
import plotly.graph_objects as go
from scipy.spatial import cKDTree


from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopoDS import topods
from OCC.Core.BRep import BRep_Tool

from src.model.mlp import HybridGraphEncoderMLP
from src.geo import sample_points_and_normals, center_boundingbox
from OCCUtils.STEP_load import load_step


st.set_page_config(page_title="Springback AI 해석", layout="wide")
st.title("🚀 스프링백 역보정 AI 해석")

@st.cache_resource
def load_ai_assets():
    from config_parser import load_config
    config = load_config()
    model_path = config['paths']['model_pth']
    scaler_path = config['paths']['model_pkl']

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = HybridGraphEncoderMLP().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    with open(scaler_path, "rb") as f:
        scalers = pickle.load(f)
        
    return model, scalers, device

def get_step_mesh_trace(shape, color='dimgrey', opacity=0.8):
    # 형상을 삼각형(Mesh)으로 쪼개기 (해상도 0.5)
    mesh = BRepMesh_IncrementalMesh(shape, 0.5) 
    mesh.Perform()

    vertices, triangles = [], []
    vertex_offset = 0

    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = topods.Face(explorer.Current())
        location = face.Location()
        triangulation = BRep_Tool.Triangulation(face, location)

        if triangulation:
            for i in range(1, triangulation.NbNodes() + 1):
                p = triangulation.Node(i) 
                p.Transform(location.Transformation())
                vertices.append([p.X(), p.Y(), p.Z()])

            for i in range(1, triangulation.NbTriangles() + 1):
                t = triangulation.Triangle(i) 
                n1, n2, n3 = t.Get() 
                if face.Orientation() == 1: # 면이 뒤집혀 있는 경우
                    triangles.append([n1 - 1 + vertex_offset, n3 - 1 + vertex_offset, n2 - 1 + vertex_offset])
                else:
                    triangles.append([n1 - 1 + vertex_offset, n2 - 1 + vertex_offset, n3 - 1 + vertex_offset])
            
            vertex_offset += triangulation.NbNodes()
            
        explorer.Next()

    vertices = np.array(vertices)
    triangles = np.array(triangles)

    if len(vertices) == 0:
        return None

    # Plotly 3D 솔리드 메쉬(Mesh3d) 레이어 생성
    trace = go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=triangles[:, 0], j=triangles[:, 1], k=triangles[:, 2],
        color=color, opacity=opacity,
        name='원본 CAD 형상',
        lighting=dict(ambient=0.5, diffuse=0.8, roughness=0.1, specular=0.5, fresnel=0.2)
    )
    return trace

# 모델 로드 실행
model, scalers, device = load_ai_assets()


# 사이드바 (파일 업로드 및 실행)
st.sidebar.header("📁 데이터 업로드")
uploaded_file = st.sidebar.file_uploader("보정 전 STEP 파일 업로드 (.step, .stp)", type=["step", "stp"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".step") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    st.sidebar.success("파일 업로드 완료!")
    
    if st.sidebar.button("⚙️ AI 역보정 실행", type="primary"):
        with st.spinner("STEP 파일을 분석하고 AI가 역보정 값을 계산 중입니다... (약 10~30초)"):
            
            shape_before = load_step(tmp_file_path)
                
            pts, normals = sample_points_and_normals(shape_before)
            center_pnt = center_boundingbox(shape_before)
            cx, cy, cz = center_pnt.X(), center_pnt.Y(), center_pnt.Z()
            centered_pts = pts - np.array([cx, cy, cz])
            
            X_features = np.hstack([centered_pts, normals])
            X_scaled = scalers['scaler_X'].transform(X_features)
            
            # KD-Tree 패치(Patch) 생성 
            tree = cKDTree(X_scaled[:, :3])
            distances, neighbor_indices = tree.query(X_scaled[:, :3], k=32)
            X_patches = X_scaled[neighbor_indices]
            
			# 추론 모드 
            predicted_scaled_list = []
            batch_size = 4096
            with torch.no_grad():
                for i in range(0, len(X_patches), batch_size):
                    batch_patches = X_patches[i : i+batch_size]
                    X_tensor = torch.tensor(batch_patches, dtype=torch.float32).to(device)
                    predicted_scaled_list.append(model(X_tensor).cpu().numpy())
            predicted_scaled = np.vstack(predicted_scaled_list)
            
            predicted_deltas = scalers['scaler_Y'].inverse_transform(predicted_scaled)
            error_norms = np.linalg.norm(predicted_deltas, axis=1)
            compensated_pts = pts - predicted_deltas
            
            st.success("✅ AI 예측 및 역보정 완료!")
            
			# 시각화 시작 
            st.markdown("---")
            st.markdown("### 📊 통합 3D 역보정 분석 화면")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("총 포인트 개수", f"{len(pts):,} 개")
            col2.metric("최대 편차 (Max Error)", f"{np.max(error_norms):.4f} mm")
            col3.metric("평균 편차 (Mean Error)", f"{np.mean(error_norms):.4f} mm")
            
            fig_combined = go.Figure()

            trace_original = get_step_mesh_trace(shape_before, color='silver', opacity=0.4)
            if trace_original:
                fig_combined.add_trace(trace_original)

            # 역보정 컬러맵 점군 레이어 추가 (렌더링 부하 줄이기 위해 다운샘플링)
            step_size = max(1, len(compensated_pts) // 30000)
            vis_pts = compensated_pts[::step_size]
            vis_errors = error_norms[::step_size]
            
            trace_compensated = go.Scatter3d(
                x=vis_pts[:, 0], y=vis_pts[:, 1], z=vis_pts[:, 2],
                mode='markers',
                marker=dict(
                    size=2.5,
                    color=vis_errors,        
                    colorscale='Jet',        
                    colorbar=dict(title="스프링백<br>편차 (mm)"),
                    opacity=0.9
                ),
                name='역보정 컬러맵'
            )
            fig_combined.add_trace(trace_compensated)


            fig_combined.update_layout(
                scene=dict(aspectmode='data'), 
                margin=dict(l=0, r=0, b=0, t=0), 
                height=700,
                legend=dict(yanchor="top", y=0.9, xanchor="left", x=0.1)
            )

            st.plotly_chart(fig_combined, use_container_width=True)

            st.markdown("---")
            st.markdown("### 💾 결과물 다운로드 (CAD 연동용)")
            st.info("역설계 모듈(CATIA DSE 등)에 삽입할 원본 해상도(100%)의 XYZ 파일을 다운로드하세요.")
            
            xyz_io = io.BytesIO()
            np.savetxt(xyz_io, compensated_pts, fmt='%.6f', delimiter=' ')
            
            st.download_button(
                label="📥 고정밀 역보정 데이터 다운로드 (.xyz)",
                data=xyz_io.getvalue(),
                file_name="AI_compensated_mold.xyz",
                mime="text/plain"
            )
            
            os.remove(tmp_file_path)

else:
    st.info("👈 좌측 사이드바에서 STEP 파일을 업로드해 주세요.")