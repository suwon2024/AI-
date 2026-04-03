import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.spatial import cKDTree
import pickle

class PatchGraphDataset(Dataset):
    def __init__(self, X_features, Y_targets, k_neighbors=32):
        """
        X_features: [N, 6] 차원의 스케일링된 입력 데이터 (x, y, z, nx, ny, nz)
        Y_targets: [N, 3] 차원의 스케일링된 정답 데이터 (dx, dy, dz)
        """
        self.X = torch.FloatTensor(X_features)
        self.Y = torch.FloatTensor(Y_targets)
        self.k = k_neighbors
        
        print(f"(데이터 수: {len(X_features)}개)")
        tree = cKDTree(X_features[:, :3])
        
        print(f"[Dataset] 각 점마다 가장 가까운 이웃 {self.k}개 탐색 및 매핑 중...")
        distances, self.neighbor_indices = tree.query(X_features[:, :3], k=self.k)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # 중심점(idx)의 이웃 점 인덱스 32개 가져옴 
        nn_idx = self.neighbor_indices[idx]
        
        # Shape: [32, 6]
        patch_X = self.X[nn_idx] 
        
        # Shape: [3]
        target_Y = self.Y[idx]
        
        return patch_X, target_Y


def prepare_patch_dataloaders(csv_path, batch_size=1024, test_size=0.1, k_neighbors=32, random_state=42):
    print(f"[INFO] 데이터 로딩 중: {csv_path}")
    df = pd.read_csv(csv_path)

    X = df[['x', 'y', 'z', 'nx', 'ny', 'nz']].values
    Y = df[['dx', 'dy', 'dz']].values

    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=test_size, random_state=random_state)

    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    Y_train_scaled = scaler_Y.fit_transform(Y_train)

    X_val_scaled = scaler_X.transform(X_val)
    Y_val_scaled = scaler_Y.transform(Y_val)
        
    print("--- Train Dataset 준비 ---")
    train_dataset = PatchGraphDataset(X_train_scaled, Y_train_scaled, k_neighbors=k_neighbors)
    print("--- Validation Dataset 준비 ---")
    val_dataset = PatchGraphDataset(X_val_scaled, Y_val_scaled, k_neighbors=k_neighbors)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, scaler_X, scaler_Y