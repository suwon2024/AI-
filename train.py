import numpy as np
import pandas as pd
import pickle

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model.mlp import  HybridGraphEncoderMLP

from src.dataset import PatchGraphDataset

def prepare_dataloaders(csv_path, batch_size=1024, test_size=0.1, random_state=42):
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
        
    train_dataset = TensorDataset(torch.FloatTensor(X_train_scaled), torch.FloatTensor(Y_train_scaled))
    val_dataset = TensorDataset(torch.FloatTensor(X_val_scaled), torch.FloatTensor(Y_val_scaled))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, scaler_X, scaler_Y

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

def train(data_path , epochs=500, batch_size=1024, lr=0.001):
    print(f"[INFO] 1. 데이터 경로 설정: {data_path}")
    
    train_loader, val_loader, scaler_X, scaler_Y = prepare_patch_dataloaders(data_path, batch_size, k_neighbors=32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] 학습 디바이스: {device}")

    model = HybridGraphEncoderMLP().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"[INFO] 총 {epochs} Epoch 동안 AI 모델 학습을 시작합니다...")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                predictions = model(batch_X)
                loss = criterion(predictions, batch_y)
                val_loss += loss.item()
                
        if (epoch + 1) % 5 == 0 or epoch == 0:
            avg_train = train_loss / len(train_loader)
            avg_val = val_loss / len(val_loader)
            print(f"Epoch [{epoch+1:03d}/{epochs}] | Train Loss(MSE): {avg_train:.6f} | Val Loss(MSE): {avg_val:.6f}")

    print("[INFO] 학습 완료!")

    model_save_path = "springback_surrogate_model_500epoch.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"[INFO] 학습된 AI 모델 가중치 저장 완료: {model_save_path}")

    scaler_save_path = "scalers_500epoch.pkl"
    with open(scaler_save_path, "wb") as f:
        pickle.dump({'scaler_X': scaler_X, 'scaler_Y': scaler_Y}, f)
    print(f"[INFO] 데이터 스케일러 저장 완료: {scaler_save_path}")

if __name__ == "__main__":
    train(
        data_path="/data/20260327_delta_dataset.csv",
        epochs=500, 
        batch_size=1024, 
        lr=0.001
    )