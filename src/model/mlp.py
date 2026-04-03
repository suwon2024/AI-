import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn

class HybridGraphEncoderMLP(nn.Module):
    def __init__(self, k_neighbors=32):
        super(HybridGraphEncoderMLP, self).__init__()
        self.k = k_neighbors
        
        self.encoder = nn.Sequential(
            nn.Linear(6, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(6 + 256, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 3) # 최종 출력: dx, dy, dz
        )

    def forward(self, patch):

        B, K, C = patch.shape  # shape: [1024, 32, 6]
        
        center_point = patch[:, 0, :] # shape: [B, 6]
        
        x = patch.view(-1, C) 
        latent = self.encoder(x)
        latent = latent.view(B, K, -1) #  [B, K, 256]
        
        global_feature, _ = torch.max(latent, dim=1) # shape: [B, 256]
        
        fused = torch.cat([center_point, global_feature], dim=1) # shape: [B, 262]
        
        out = self.decoder(fused) # shape: [B, 3]
        
        return out
    
	
class SpringbackSurrogate(nn.Module):
    def __init__(self, input_dim=6, output_dim=3):
        super(SpringbackSurrogate, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            
            nn.Linear(128, output_dim) # dx, dy, dz 출력
        )

    def forward(self, x):
        return self.network(x)

