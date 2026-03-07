import torch
import torch.nn as nn
from .shared_encoder import SharedEncoder

class BFRegressionModel(nn.Module):
    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.encoder = SharedEncoder(embedding_dim=embedding_dim)
        self.fc1 = nn.Linear(2 * embedding_dim, 128)
        self.dropout = nn.Dropout(0.15)
        self.fc2 = nn.Linear(128, 32)
        self.fc_out = nn.Linear(32, 1)

    def forward(self, front, side):
        f_embed = self.encoder(front)
        s_embed = self.encoder(side)
        x = torch.cat([f_embed, s_embed], dim=1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.fc_out(x)
        return x.squeeze(1)
