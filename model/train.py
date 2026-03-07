import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from models import BFRegressionModel

#####TODO - Add real dataset loading and preprocessing###

class FakeBodyDataset(Dataset):
    def __init__(self, num_samples: int = 64):
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        front = torch.randn(2, 224, 224)
        side = torch.randn(2, 224, 224)
        bf_percent = torch.rand(1) * 40.0
        return front, side, bf_percent

def train_one_epoch(model, dataloader, optimizer, loss_fn, device):
    model.train()
    running_loss = 0.0
    for front, side, target in dataloader:
        front = front.to(device)
        side = side.to(device)
        target = target.to(device).squeeze(1)

        optimizer.zero_grad()
        preds = model(front, side)
        loss = loss_fn(preds, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * front.size(0)

    return running_loss / len(dataloader.dataset)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BFRegressionModel().to(device)

    dataset = FakeBodyDataset(num_samples=128)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    loss_fn = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(3):
        avg_loss = train_one_epoch(model, dataloader, optimizer, loss_fn, device)
        print(f"Epoch {epoch+1}: MAE={avg_loss:.4f}")

    import os
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/bf_model_fake.pt")

if __name__ == "__main__":
    main()
