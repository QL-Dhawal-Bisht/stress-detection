import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import numpy as np

from src.data.wesad_loader import WESADDataset
from src.data.deap_loader import DEAPDataset
from src.data.combined_dataset import CombinedDataset
from src.models.fusion import FusionModel
from pathlib import Path


def preprocess_sensors(x):
    """
    Ensures x → [B, 8, T] for model input.
    - WESAD chest: already 8 channels
    - DEAP: 32 EEG channels → take first 8
    - If [B, T, C] → permute → [B, C, T]
    """
    # [B, T, C] → [B, C, T]
    if x.ndim == 3 and x.shape[2] > x.shape[1]:
        x = x.permute(0, 2, 1)

    # If 32 EEG channels → take first 8
    if x.shape[1] > 8:
        x = x[:, :8, :]

    return x


def train_model(model, train_loader, val_loader, optimizer, loss_fn, device, epochs):
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Training]")

        for sensors, label, _ in pbar:
            sensors = preprocess_sensors(sensors).to(device)
            label = label.to(device)

            optimizer.zero_grad()
            logits = model(sensors=sensors, face=None, audio=None)

            loss = loss_fn(logits, label)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})

        train_loss /= len(train_loader)

        # Validation loop
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            vbar = tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [Validation]")
            for sensors, label, _ in vbar:
                sensors = preprocess_sensors(sensors).to(device)
                label = label.to(device)

                logits = model(sensors=sensors, face=None, audio=None)
                loss = loss_fn(logits, label)
                val_loss += loss.item()

                _, predicted = torch.max(logits.data, 1)
                total += label.size(0)
                correct += (predicted == label).sum().item()
                vbar.set_postfix({"val_loss": loss.item()})

        val_loss /= len(val_loader)
        accuracy = 100 * correct / total

        print(f"Epoch {epoch}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {accuracy:.2f}%")

    return model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")
    print("🚀 Loading Datasets...")

    wesad = WESADDataset(data_dir="data/WESAD", sensor="chest", preload=True)
    deap = DEAPDataset(data_dir="data/DEAP", preload=True)

    dataset = CombinedDataset([wesad, deap])

    # Subject-aware split
    subject_ids = np.array([s for _, _, s in dataset])
    unique_subjects = np.unique(subject_ids)
    np.random.shuffle(unique_subjects)

    val_split = 0.2
    num_val_subjects = int(len(unique_subjects) * val_split)
    val_subjects = unique_subjects[:num_val_subjects]
    train_subjects = unique_subjects[num_val_subjects:]

    train_indices = [i for i, s in enumerate(subject_ids) if s in train_subjects]
    val_indices = [i for i, s in enumerate(subject_ids) if s in val_subjects]

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)


    print(f"✅ Total samples: {len(dataset)}")
    print(f"✅ Training samples: {len(train_dataset)}")
    print(f"✅ Validation samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    model = FusionModel(num_classes=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    EPOCHS = 3

    model = train_model(model, train_loader, val_loader, optimizer, loss_fn, device, EPOCHS)

    # ✅ Save trained fusion model
    save_path = Path("artifacts/fusion_model.pth")
    save_path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(model.state_dict(), save_path)
    print(f"✅ Training Complete! Model saved at {save_path}")


if __name__ == "__main__":
    main()