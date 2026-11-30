import argparse
import json
import os
import random

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchaudio.datasets import SPEECHCOMMANDS

from src.data import FilteredAudioDataset
from src.model import CLASSES, AudioCNN

BATCH_SIZE = 32


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AudioCNN on Google Speech Commands")
    parser.add_argument("--classes", nargs="+", default=CLASSES, help="List of target classes")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=str, default="artifacts", help="Output directory for artifacts")
    return parser.parse_args()


def train_and_evaluate(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    print(f"Завантаження Google Speech Commands (epochs={args.epochs}, seed={args.seed})...")
    os.makedirs("./data", exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    model_path = os.path.join(args.out, "model.pt")
    metrics_path = os.path.join(args.out, "metrics.json")
    labels_path = os.path.join(args.out, "labels.json")

    dataset = SPEECHCOMMANDS("./data", download=True)
    filtered_dataset = FilteredAudioDataset(dataset)

    train_size = int(0.8 * len(filtered_dataset))
    test_size = len(filtered_dataset) - train_size
    generator = torch.Generator().manual_seed(args.seed)
    train_dataset, test_dataset = torch.utils.data.random_split(
        filtered_dataset, [train_size, test_size], generator=generator
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = AudioCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("Початок навчання...")
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch + 1}/{args.epochs} - loss: {avg_loss:.4f}")

    # Збереження моделі
    torch.save(model.state_dict(), model_path)
    model_size_kb = round(os.path.getsize(model_path) / 1024, 2)

    # Розрахунок Accuracy
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = round(100.0 * correct / max(total, 1), 2)

    # Збереження метрик та міток класів
    metrics = {
        "accuracy": accuracy,
        "model_size_kb": model_size_kb,
        "epochs": args.epochs,
        "seed": args.seed,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(args.classes, f, indent=2)

    print(f"Модель збережено у {args.out}! Accuracy: {accuracy:.2f}%, Size: {model_size_kb} KB")


if __name__ == "__main__":
    train_and_evaluate(parse_args())