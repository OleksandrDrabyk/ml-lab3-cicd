import os

import torch
from torch.utils.data import DataLoader
from torchaudio.datasets import SPEECHCOMMANDS

from src.data import FilteredAudioDataset
from src.model import AudioCNN


def evaluate():
    print("Завантаження даних для тестування...")
    dataset = SPEECHCOMMANDS("./data", download=True)
    filtered_dataset = FilteredAudioDataset(dataset)
    
    train_size = int(0.8 * len(filtered_dataset))
    test_size = len(filtered_dataset) - train_size
    generator = torch.Generator().manual_seed(42)
    _, test_dataset = torch.utils.data.random_split(filtered_dataset, [train_size, test_size], generator=generator)
    
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    model = AudioCNN()
    if not os.path.exists("artifacts/model.pt"):
        print("Помилка: Файл artifacts/model.pt не знайдено.")
        return
        
    model.load_state_dict(torch.load("artifacts/model.pt", map_location=torch.device('cpu')))
    model.eval()
    
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    print(f"Accuracy на тестовому наборі: {accuracy:.2f}%")

if __name__ == "__main__":
    evaluate()