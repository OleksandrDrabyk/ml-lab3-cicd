import torch
import torchaudio
from torch.utils.data import Dataset

from src.model import CLASSES


class FilteredAudioDataset(Dataset):
    def __init__(self, dataset):
        self.data = []
        self.transform = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_mels=64)
        
        # Створюємо лічильник для рівномірного збору класів
        class_counts = {c: 0 for c in CLASSES}
        max_per_class = 300  # 300 * 4 = 1200 файлів загалом
        
        print("Фільтрація та балансування датасету...")
        for waveform, sample_rate, label, speaker_id, utterance_number in dataset:
            # Беремо файл, тільки якщо він нам потрібен і ліміт цього класу ще не вичерпано
            if label in CLASSES and class_counts[label] < max_per_class:
                if waveform.shape[1] < 16000:
                    waveform = torch.nn.functional.pad(waveform, (0, 16000 - waveform.shape[1]))
                elif waveform.shape[1] > 16000:
                    waveform = waveform[:, :16000]

                spec = self.transform(waveform)
                self.data.append((spec, CLASSES.index(label)))
                class_counts[label] += 1
                
                # Якщо зібрали по 300 файлів для кожного класу - зупиняємось
                if all(count >= max_per_class for count in class_counts.values()):
                    break
                    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]