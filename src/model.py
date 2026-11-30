from torch import nn

# Константи краще тримати тут, щоб і train.py, і api.py мали до них доступ
CLASSES = ["yes", "no", "up", "down"]

class AudioCNN(nn.Module):
    def __init__(self, num_classes: int | None = None):
        super().__init__()
        if num_classes is None:
            num_classes = len(CLASSES)
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)) # Робить модель незалежною від розміру входу
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)