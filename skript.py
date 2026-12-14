import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Отключаем GPU, чтобы не было ошибок Triton

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
from PIL import Image
import timm

print("1. Настройка трансформов...")
train_tf = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
val_tf = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

print("2. Загрузка датасета...")
full_ds = ImageFolder("dataset/train", transform=train_tf)
n_total = len(full_ds)
n_val = int(n_total * 0.15)
n_train = n_total - n_val

generator = torch.Generator().manual_seed(42)
train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=generator)

# Обертка для val, чтобы применить val_tf
class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
    def __len__(self):
        return len(self.subset)
    def __getitem__(self, idx):
        path, label = self.subset.dataset.samples[self.subset.indices[idx]]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label

val_ds = TransformSubset(val_ds, val_tf)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=16, num_workers=0)

print(f"Классы: {full_ds.classes}")
print(f"Всего: {n_total}, train: {n_train}, val: {n_val}")

print("3. Загрузка модели (может занять время, если качает веса)...")
device = torch.device("cpu")
model = timm.create_model("resnet18", pretrained=True, num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

print("4. Начинаем обучение...")
for epoch in range(10):
    model.train()
    running_loss = 0.0
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if i % 5 == 0:
            print(f"  Эпоха {epoch+1}, батч {i}/{len(train_loader)}, loss={loss.item():.4f}")

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            _, preds = model(images).max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    acc = correct / total
    print(f"Эпоха {epoch+1} завершена: val_acc={acc:.4f}")

torch.save(model.state_dict(), "rabbit_hare_classifier.pth")
print("Готово! Модель сохранена в rabbit_hare_classifier.pth")
