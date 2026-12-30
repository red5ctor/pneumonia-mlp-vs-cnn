import os
import glob
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, roc_auc_score



# 1. ФИКСЫ НА ПРОИЗВОДИТЕЛЬНОСТЬ

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Вычисления выполняются на: {device}")



# 2. ПОДГОТОВКА ДАННЫХ

class ChestXRayDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]

        try:
            with Image.open(path) as img:
                img = img.convert('L')  # Одноканальное изображение (градации серого)
                if self.transform:
                    img = self.transform(img)
            return img, torch.tensor(label, dtype=torch.float32)
        except Exception as e:
            # В случае битого файла возвращаем тензор нулей как заглушку
            img = torch.zeros((1, 128, 128), dtype=torch.float32)
            return img, torch.tensor(label, dtype=torch.float32)


def collect_paths_and_labels(data_dir):
    search_path = os.path.join(data_dir, '**', '*.jpeg')
    file_paths = glob.glob(search_path, recursive=True)
    paths, labels = [], []
    for p in file_paths:
        if 'NORMAL' in p:
            paths.append(p)
            labels.append(0)
        elif 'PNEUMONIA' in p:
            paths.append(p)
            labels.append(1)
    return np.array(paths), np.array(labels)


DATASET_PATH = "./chest_xray"
IMG_SIZE = 128  # Пространственное разрешение

if os.path.exists(DATASET_PATH):
    paths, labels = collect_paths_and_labels(DATASET_PATH)
    print(f"Всего найденных снимков: {len(paths)}")
else:
    print("Внимание: Указанный путь к датасету не найден.")
    paths, labels = np.array([]), np.array([])

# Трансформации
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(degrees=7),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

eval_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# разбиение выборки
if len(paths) > 0:
    p_train_val, p_test, y_train_val, y_test = train_test_split(
        paths, labels, test_size=0.15, random_state=42, stratify=labels
    )
    p_train, p_val, y_train, y_val = train_test_split(
        p_train_val, y_train_val, test_size=0.20, random_state=42, stratify=y_train_val
    )

    train_loader = DataLoader(ChestXRayDataset(p_train, y_train, train_transforms), batch_size=32, shuffle=True)
    val_loader = DataLoader(ChestXRayDataset(p_val, y_val, eval_transforms), batch_size=32, shuffle=False)
    test_loader = DataLoader(ChestXRayDataset(p_test, y_test, eval_transforms), batch_size=32, shuffle=False)



# 3. МАТЕМАТИЧЕСКАЯ АРХИТЕКТУРА CNN

class PneumoniaCNN(nn.Module):
    def __init__(self):
        super(PneumoniaCNN, self).__init__()

        self.features = nn.Sequential(
            # Блок 1: [1, 128, 128] -> [32, 64, 64]
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Блок 2: [32, 64, 64] -> [64, 32, 32]
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Блок 3: [64, 32, 32] -> [128, 16, 16]
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        flattened_dim = 128 * (IMG_SIZE // 8) * (IMG_SIZE // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(128, 1)  # Выход — сырой логит
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x



# 4. ОБУЧЕНИЕ

def train_model(model, train_loader, val_loader, epochs=10, lr=0.0005):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()

            logits = model(inputs).squeeze(-1)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += (preds == targets).sum().item()
            train_total += targets.size(0)

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs).squeeze(-1)
                loss = criterion(logits, targets)

                val_loss += loss.item() * inputs.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)

        history['train_loss'].append(train_loss / train_total)
        history['val_loss'].append(val_loss / val_total)
        history['train_acc'].append(train_correct / train_total)
        history['val_acc'].append(val_correct / val_total)

        print(
            f"Эпоха [{epoch + 1:02d}/{epochs}] | Val Loss: {history['val_loss'][-1]:.4f} | Val Acc: {history['val_acc'][-1]:.4f}")

    return history


if len(paths) > 0:
    model = PneumoniaCNN().to(device)
    history = train_model(model, train_loader, val_loader, epochs=10, lr=0.0005)


# 5. ТЕСТИРОВАНИЕ И ВЫЧИСЛЕНИЕ МЕТРИК

if len(paths) > 0:
    model.eval()
    all_probs, all_targets = [], []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            logits = model(inputs).squeeze(-1)
            probs = torch.sigmoid(logits)

            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(targets.numpy())

    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)


    # Решающая функция с отказом от классификации (Deferred Decision)
    def deferred_decision_classifier(probs, tau_low=0.35, tau_high=0.65):
        preds = []
        for p in probs:
            if p > tau_high:
                preds.append(1)  # Класс 1: Патология
            elif p < tau_low:
                preds.append(0)  # Класс 0: Норма
            else:
                preds.append(2)  # Область неопределенности
        return np.array(preds)


    y_pred_binary = (all_probs >= 0.5).astype(int)
    y_pred_3class = deferred_decision_classifier(all_probs, tau_low=0.35, tau_high=0.65)

    # Расчет метрик и извлечение tp, tn, fp, fn
    tn, fp, fn, tp = confusion_matrix(all_targets, y_pred_binary).ravel()

    acc = accuracy_score(all_targets, y_pred_binary)
    prec = precision_score(all_targets, y_pred_binary, zero_division=0)

    # Безопасное вычисление Sensitivity и Specificity
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # ROC-AUC работает только если есть хотя бы один класс 0 и один класс 1 в таргетах
    try:
        auc = roc_auc_score(all_targets, all_probs)
    except ValueError:
        auc = 0.0

    df_metrics = pd.DataFrame({
        "Метрика": ["Accuracy", "Precision", "Sensitivity (Recall)", "Specificity", "ROC-AUC"],
        "Обозначение": ["Acc", "Prec", "Se", "Sp", "AUC"],
        "Значение": [round(acc, 4), round(prec, 4), round(sensitivity, 4), round(specificity, 4), round(auc, 4)]
    })

    print("\n--- Результаты тестирования модели ---")
    print(df_metrics.to_string(index=False))

    # Confusion Matrix
    cm_3class = confusion_matrix(all_targets, y_pred_3class, labels=[0, 1, 2])
    plt.figure(figsize=(7, 4))
    sns.heatmap(cm_3class[:2, :], annot=True, fmt='d', cmap='Blues',
                xticklabels=['Норма (\u03c4 < 0.35)', 'Патология (\u03c4 > 0.65)', 'Серая зона (?)'],
                yticklabels=['Факт: Норма', 'Факт: Патология'])
    plt.title('Матрица ошибок с областью неопределенности')
    plt.xlabel('Решение алгоритма')
    plt.ylabel('Истинный класс')
    plt.tight_layout()
    plt.show()