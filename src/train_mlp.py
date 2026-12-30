import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

import random

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


#ЗАГРУЗКА И ПРЕДОБРАБОТКА ДАННЫХ

def load_and_preprocess_data(data_dir, img_size=(64, 64)):
    images = []
    labels = []

    search_path = os.path.join(data_dir, '**', '*.jpeg')
    file_paths = glob.glob(search_path, recursive=True)

    if len(file_paths) == 0:
        print(f"Ошибка: Файлы не найдены в директории {data_dir}")
        return None, None

    print(f"Найдено файлов: {len(file_paths)}. Загружаем...")

    for path in file_paths:
        if 'NORMAL' in path:
            label = 0
        elif 'PNEUMONIA' in path:
            label = 1
        else:
            continue

        try:
            with Image.open(path) as img:
                img = img.convert('L')  # в ЧБ
                img = img.resize(img_size)
                img_array = np.array(img, dtype=np.float32) / 255.0
                images.append(img_array.flatten())
                labels.append(label)
        except Exception as e:
            continue

    return np.array(images), np.array(labels)

print("Запуск скрипта классификации рентгенов")
DATASET_PATH = "./chest_xray"

if not os.path.exists(DATASET_PATH):
    print("Внимание: папка с датасетом не найдена. ")
    X_raw = np.random.rand(5500, 4096).astype(np.float32)
    y_raw = np.random.randint(0, 2, size=5500)
else:
    X_raw, y_raw = load_and_preprocess_data(DATASET_PATH)

pixel_means = np.mean(X_raw, axis=1)
global_mean = np.mean(pixel_means)
global_std = np.std(pixel_means)

good_indices = np.abs(pixel_means - global_mean) < 3 * global_std
X_clean = X_raw[good_indices]
y_clean = y_raw[good_indices]

print(f"Убрали выбросов: {len(X_raw) - len(X_clean)} шт.")
print(f"Итого снимков: {len(X_clean)}, размерность вектора: {X_clean.shape[1]}")

# --- Разбивка датасета ---
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_clean, y_clean, test_size=0.15, random_state=42, stratify=y_clean
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.20, random_state=42, stratify=y_train_val
)

train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.float32))
val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val, dtype=torch.float32))
test_dataset = TensorDataset(torch.tensor(X_test), torch.tensor(y_test, dtype=torch.float32))

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)


#АРХИТЕКТУРА СЕТИ

class PneumoniaMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim1=256, hidden_dim2=64, dropout_rate=0.3):
        super(PneumoniaMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.sigmoid(self.fc3(x))
        return x


#ОБУЧЕНИЕ И ПОДБОР ПАРАМЕТРОВ

def train_model(model, train_loader, val_loader, epochs=15, lr=0.001):
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            preds = (outputs >= 0.5).float()
            train_correct += (preds == targets).sum().item()
            train_total += targets.size(0)

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs).squeeze()
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                preds = (outputs >= 0.5).float()
                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)

        history['train_loss'].append(train_loss / train_total)
        history['val_loss'].append(val_loss / val_total)
        history['train_acc'].append(train_correct / train_total)
        history['val_acc'].append(val_correct / val_total)

    return history

print("\nПодбор гиперпараметров ...")

model_cfg1 = PneumoniaMLP(input_dim=X_clean.shape[1], dropout_rate=0.2)
hist_cfg1 = train_model(model_cfg1, train_loader, val_loader, epochs=10, lr=0.001)
val_acc_1 = hist_cfg1['val_acc'][-1]

model_cfg2 = PneumoniaMLP(input_dim=X_clean.shape[1], dropout_rate=0.5)
hist_cfg2 = train_model(model_cfg2, train_loader, val_loader, epochs=10, lr=0.0005)
val_acc_2 = hist_cfg2['val_acc'][-1]

print(f"Конфиг 1 (Drop=0.2, LR=0.001) -> Acc: {val_acc_1:.4f}")
print(f"Конфиг 2 (Drop=0.5, LR=0.0005) -> Acc: {val_acc_2:.4f}")

if val_acc_1 >= val_acc_2:
    print("Выбрали 1-й вариант как лучший.")
    best_model = model_cfg1
    best_history = hist_cfg1
else:
    print("Выбрали 2-й вариант как лучший.")
    best_model = model_cfg2
    best_history = hist_cfg2


#ГРАФИКИ

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(best_history['train_loss'], label='Train Loss')
plt.plot(best_history['val_loss'], label='Val Loss')
plt.title('График Loss')
plt.xlabel('Эпоха')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(best_history['train_acc'], label='Train Acc')
plt.plot(best_history['val_acc'], label='Val Acc')
plt.title('График Accuracy')
plt.xlabel('Эпоха')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# ТЕСТ И МЕТРИКИ

best_model.eval()
all_probs = []
all_targets = []

with torch.no_grad():
    for inputs, targets in test_loader:
        outputs = best_model(inputs).squeeze()
        if outputs.dim() == 0:
            outputs = outputs.unsqueeze(0)
        all_probs.extend(outputs.numpy())
        all_targets.extend(targets.numpy())

all_probs = np.array(all_probs)
all_targets = np.array(all_targets)

def postprocess_predictions(probs, low_th=0.35, high_th=0.65):
    preds_3class = []
    for p in probs:
        if p > high_th:
            preds_3class.append(1)
        elif p < low_th:
            preds_3class.append(0)
        else:
            preds_3class.append(2)
    return np.array(preds_3class)

y_pred_3class = postprocess_predictions(all_probs, low_th=0.10, high_th=0.65)
y_pred_binary = (all_probs >= 0.5).astype(int)

acc = accuracy_score(all_targets, y_pred_binary)
prec = precision_score(all_targets, y_pred_binary)
rec = recall_score(all_targets, y_pred_binary)

metrics_data = {
    "Method (Метод)": ["MLP (Прямое распространение)"],
    "Accuracy (Точность)": [round(acc, 4)],
    "Precision (Точн. предск.)": [round(prec, 4)],
    "Recall (Полнота)": [round(rec, 4)]
}

df_metrics = pd.DataFrame(metrics_data)
print("\n--- Итоговые метрики на тесте ---")
print(df_metrics.to_string(index=False))
print("---------------------------------\n")

cm = confusion_matrix(all_targets, y_pred_3class, labels=[0, 1, 2])
cm_clean = cm[:2, :]

plt.figure(figsize=(8, 5))
sns.heatmap(cm_clean, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Здоров (Norm)', 'Болен (Pneumo)', 'Серая зона (?)'],
            yticklabels=['Факт: Здоров', 'Факт: Болен'])
plt.title('Confusion Matrix (с учетом серой зоны)')
plt.tight_layout()
plt.show()

#ВЫВОД ПРИМЕРОВ ПРЕДСКАЗАНИЙ СИСТЕМЫ

print("Примеры работы алгоритма на случайных снимках из тест-выборки:")
print("-" * 85)

status_mapping = {
    0: "Здоров",
    1: "Болен",
    2: "Направлен на дообследование"
}

sample_indices = np.random.choice(len(all_targets), 7, replace=False)

for idx in sample_indices:
    prob_percent = all_probs[idx] * 100
    real_label = "Болен" if all_targets[idx] == 1 else "Здоров"

    print(f"Снимок ID {idx:04d} | "
          f"Уверенность сети: {prob_percent:5.1f}% | "
          f"Ответ ИИ: {status_mapping[y_pred_3class[idx]]:<28} | "
          f"Факт: {real_label}")

print("-" * 85)