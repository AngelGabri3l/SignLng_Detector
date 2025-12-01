import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import os
import json
import matplotlib.pyplot as plt # <--- NUEVO: Importar librería de gráficos

# ==========================================
# 1. DEFINICIÓN DEL MODELO (RGB - 3 CANALES)
# ==========================================
class CNN_ASL_RGB(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 64 -> 32
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 32 -> 16
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 16 -> 8
        )
        
        self.fc_size = 128 * 8 * 8
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.fc_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ==========================================
# 2. CARGA DE DATOS + DATA AUGMENTATION
# ==========================================
def load_data(root_dir, batch_size=32):
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    train_dataset = torchvision.datasets.ImageFolder(
        root=root_dir,
        transform=transform,
    )
    
    print(f"Clases detectadas: {len(train_dataset.classes)}")
    return DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# ==========================================
# 3. ENTRENAMIENTO (MODIFICADO PARA GUARDAR HISTORIAL)
# ==========================================
def train(model, loader, epochs=15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrenando en: {device}")
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    model.train()

    # --- NUEVO: Listas para guardar los datos ---
    historial = {
        'loss': [],
        'accuracy': []
    }

    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        # Calcular métricas de la época
        epoch_loss = running_loss / len(loader)
        epoch_acc = 100 * correct / total
        
        # --- NUEVO: Guardar en el historial ---
        historial['loss'].append(epoch_loss)
        historial['accuracy'].append(epoch_acc)
        
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}%")
        
    return historial # Devolvemos los datos para graficar

# ==========================================
# 4. EXPORTAR A ONNX
# ==========================================
def export_onnx(model, path):
    print(f"\nExportando a {path}...")
    model.eval()
    model.to("cpu")
    dummy_input = torch.randn(1, 3, 64, 64)
    torch.onnx.export(
        model, dummy_input, path,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=12
    )
    print("✅ Exportación completa.")

# ==========================================
# 5. NUEVA FUNCIÓN: GRAFICAR
# ==========================================
def graficar_entrenamiento(historial):
    epochs = range(1, len(historial['loss']) + 1)

    plt.figure(figsize=(12, 5))

    # Gráfico de Pérdida (Loss)
    plt.subplot(1, 2, 1)
    plt.plot(epochs, historial['loss'], 'r-o', label='Pérdida (Loss)')
    plt.title('Evolución de la Pérdida')
    plt.xlabel('Épocas')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # Gráfico de Precisión (Accuracy)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, historial['accuracy'], 'b-o', label='Precisión (Accuracy)')
    plt.title('Evolución de la Precisión')
    plt.xlabel('Épocas')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    
    # Guardar el gráfico como imagen
    plt.savefig("grafico_entrenamiento.png")
    print("\n📊 Gráfico guardado como 'grafico_entrenamiento.png'")
    
    # Mostrar el gráfico (si estás en Jupyter/Colab o tienes ventana gráfica)
    plt.show()

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    DATASET_ROOT = "../data/ASL_Dataset_Raw" 
    ONNX_PATH = "asl_cnn.onnx"
    LABEL_PATH = "labels.json"

    # 1. Cargar
    loader = load_data(DATASET_ROOT)
    
    # 2. Guardar etiquetas
    with open(LABEL_PATH, 'w') as f:
        json.dump(loader.dataset.classes, f)
    
    # 3. Entrenar y obtener historial
    model = CNN_ASL_RGB(num_classes=len(loader.dataset.classes))
    historial_entrenamiento = train(model, loader, epochs=20) 

    # 4. Graficar los resultados (NUEVO)
    graficar_entrenamiento(historial_entrenamiento)

    # 5. Exportar
    export_onnx(model, ONNX_PATH)