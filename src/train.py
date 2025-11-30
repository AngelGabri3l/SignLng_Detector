import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import os
import json

# ==========================================
# 1. DEFINICIÓN DEL MODELO (RGB - 3 CANALES)
# ==========================================
class CNN_ASL_RGB(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Entrada: 3 canales (R, G, B) -> Salida: 32 filtros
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
        
        # Tamaño aplanado: 128 canales * 8 * 8 píxeles
        self.fc_size = 128 * 8 * 8
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.fc_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5), # Apaga neuronas para evitar memorización
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ==========================================
# 2. CARGA DE DATOS + DATA AUGMENTATION FUERTE
# ==========================================
def load_data(root_dir, batch_size=32):
    # Aquí está la magia para tus pocas fotos:
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        
        # --- AUMENTO DE DATOS (El truco) ---
        transforms.RandomRotation(15),      # Rotar +/- 15 grados
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3), # Cambiar luz
        transforms.RandomHorizontalFlip(p=0.5), # Efecto espejo (ayuda a generalizar)
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)), # Mover imagen un 10%
        # -----------------------------------

        transforms.ToTensor(), # Convierte a [0, 1]
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # Normaliza a [-1, 1]
    ])

    train_dataset = torchvision.datasets.ImageFolder(
        root=root_dir,
        transform=transform,
    )
    
    print(f"Clases detectadas: {len(train_dataset.classes)}")
    print(f"Clases: {train_dataset.classes}")
    return DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# ==========================================
# 3. ENTRENAMIENTO
# ==========================================
def train(model, loader, epochs=15): # Aumentamos a 15 epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrenando en: {device}")
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    model.train()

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
            
        acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{epochs} | Loss: {running_loss/len(loader):.4f} | Acc: {acc:.2f}%")

# ==========================================
# 4. EXPORTAR A ONNX (RGB)
# ==========================================
def export_onnx(model, path):
    print(f"\nExportando a {path}...")
    model.eval()
    model.to("cpu") # Exportar siempre en CPU
    
    # Input dummy: 1 imagen, 3 canales (RGB), 64x64
    dummy_input = torch.randn(1, 3, 64, 64)
    
    torch.onnx.export(
        model,
        dummy_input,
        path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=12
    )
    print("✅ Exportación completa.")

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    # AJUSTA ESTA RUTA A DONDE TENGAS TUS FOTOS
    DATASET_ROOT = "../data/ASL_Dataset_Raw" 
    
    # Rutas de salida
    ONNX_PATH = "asl_cnn.onnx" # Se guardará en la carpeta actual
    LABEL_PATH = "labels.json"

    # 1. Cargar
    loader = load_data(DATASET_ROOT)
    
    # 2. Guardar etiquetas
    with open(LABEL_PATH, 'w') as f:
        json.dump(loader.dataset.classes, f)
    
    # 3. Entrenar
    # NOTA: El num_classes se detecta automático del dataset
    model = CNN_ASL_RGB(num_classes=len(loader.dataset.classes))
    train(model, loader, epochs=20) # 20 épocas para asegurar aprendizaje

    # 4. Exportar
    export_onnx(model, ONNX_PATH)