
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import mobilenet_v2
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

# =========================
# Dataset Class
# =========================
class SolarCellDataset(Dataset):
    def __init__(self, dataframe, root_dir, transform=None):
        self.dataframe = dataframe
        self.root_dir = root_dir
        self.transform = transform or transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((300, 300)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = os.path.join(self.root_dir, row['filename'])
        image = Image.open(img_path).convert("L")
        image = self.transform(image)
        defect_prob = torch.tensor([float(row['defect_prob'])], dtype=torch.float32)
        module_type = torch.tensor([0 if row['module_type'] == 'mono' else 1], dtype=torch.float32)
        return image, module_type, defect_prob

# =========================
# Model Class
# =========================
class SoilDefectNet(nn.Module):
    def __init__(self, env_input_dim=1):
        super(SoilDefectNet, self).__init__()
        mobilenet = mobilenet_v2(weights='DEFAULT')
        mobilenet.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.backbone = mobilenet.features

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.env_fc = nn.Linear(env_input_dim, 32)
        self.shared_fc = nn.Sequential(
            nn.Linear(1280 + 32, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.severity_head = nn.Sequential(
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.power_loss_head = nn.Sequential(
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x_img, x_env):
        features = self.backbone(x_img)
        pooled = self.global_pool(features)
        pooled = self.flatten(pooled)
        env_feat = torch.relu(self.env_fc(x_env))
        combined = torch.cat((pooled, env_feat), dim=1)
        shared = self.shared_fc(combined)
        severity = self.severity_head(shared)
        power_loss = self.power_loss_head(shared)
        return severity, power_loss

# =========================
# Training Function
# =========================
def train_model(model, train_loader, val_loader, device, epochs=10):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, envs, labels in train_loader:
            images, envs, labels = images.to(device), envs.to(device), labels.to(device)
            optimizer.zero_grad()
            severity, power_loss = model(images, envs)
            loss = criterion(severity, labels) + criterion(power_loss, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, envs, labels in val_loader:
                images, envs, labels = images.to(device), envs.to(device), labels.to(device)
                severity, power_loss = model(images, envs)
                loss = criterion(severity, labels) + criterion(power_loss, labels)
                val_loss += loss.item() * images.size(0)

        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}")

    return train_losses, val_losses

# =========================
# Plot Losses
# =========================
def plot_losses(train_losses, val_losses):
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Losses')
    plt.legend()
    plt.show()

# =========================
# Classification Evaluation
# =========================
def classify_defect(prob):
    if prob < 0.3:
        return 0
    elif prob < 0.7:
        return 1
    else:
        return 2

def evaluate_classification(model, loader, device, name="Validation"):
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for images, envs, labels in loader:
            images, envs = images.to(device), envs.to(device)
            severity, _ = model(images, envs)
            y_true.extend([classify_defect(label.item()) for label in labels])
            y_pred.extend([classify_defect(pred.item()) for pred in severity])
    print(f"Classification Report ({name}):")
    print(classification_report(y_true, y_pred, target_names=["Low", "Medium", "High"]))

# =========================
# Main Execution
# =========================
csv_path = '/content/unzipped/data/labels.csv'
image_dir = '/content/unzipped/data/images'

df = pd.read_csv(csv_path, delim_whitespace=True, header=None, names=['filename', 'defect_prob', 'module_type'])
df['filename'] = df['filename'].apply(lambda x: x.split('/')[-1])

train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
train_dataset = SolarCellDataset(train_df, root_dir=image_dir)
val_dataset = SolarCellDataset(val_df, root_dir=image_dir)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SoilDefectNet()

train_losses, val_losses = train_model(model, train_loader, val_loader, device, epochs=10)
plot_losses(train_losses, val_losses)

evaluate_classification(model, train_loader, device, name="Train")
evaluate_classification(model, val_loader, device, name="Validation")
