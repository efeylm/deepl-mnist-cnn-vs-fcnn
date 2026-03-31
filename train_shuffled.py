import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
from utils import plot_metrics

# Büyütülmüş Kapasiteli FCNN (Train Shuffled İçin Özel)
class LargerNN(nn.Module):
    def __init__(self, input_size, num_classes):
        super(LargerNN, self).__init__()
        # Orijinalinde 50 nöron vardı. 60.000 rastgele etiketi ezberlemesi için 
        # gizli katman boyutunu 2000'e çıkardık (~1.5 Milyon parametre).
        self.fc1 = nn.Linear(input_size, 2000)
        self.fc2 = nn.Linear(2000, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Büyütülmüş Kapasiteli CNN (Train Shuffled İçin Özel)
class LargerCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10):
        super(LargerCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=128, kernel_size=3, stride=1, padding=1)
        # 128 kanal * 7 * 7 boyut = 6272 özellik. Ekstra bir FC katmanı daha ekliyoruz.
        self.fc1 = nn.Linear(128 * 7 * 7, 1024)
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.reshape(x.shape[0], -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Hyperparameters
input_size = 784
in_channels = 1
num_classes = 10
learning_rate_fcnn = 0.001
learning_rate_cnn = 3e-4
batch_size = 64
num_epochs = 50 

def check_accuracy(loader, model, device):
    num_correct = 0
    num_samples = 0
    model.eval()
    
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            
            # Aladdin Persson: Reshape logic in training loop vs module.
            if isinstance(model, LargerNN):
                x = x.reshape(x.shape[0], -1)

            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum()
            num_samples += predictions.size(0)
    
    model.train()
    acc = float(num_correct)/float(num_samples)*100
    return acc

def train_model(model, train_loader, test_loader, criterion, optimizer, device, num_epochs):
    train_losses = []
    train_accs = []
    test_accs = []
    
    for epoch in range(num_epochs):
        model.train()
        loop = tqdm(train_loader, leave=False)
        epoch_loss = 0
        num_correct = 0
        num_samples = 0
        
        for batch_idx, (data, targets) in enumerate(loop):
            data = data.to(device)
            targets = targets.to(device)
            
            if isinstance(model, LargerNN):
                data = data.reshape(data.shape[0], -1)
                
            # forward
            scores = model(data)
            loss = criterion(scores, targets)
            
            # metrics
            epoch_loss += loss.item() * data.size(0)
            _, predictions = scores.max(1)
            num_correct += (predictions == targets).sum()
            num_samples += predictions.size(0)
            
            # backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            loop.set_description(f"Epoch [{epoch+1}/{num_epochs}]")

        # end of epoch metrics
        train_loss = epoch_loss / len(train_loader.dataset)
        train_acc = float(num_correct)/float(num_samples)*100
        test_acc = check_accuracy(test_loader, model, device)
        
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        
        print(f"Epoch {epoch+1} -> Loss: {train_loss:.4f}, Train Acc (Shuffled): {train_acc:.2f}%, Test Acc: {test_acc:.2f}%")
        
    return train_losses, train_accs, test_accs

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_dataset = datasets.MNIST(root="dataset/", train=True, transform=transforms.ToTensor(), download=True)
    test_dataset = datasets.MNIST(root="dataset/", train=False, transform=transforms.ToTensor(), download=True)
    
    # ETIKETLERI RASTGELE BOZ (VERIYI KUCULTMUYORUZ)
    print("WARNING: Shuffling entirely random targets for 60k dataset to test memorization with Larger Models!")
    
    generator = torch.Generator().manual_seed(42)
    random_labels = torch.randint(0, 10, (len(train_dataset),), generator=generator)
    train_dataset.targets = random_labels
    
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
    
    print("--- Training LargerFCNN on SHUFFLED Labels ---")
    fcnn_model = LargerNN(input_size=input_size, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer_fcnn = optim.Adam(fcnn_model.parameters(), lr=learning_rate_fcnn)
    fcnn_loss, fcnn_t_acc, fcnn_test_acc = train_model(fcnn_model, train_loader, test_loader, criterion, optimizer_fcnn, device, num_epochs)
    
    print("\n--- Training LargerCNN on SHUFFLED Labels ---")
    cnn_model = LargerCNN(in_channels=in_channels, num_classes=num_classes).to(device)
    optimizer_cnn = optim.Adam(cnn_model.parameters(), lr=learning_rate_cnn)
    cnn_loss, cnn_t_acc, cnn_test_acc = train_model(cnn_model, train_loader, test_loader, criterion, optimizer_cnn, device, num_epochs)
    
    history = {
        'fcnn_train_loss': fcnn_loss, 'fcnn_train_acc': fcnn_t_acc, 'fcnn_test_acc': fcnn_test_acc,
        'cnn_train_loss': cnn_loss, 'cnn_train_acc': cnn_t_acc, 'cnn_test_acc': cnn_test_acc,
    }
    
    plot_metrics(history, "Shuffled Labels Training (Memorization Test)", "shuffled_training.png")

if __name__ == "__main__":
    main()
