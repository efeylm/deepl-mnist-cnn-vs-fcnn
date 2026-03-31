import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from models import NN, CNN
from utils import plot_metrics

# Hyperparameters
input_size = 784
in_channels = 1
num_classes = 10
learning_rate_fcnn = 0.001
learning_rate_cnn = 3e-4
batch_size = 64
num_epochs = 10

def check_accuracy(loader, model, device):
    num_correct = 0
    num_samples = 0
    model.eval()
    
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            
            # Aladdin Persson mantigina gore eger model FCNN (NN) ise Tensor'u reshape yapmamiz lazim
            if isinstance(model, NN):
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
            
            # Aladdin Persson FCNN gereksinimi: data'yi resimleri vektore cevirmek (flatten)
            if isinstance(model, NN):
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
        
        print(f"Epoch {epoch+1} -> Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%")
        
    return train_losses, train_accs, test_accs

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_dataset = datasets.MNIST(root="dataset/", train=True, transform=transforms.ToTensor(), download=True)
    test_dataset = datasets.MNIST(root="dataset/", train=False, transform=transforms.ToTensor(), download=True)
    
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
    
    print("--- Training FCNN on NORMAL Data ---")
    fcnn_model = NN(input_size=input_size, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer_fcnn = optim.Adam(fcnn_model.parameters(), lr=learning_rate_fcnn)
    fcnn_loss, fcnn_t_acc, fcnn_test_acc = train_model(fcnn_model, train_loader, test_loader, criterion, optimizer_fcnn, device, num_epochs)
    
    print("\n--- Training CNN on NORMAL Data ---")
    cnn_model = CNN(in_channels=in_channels, num_classes=num_classes).to(device)
    optimizer_cnn = optim.Adam(cnn_model.parameters(), lr=learning_rate_cnn)
    cnn_loss, cnn_t_acc, cnn_test_acc = train_model(cnn_model, train_loader, test_loader, criterion, optimizer_cnn, device, num_epochs)
    
    history = {
        'fcnn_train_loss': fcnn_loss, 'fcnn_train_acc': fcnn_t_acc, 'fcnn_test_acc': fcnn_test_acc,
        'cnn_train_loss': cnn_loss, 'cnn_train_acc': cnn_t_acc, 'cnn_test_acc': cnn_test_acc,
    }
    
    plot_metrics(history, "Normal Data Training (Correct Labels, Aladdin Format)", "normal_training.png")

if __name__ == "__main__":
    main()
