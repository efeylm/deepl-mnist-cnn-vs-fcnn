import matplotlib.pyplot as plt
import os

def plot_metrics(history, title, filename):
    """
    history: dict of the form {
       'fcnn_train_loss': [...], 'fcnn_train_acc': [...], 'fcnn_test_acc': [...], 'fcnn_test_loss': [...],
       'cnn_train_loss': [...], 'cnn_train_acc': [...], 'cnn_test_acc': [...], 'cnn_test_loss': [...]
    }
    """
    epochs = range(1, len(history['fcnn_train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=16)

    # Plot Loss
    ax1.plot(epochs, history['fcnn_train_loss'], label='FCNN Train Loss', marker='o')
    ax1.plot(epochs, history['cnn_train_loss'], label='CNN Train Loss', marker='x')
    
    if 'fcnn_test_loss' in history and history['fcnn_test_loss']:
        ax1.plot(epochs, history['fcnn_test_loss'], label='FCNN Test Loss', linestyle='--')
    if 'cnn_test_loss' in history and history['cnn_test_loss']:
        ax1.plot(epochs, history['cnn_test_loss'], label='CNN Test Loss', linestyle='--')

    ax1.set_title('Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # Plot Accuracy
    ax2.plot(epochs, history['fcnn_train_acc'], label='FCNN Train Acc', marker='o')
    ax2.plot(epochs, history['fcnn_test_acc'], label='FCNN Test Acc', linestyle='--', marker='o')
    ax2.plot(epochs, history['cnn_train_acc'], label='CNN Train Acc', marker='x')
    ax2.plot(epochs, history['cnn_test_acc'], label='CNN Test Acc', linestyle='--', marker='x')
    ax2.set_title('Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)

    os.makedirs("plots", exist_ok=True)
    plt.tight_layout()
    plt.savefig(f"plots/{filename}")
    plt.close()
    print(f"Graph saved as plots/{filename}")
