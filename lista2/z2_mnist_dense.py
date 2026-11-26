#!/usr/bin/env python3
# Lista 2 zadanie 2
#Zaimplementować sieć neuronową *gęstą* z dwoma (lub trzema albo więcej, jeśli ktoś chce) gęstymi warstwami, 
# do rozpoznawania ręcznie pisanych cyfr z bazy MNIST. Poeksperymentować z parametrami, które można zmieniać, 
# np. wziąć różne wielkości pierwszej warstwy, funkcje aktywacji, straty itp. 
# Wystarczy wykonać kilka eksperymentów (tzn. dla kilku sieci, np. 3 lub więcej); 
# można się nawet ograniczyć się do zmian jednej wybranej rzeczy.

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt

torch.manual_seed(0)

# dane
training_data = datasets.MNIST(root="data", train=True, download=True, transform=ToTensor())
test_data = datasets.MNIST(root="data", train=False, download=True, transform=ToTensor())

batch_size = 64
train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=batch_size)


# gęsta sieć z trzema warstwami
class DenseNetwork(nn.Module):
    def __init__(self, hidden1=512, hidden2=128, activation=nn.ReLU):
        super().__init__()
        self.flatten = nn.Flatten()          # obrazek 28x28 -> wektor 784
        self.linear_stack = nn.Sequential(
            nn.Linear(28 * 28, hidden1),
            activation(),
            nn.Linear(hidden1, hidden2),
            activation(),
            nn.Linear(hidden2, 10),          # wyjście: 10 cyfr
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_stack(x)
        return logits


def train_loop(dataloader, model, loss_fn, optimizer):
    model.train()
    for X, y in dataloader:
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

def test_loop(dataloader, model, loss_fn):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    accuracy = correct / size
    return test_loss, accuracy


def run_experiment(name, hidden1, activation, epochs=5, learning_rate=0.1):
    print(f"\n=== {name} ===")
    model = DenseNetwork(hidden1=hidden1, activation=activation)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    accuracies = []
    for t in range(epochs):
        train_loop(train_dataloader, model, loss_fn, optimizer)
        test_loss, accuracy = test_loop(test_dataloader, model, loss_fn)
        accuracies.append(accuracy)
        print(f"Epoch {t + 1}: accuracy = {accuracy:.3f}, test loss = {test_loss:.3f}")
    return accuracies


# eksperymenty z wielkością pierwszej warstwy i funkcją aktywacji
if __name__ == "__main__":
    experiments = [
        ("32 neurons, ReLU", 32, nn.ReLU),
        ("128 neurons, ReLU", 128, nn.ReLU),
        ("512 neurons, ReLU", 512, nn.ReLU),
        ("512 neurons, Sigmoid", 512, nn.Sigmoid),
        ("512 neurons, Tanh", 512, nn.Tanh),
    ]

    results = {}
    for name, hidden1, activation in experiments:
        results[name] = run_experiment(name, hidden1, activation)

    print("\n=== SUMMARY ===")
    for name, accuracies in results.items():
        print(f"{name:25s} {100 * accuracies[-1]:.2f}%")

    # wykresy
    for name, accuracies in results.items():
        plt.plot(range(1, len(accuracies) + 1), [100 * a for a in accuracies], marker="o", label=name)
    plt.xticks(range(1, len(accuracies) + 1))
    plt.xlabel("epoch")
    plt.ylabel("test accuracy [%]")
    plt.title("MNIST - dense network with 3 layers")
    plt.legend()
    plt.grid(True)
    plot_dir = "mnist_dense_results.png"
    plt.savefig(plot_dir)
    print(f"\nPlot saved: {plot_dir}")
