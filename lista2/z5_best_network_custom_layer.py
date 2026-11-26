#!/usr/bin/env python3
# Lista 2 zadanie 5
# Użyć swojej warstwy w najlepszej sieci z punktu 2., np. jako pierwszej albo drugiej.
# Przy użyciu warstwy z podziałem na K części jako pierwszej warstwy można by się spodziewać,
# że dobrze byłoby wziąć za K wielokrotność lub dzielnik liczby 28 (np. 14, 28, 56?),
# ze względu na rozmiar obrazków 28x28 -- można sprawdzić, czy tak jest w istocie.

import torch
from torch import nn
import matplotlib.pyplot as plt

from z3_custom_layer import CustomLayer
from z2_mnist_dense import train_dataloader, test_dataloader, train_loop, test_loop


# najlepsza sieć z zadania 2, ale pierwsza warstwa to CustomLayer
class BestNetworkWithCustomLayer(nn.Module):
    def __init__(self, K, hidden1=512, hidden2=128):
        super().__init__()
        # wyjście CustomLayer musi być podzielne przez K, więc bierzemy wielokrotność K najbliższą 512
        part_out = round(hidden1 / K)
        self.hidden1 = K * part_out

        self.flatten = nn.Flatten()
        self.stack = nn.Sequential(
            CustomLayer(28 * 28, self.hidden1, K),
            nn.ReLU(),
            nn.Linear(self.hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.stack(x)


def run_experiment(K, epochs=5, learning_rate=0.1):
    torch.manual_seed(0)
    model = BestNetworkWithCustomLayer(K)
    n_custom = sum(p.numel() for p in model.stack[0].parameters())
    print(f"\n=== K = {K}: piece = {784 // K} pixels = {784 / K / 28:.2f} rows, "
          f"first layer size = {model.hidden1}, CustomLayer parameters = {n_custom} ===")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    accuracies = []
    for t in range(epochs):
        train_loop(train_dataloader, model, loss_fn, optimizer)
        test_loss, accuracy = test_loop(test_dataloader, model, loss_fn)
        accuracies.append(accuracy)
        print(f"Epoch {t + 1}: accuracy = {accuracy:.3f}, test loss = {test_loss:.3f}")
    return accuracies


if __name__ == "__main__":
    Ks = [1, 8, 14, 16, 28, 49, 56]
    related_to_28 = {14, 28, 56}

    results = {}
    for K in Ks:
        results[K] = run_experiment(K)

    print("\n=== SUMMARY ===")
    for K, accuracies in results.items():
        note = "related to 28" if K in related_to_28 else ""
        print(f"K = {K:3d}  {100 * accuracies[-1]:.2f}%  {note}")

    # wykres słupkowy: dokładność końcowa dla każdego K
    labels = [str(K) for K in Ks]
    values = [100 * results[K][-1] for K in Ks]
    colors = ["tab:orange" if K in related_to_28 else "tab:blue" for K in Ks]
    plt.bar(labels, values, color=colors)
    plt.ylim(min(values) - 1, max(values) + 0.5)
    plt.xlabel("K (orange = divisor/multiple of 28)")
    plt.ylabel("test accuracy [%]")
    plt.title("Best network from task 2 with CustomLayer as first layer")
    plt.grid(True, axis="y")
    plot_dir = "best_network_custom_layer_results.png"
    plt.savefig(plot_dir)
    print(f"\nPlot saved: {plot_dir}")
