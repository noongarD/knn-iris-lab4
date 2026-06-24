# Wstęp do sztucznej inteligencji, Lab 4
# K-nearest neighbors - klasyfikacja zbioru Iris

from pathlib import Path
import csv
import json

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay


RANDOM_STATE = 42
TEST_SIZE = 0.3
N_VALUES = range(1, 21)
OUTPUT_DIR = Path(__file__).resolve().parent / "knn_lab4_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# 1. Wczytanie danych Iris
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
class_names = iris.target_names

print("Rozmiar macierzy cech:", X.shape)
print("Liczba klas:", len(class_names))
print("Nazwy klas:", class_names)


# 2. Podział danych na zbiór uczący i testowy w proporcji 0.7 / 0.3
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("Liczba próbek treningowych:", len(X_train))
print("Liczba próbek testowych:", len(X_test))


# 3. Testowanie wielu wartości liczby sąsiadów N
results = []
for n_neighbors in N_VALUES:
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    results.append((n_neighbors, accuracy))
    print(f"N={n_neighbors:2d}, accuracy={accuracy:.4f}")

# Najlepsze N: najwyższe accuracy; przy remisie wybieramy najmniejsze N
best_n, best_accuracy = max(results, key=lambda item: (item[1], -item[0]))
print("Najlepsze N:", best_n)
print("Najlepsze accuracy:", round(best_accuracy, 4))


# 4. Ponowne uczenie modelu dla najlepszej wartości N
best_model = KNeighborsClassifier(n_neighbors=best_n)
best_model.fit(X_train, y_train)
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)

print("Macierz konfuzji:")
print(cm)


# 5. Zapis wyników do pliku CSV
with open(OUTPUT_DIR / "accuracy_results.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["N", "accuracy"])
    writer.writerows(results)


# 6. Wykres zależności accuracy od N
plt.figure(figsize=(8, 5))
plt.plot([n for n, _ in results], [acc for _, acc in results], marker="o")
plt.title("Accuracy w zależności od liczby sąsiadów N")
plt.xlabel("Liczba sąsiadów N")
plt.ylabel("Accuracy")
plt.xticks(list(N_VALUES))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "accuracy_plot.png", dpi=200)
plt.close()


# 7. Macierz konfuzji
fig, ax = plt.subplots(figsize=(6, 5))
display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_title(f"Macierz konfuzji - KNN, N={best_n}")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
plt.close()


# 8. Wizualizacja 2D - rzeczywisty podział klas na danych testowych
plt.figure(figsize=(7, 5))
scatter = plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="viridis", edgecolor="k")
plt.title("Rzeczywisty podział klas - dane testowe (2D)")
plt.xlabel(feature_names[0])
plt.ylabel(feature_names[1])
handles, _ = scatter.legend_elements()
plt.legend(handles, class_names, title="Klasy")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "scatter_true_2d.png", dpi=200)
plt.close()


# 9. Wizualizacja 2D - klasy przewidziane przez model
plt.figure(figsize=(7, 5))
scatter = plt.scatter(X_test[:, 0], X_test[:, 1], c=y_pred_best, cmap="viridis", edgecolor="k")
plt.title(f"Przewidziany podział klas - KNN, N={best_n} (2D)")
plt.xlabel(feature_names[0])
plt.ylabel(feature_names[1])
handles, _ = scatter.legend_elements()
plt.legend(handles, class_names, title="Klasy")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "scatter_pred_2d.png", dpi=200)
plt.close()


# 10. Wizualizacja 3D: sepal length, sepal width, petal length
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap="viridis", edgecolor="k", s=45)
ax.set_title("Wizualizacja 3D zbioru Iris - rzeczywiste klasy")
ax.set_xlabel(feature_names[0])
ax.set_ylabel(feature_names[1])
ax.set_zlabel(feature_names[2])
handles, _ = scatter.legend_elements()
ax.legend(handles, class_names, title="Klasy")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "scatter_3d_true.png", dpi=200)
plt.close()


# 11. Granica decyzyjna dla dwóch pierwszych cech
# Do granicy 2D uczymy osobny model tylko na dwóch pierwszych cechach.
X_2d = X[:, :2]
X_2d_train, X_2d_test, y_2d_train, y_2d_test = train_test_split(
    X_2d,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

model_2d = KNeighborsClassifier(n_neighbors=best_n)
model_2d.fit(X_2d_train, y_2d_train)

x_min, x_max = X_2d[:, 0].min() - 0.5, X_2d[:, 0].max() + 0.5
y_min, y_max = X_2d[:, 1].min() - 0.5, X_2d[:, 1].max() + 0.5
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300),
)

Z = model_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="viridis", edgecolor="k", s=45)
plt.title(f"Granica decyzyjna KNN dla dwóch pierwszych cech, N={best_n}")
plt.xlabel(feature_names[0])
plt.ylabel(feature_names[1])
handles, _ = scatter.legend_elements()
plt.legend(handles, class_names, title="Klasy")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "decision_boundary.png", dpi=200)
plt.close()


# 12. Dodatkowe granice decyzyjne dla porównania wpływu N
for n_neighbors in [1, 15]:
    comparison_model = KNeighborsClassifier(n_neighbors=n_neighbors)
    comparison_model.fit(X_2d_train, y_2d_train)
    Z = comparison_model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
    scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="viridis", edgecolor="k", s=45)
    plt.title(f"Granica decyzyjna KNN dla dwóch pierwszych cech, N={n_neighbors}")
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    handles, _ = scatter.legend_elements()
    plt.legend(handles, class_names, title="Klasy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"decision_boundary_N{n_neighbors}.png", dpi=200)
    plt.close()


# 13. Zapis krótkiego podsumowania do JSON
summary = {
    "data_shape": X.shape,
    "number_of_classes": len(class_names),
    "class_names": class_names.tolist(),
    "train_size": len(X_train),
    "test_size": len(X_test),
    "best_n": best_n,
    "best_accuracy": best_accuracy,
    "confusion_matrix": cm.tolist(),
}

with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=2, ensure_ascii=False)

print("Wykresy i wyniki zapisano w katalogu:", OUTPUT_DIR)
