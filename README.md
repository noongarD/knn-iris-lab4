# KNN - klasyfikacja zbioru Iris (Laboratorium 4)

Anonimowy projekt laboratoryjny prezentujący klasyfikację zbioru Iris
za pomocą algorytmu K-nearest neighbors.

## Uruchomienie

```bash
python -m pip install -r requirements.txt
python knn_iris_lab4.py
```

Wyniki zostaną zapisane w katalogu `knn_lab4_outputs`.

## Zawartość

- `knn_iris_lab4.py` - kod eksperymentu,
- `raport_knn_lab4.pdf` - anonimowy raport laboratoryjny,
- `knn_lab4_outputs/accuracy_results.csv` - dokładność dla kolejnych wartości N,
- `knn_lab4_outputs/summary.json` - podsumowanie najlepszego modelu,
- `knn_lab4_outputs/*.png` - wykresy, macierz konfuzji i granice decyzyjne.

## Zakres eksperymentu

- zbiór Iris z `scikit-learn`,
- podział danych 70/30 ze stratyfikacją,
- porównanie liczby sąsiadów od 1 do 20,
- wybór najlepszego N na podstawie accuracy,
- macierz konfuzji,
- wizualizacje 2D i 3D,
- porównanie granic decyzyjnych dla różnych wartości N.
