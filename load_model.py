import joblib
import numpy as np

#Wczytanie przez joblib
model_joblib = joblib.load('model_iris_v1.joblib')
# Przykładowy rekord do predykcji
# [długość działki, szerokość działki, długość płatka, szerokość płatka]
przyklad = np.array([[5.1, 3.5, 1.4, 0.2]])

# Predykcja
wynik_joblib = model_joblib.predict(przyklad)
nazwy_gatunkow = ['Iris Setosa', 'Iris Versicolor', 'Iris Virginica']

print(f"Predykcja (joblib): {nazwy_gatunkow[wynik_joblib[0]]}")
