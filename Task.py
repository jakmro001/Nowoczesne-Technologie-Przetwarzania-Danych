from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
import pandas as pd
import joblib

#df = pd.DataFrame(data.data, columns=data.feature_names)
#df['target'] = data.target # dodajemy kolumnę z etykietami (0, 1, 2)

# print(df.shape,"\n", df.describe(), "\n", df.dtypes ,"\n", df.head()) #Podstawowa analiza danych

data = load_iris()
X = data.data #Cechy
Y = data.target  #Etykiety

#Podział na dane treningowe i testowe
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size = 0.2, random_state = 42
)
print(f"Dane treningowe: {X_train.shape[0]} próbek")
print(f"Dane testowe: {X_test.shape[0]} próbek")

#Tworzenie i trenowanie modelu
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train) #tutaj model się uczy

#Przewidywanie na danych testowych
Y_pred = model.predict(X_test)

#Metryki
print(f"Accuracy:  {accuracy_score(Y_test, Y_pred):.2f}")
print(f"Precision: {precision_score(Y_test, Y_pred, average='macro'):.2f}")
print(f"Recall:    {recall_score(Y_test, Y_pred, average='macro'):.2f}")

joblib.dump(model, 'model_iris_v1.joblib') #przy scikit-learn lepiej joblib
print("Model zapisany:")
