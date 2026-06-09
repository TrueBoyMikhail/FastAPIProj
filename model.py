import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from pydantic import BaseModel
import joblib
import os


# 1. Класс для валидации входящих JSON-данных от пользователя
class IrisSpecies(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# 2. Класс для обучения модели и выполнения предсказаний
class IrisModel:
    def __init__(self):
        url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
        self.df = pd.read_csv(url, header=None)
        self.df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]

        self.model_fname_ = 'iris_model.pkl'

        # Загрузка модели, если она сохранена, иначе обучение с нуля
        if os.path.exists(self.model_fname_):
            try:
                self.model = joblib.load(self.model_fname_)
            except Exception:
                self.model = self._train_model()
                joblib.dump(self.model, self.model_fname_)
        else:
            self.model = self._train_model()
            joblib.dump(self.model, self.model_fname_)

    def _train_model(self):
        X = self.df.drop('species', axis=1)
        y = self.df['species']
        rfc = RandomForestClassifier()
        model = rfc.fit(X, y)
        return model

    def predict_species(self, sepal_length, sepal_width, petal_length, petal_width):
        data_in = [[sepal_length, sepal_width, petal_length, petal_width]]
        prediction = self.model.predict(data_in)
        probability = self.model.predict_proba(data_in).max()
        return str(prediction[0]), float(probability)