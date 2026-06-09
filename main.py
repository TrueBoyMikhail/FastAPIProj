from fastapi import FastAPI
from model import IrisModel, IrisSpecies

# Инициализация приложения и загрузка модели
app = FastAPI(
    title="Iris Prediction API",
    description="API для предсказания вида ириса на основе размеров чашелистиков и лепестков."
)
model = IrisModel()


@app.get("/")
def home():
    return {"message": "API работает! Перейдите по ссылке /docs для документации и тестирования."}


@app.post("/api/predict")
def predict_species(iris: IrisSpecies):
    # Поддержка разных версий Pydantic (v1 и v2)
    data = iris.model_dump() if hasattr(iris, "model_dump") else iris.dict()

    prediction, probability = model.predict_species(
        data['sepal_length'], data['sepal_width'],
        data['petal_length'], data['petal_width']
    )

    return {
        'prediction': prediction,
        'probability': probability
    }