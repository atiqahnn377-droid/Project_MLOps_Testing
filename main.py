
from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

model = joblib.load('models/svm_model.joblib')
scaler = joblib.load('models/scaler.joblib')

app = FastAPI()

class Inputdata(BaseModel):
    features: list

@app.get("/")
def home():
    return {"message":"API SVM Cancer are ready to used!"}

@app.post("/predict")
def predict(data: Inputdata):
    try:
        input_array = np.array(data.features).reshape(1,-1)
        scaled_data = scaler.transform(input_array)
        prediction = model.predict(scaled_data)
        result = "Cancer (Malignant)" if prediction == 0 else "Healthy (Benign)"
        return{"status":"Success","prediction_result":result}
    except Exception as e:
        return {"status":"Error", "message":str(e)}
