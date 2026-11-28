"""FastAPI app serving the census income model.

Run locally from the project root:
    uv run uvicorn main:app --reload
Interactive docs: http://127.0.0.1:8000/docs
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict

from starter.config import CAT_FEATURES, MODEL_DIR
from starter.ml import inference, load_model, process_data

EXAMPLE: dict[str, Any] = {
    "age": 39,
    "workclass": "State-gov",
    "fnlgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


def to_hyphen(name: str) -> str:
    """Map Python field names to the CSV column names: education_num -> education-num."""
    return name.replace("_", "-")


class CensusData(BaseModel):
    """One person's census record, using the original (hyphenated) column names."""

    model_config = ConfigDict(
        alias_generator=to_hyphen,
        validate_by_name=True,
        json_schema_extra={"examples": [EXAMPLE]},
    )

    age: int
    workclass: str
    fnlgt: int
    education: str
    education_num: int
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int
    capital_loss: int
    hours_per_week: int
    native_country: str


class Prediction(BaseModel):
    prediction: Literal["<=50K", ">50K"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Load the model, encoder and label binarizer once, at startup."""
    app.state.model, app.state.encoder, app.state.lb = load_model(MODEL_DIR)
    yield


app = FastAPI(
    title="Census Income Prediction API",
    description="Predicts whether income exceeds $50K/yr from census data.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def welcome() -> dict[str, str]:
    return {"message": "Welcome to the Census Income Prediction API"}


@app.post("/predict")
async def predict(data: CensusData, request: Request) -> Prediction:
    state = request.app.state
    df = pd.DataFrame([data.model_dump(by_alias=True)])
    X, _, _, _ = process_data(
        df,
        categorical_features=CAT_FEATURES,
        training=False,
        encoder=state.encoder,
        lb=state.lb,
    )
    pred = inference(state.model, X)
    return Prediction(prediction=state.lb.inverse_transform(pred)[0])
