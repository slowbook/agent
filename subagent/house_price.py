from datetime import date
import math

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: int
    date: date
    bedrooms: int
    bathrooms: float
    sqft_living: float
    sqft_lot: float
    floors: float
    waterfront: int
    view: int
    condition: int
    grade: int
    sqft_above: float
    sqft_basement: float
    yr_built: int
    yr_renovated: int
    zipcode: int
    lat: float
    long: float
    sqft_living15: float
    sqft_lot15: float

class HousePriceInput(BaseModel):
    features: HouseFeatures

# @tool(args_schema=HousePriceInput)
@tool
def predict_house_price(features: HouseFeatures) -> dict:
    """Predict a house price using the deployed regression model.

    Every HouseFeatures field is required. Ask the user for missing,
    null or blank values before calling. Never invent property values.
    """
    url = "https://house-price-prediction-wwdw.onrender.com/predict"

    try:
        with httpx.Client(timeout=90.0) as client:
            response = client.post(
                url,
                json=features.model_dump(mode="json"),
            )

        if not response.is_success:
            return {
                "error": "House-price API rejected the request.",
                "status_code": response.status_code,
                "detail": response.text[:1000],
            }

        data = response.json()
        price = data.get("predicted_price") if isinstance(data, dict) else None

        if (
            isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not math.isfinite(price)
        ):
            return {"error": "API returned an invalid predicted_price."}

        return {"predicted_price": price}

    except httpx.TimeoutException:
        return {"error": "Prediction API timed out. Please try again."}
    except httpx.RequestError:
        return {"error": "Could not connect to the prediction API."}
    except ValueError:
        return {"error": "Prediction API returned invalid JSON."}