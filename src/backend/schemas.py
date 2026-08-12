from pydantic import BaseModel
from typing import List

class ClassConfidence(BaseModel):
    label: str
    confidence: float

class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: List[ClassConfidence]
    description: str
    recommendation: str
