from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from enum import Enum


class EvaluationEnum(str, Enum):
    RED = 'red'
    YELLOW = 'yellow'
    GREEN = 'green'


class TranslationEvaluation(BaseModel):
    evaluation: EvaluationEnum = Field(description="Evaluation of the translation. If the translation conveys the original meaning 100% accurately, then output green. If it could be tweaked with some suggestion, then output yellow. If it is not translatable without additional context then output red.")
    what_went_wrong: str = Field(description="If the evaluation is not green, then explain why and how to improve")


class State(TypedDict):
    original_text: str
    output_language: str
    translated_text: str
    reverse_translated_text: str
    translation_evaluation: TranslationEvaluation
    retries: int
