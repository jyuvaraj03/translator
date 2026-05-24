from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from enum import Enum


class ReportEnum(str, Enum):
    RED = 'red'
    YELLOW = 'yellow'
    GREEN = 'green'

class AmbiguityReport(BaseModel):
    signal: ReportEnum = Field(description="Evaluation of the ambiguity of the translation. If the translation conveys the original meaning 100% accurately and there is no room for change even if additional context is present, then output green. If it could be tweaked with some suggestion, then output yellow. If it is not translatable without additional context then output red.")
    translator_comment: str = Field(description="If the signal is not green, then explain why and how to improve")

class TranslationOutput(BaseModel):
    translated_text: str = Field(description="The exact translated text without additional information")

class State(TypedDict):
    original_text: str
    output_language: str
    translated_text: str
    formatted_translated_text: str
    translator_comment: str
    user_provided_context: str
    ambiguity_report: AmbiguityReport
    translation_result: TranslationOutput
    retries: int
