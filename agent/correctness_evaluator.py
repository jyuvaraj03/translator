import getpass
from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from enum import Enum
from agent.logger import logger

class EvaluationEnum(str, Enum):
    RED = 'red'
    YELLOW = 'yellow'
    GREEN = 'green'

class CorrectnessEvaluation(BaseModel):
    evaluation: EvaluationEnum = Field(description="Evaluation of the translation. If the translation conveys the original meaning 100% accurately, then output green. If it could be tweaked with some suggestion, then output yellow. If it is not translatable without additional context then output red.")
    what_went_wrong: str = Field(description="If the evaluation is not green, then explain why and how to improve")

parser = PydanticOutputParser(pydantic_object=CorrectnessEvaluation)

PROMPT_TEMPLATE = ChatPromptTemplate(
    messages=[
        ('system', "You are an expert translator and you're tasked with evaluating the confidence of the translation. Consider homonyms, polysemy, subject, verb, object structure and other common translation pitfalls while evaluating the confidence.\n{format_instructions}"),
        ('user', "Original text ({input_language}): \"{original_text}\". Translated text ({output_language}): \"{translated_text}\"")
    ],
    input_variables=["input_language", "original_text", "output_language", "translated_text"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

def _init_model_():
    load_dotenv()
    if not os.environ.get("GROQ_API_KEY"):
      os.environ["GROQ_API_KEY"] = getpass.getpass("Enter API key for Groq: ")
    return init_chat_model("llama-3.3-70b-versatile", model_provider="groq")

def invoke(original_text: str, translated_text: str, output_language: str, input_language: str):
    model = _init_model_()
    prompt = PROMPT_TEMPLATE.invoke({
       "original_text": original_text,
       "translated_text": translated_text,
       "input_language": input_language,
       "output_language": output_language
    })
    logger.debug("\n\nCorrectness evaluator prompt\n\n")
    logger.debug(prompt)
    result = model.invoke(prompt)
    logger.debug("\n\nCorrectness evaluator result\n\n")
    logger.debug(result)
    logger.debug(parser.invoke(result))
    logger.debug("\n\nCorrectness evaluator END\n\n")
    parsed_result = parser.invoke(result)
    return parsed_result