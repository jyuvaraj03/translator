import getpass
from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

class CorrectnessEvaluation(BaseModel):
    rating: str = Field(description="Rating of the correctness of the translation on a scale of 1-100.")
    what_went_wrong: str = Field(description="If the correctness rating is not 100, then explain why")

parser = PydanticOutputParser(pydantic_object=CorrectnessEvaluation)

PROMPT_TEMPLATE = ChatPromptTemplate(
    messages=[
        ('system', "You are an expert translator and you're tasked with evaluating the accuracy of the translation.\n{format_instructions}"),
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
    print("\n\nCorrectness evaluator prompt\n\n")
    print(prompt)
    result = model.invoke(prompt)
    print("\n\nCorrectness evaluator result\n\n")
    print(result)
    return result.content