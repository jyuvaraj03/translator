import getpass
from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

PROMPT_TEMPLATE = ChatPromptTemplate([
    ('system', "You are an expert translator. You are asked to rate the correctness of a translation on a scale of 1-100. Output only the rating as a number."),
    ('user', "Original text ({input_language}): \"{original_text}\". Translated text ({output_language}): \"{translated_text}\"")
])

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
    print(prompt)
    result = model.invoke(prompt)
    return result.content