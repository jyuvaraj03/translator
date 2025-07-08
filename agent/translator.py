import getpass
from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from agent.logger import logger

PROMPT_TEMPLATE = ChatPromptTemplate([
    ('system', "You are an expert translator. Only give the translation as the output"),
    ('user', "Translate this from {input_language} to {output_language}. Context from earlier translation attempt: {additional_context}\n Text to translate: \"{original_text}\"")
])

def _init_model_():
    load_dotenv()
    if not os.environ.get("GROQ_API_KEY"):
      os.environ["GROQ_API_KEY"] = getpass.getpass("Enter API key for Groq: ")
    return init_chat_model("llama-3.3-70b-versatile", model_provider="groq")

def invoke(original_text: str, output_language: str, input_language: str = "English", additional_context: str = "None"):
    model = _init_model_()
    prompt = PROMPT_TEMPLATE.invoke({ "original_text": original_text, "input_language": input_language, "output_language": output_language, "additional_context": additional_context })
    logger.debug(prompt)
    result = model.invoke(prompt)
    return result.content