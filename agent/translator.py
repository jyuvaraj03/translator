from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from .utils import ModelManager


class Translator:
    PROMPT_TEMPLATE = ChatPromptTemplate([
        ('system', "You are an expert translator. Only give the translation as the output"),
        ('user', "Translate this from {input_language} to {output_language}. Context from earlier translation attempt: {additional_context}\n Text to translate: \"{original_text}\"")
    ])
    MODEL_NAME = "llama-3.3-70b-versatile"

    def __init__(self):
        self.model_manager = ModelManager(self.MODEL_NAME)
        self.model = self.model_manager.initialize_model()

    def translate(self, original_text: str, output_language: str, input_language: str = "English", additional_context: str = "None") -> str:
        prompt = self.PROMPT_TEMPLATE.invoke({
            "original_text": original_text,
            "input_language": input_language,
            "output_language": output_language,
            "additional_context": additional_context
        })
        result = self.model.invoke(prompt)
        return result.content
