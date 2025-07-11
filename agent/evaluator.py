from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from .definitions import TranslationEvaluation
from .utils import ModelManager


class TranslationEvaluator:
    MODEL_NAME = "llama-3.3-70b-versatile"

    parser = PydanticOutputParser(pydantic_object=TranslationEvaluation)

    PROMPT_TEMPLATE = ChatPromptTemplate(
        messages=[
            ('system', "You are an expert translator and you're tasked with evaluating the confidence of the translation. Consider homonyms, polysemy, subject, verb, object structure and other common translation pitfalls while evaluating the confidence.\n{format_instructions}"),
            ('user', "Original text ({input_language}): \"{original_text}\". Translated text ({output_language}): \"{translated_text}\"")
        ],
        input_variables=["input_language", "original_text", "output_language", "translated_text"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    def __init__(self):
        self.model_manager = ModelManager(self.MODEL_NAME)
        self.model = self.model_manager.initialize_model()

    def evaluate(self, original_text: str, translated_text: str, output_language: str, input_language: str):
        prompt = self.PROMPT_TEMPLATE.invoke({
           "original_text": original_text,
           "translated_text": translated_text,
           "input_language": input_language,
           "output_language": output_language
        })
        result = self.model.invoke(prompt)
        parsed_result = self.parser.invoke(result)

        return parsed_result
