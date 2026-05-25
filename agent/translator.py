from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from .definitions import TranslationOutput
from .utils import ModelManager


class Translator:
    # MODEL_NAME = "llama-3.3-70b-versatile"
    MODEL_NAME = "gemini-3.1-flash-lite"

    parser = PydanticOutputParser(pydantic_object=TranslationOutput)

    PROMPT_TEMPLATE = ChatPromptTemplate(
        messages=[
            ('system',
             "You are an expert translator. Your format instructions: {format_instructions}"),
            ('user', "Translate this from {input_language} to {output_language} given the context: \"{user_provided_context}\". Additional context from previous translator: \"{translator_comment}\".\nText to translate: \"{original_text}\"")
        ],
        input_variables=["input_languages", "original_text", "output_language", "user_provided_context", "translator_comment"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    def __init__(self):
        self.model_manager = ModelManager(self.MODEL_NAME)
        self.model = self.model_manager.initialize_model()

    def translate(self, original_text: str, output_language: str, input_language: str = "English", user_provided_context: str = "DID NOT PROVIDE", translator_comment: str = "DID NOT PROVIDE"):
        prompt = self.PROMPT_TEMPLATE.invoke({
            "original_text": original_text,
            "input_language": input_language,
            "output_language": output_language,
            "user_provided_context": user_provided_context,
            "translator_comment": translator_comment
        })
        result = self.model.invoke(prompt)
        return self.parser.invoke(result)
