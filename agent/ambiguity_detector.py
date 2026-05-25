from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from .definitions import AmbiguityReport
from .utils import ModelManager


class AmbiguityDetector:
    # MODEL_NAME = "llama-3.3-70b-versatile"
    MODEL_NAME = "gemini-3.1-flash-lite"

    parser = PydanticOutputParser(pydantic_object=AmbiguityReport)

    PROMPT_TEMPLATE = ChatPromptTemplate(
        messages=[
            ('system', "You are a very cautious expert translator and you're tasked with evaluating the ambiguity of the translation from the original text to the translated text. Consider homonyms, polysemy, subject, verb, object structure and other common translation pitfalls while evaluating the confidence.\n{format_instructions}"),
            ('user', "Original text ({input_language}): \"{original_text}\".\nContext about original text: \"{user_provided_context}\".\nTranslated text ({output_language}): \"{translated_text}\"")
        ],
        input_variables=["input_language", "original_text", "output_language", "translated_text", "user_provided_context"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    def __init__(self):
        self.model_manager = ModelManager(self.MODEL_NAME)
        self.model = self.model_manager.initialize_model()

    def detect(self, original_text: str, translated_text: str, output_language: str, input_language: str, user_provided_context: str):
        prompt = self.PROMPT_TEMPLATE.invoke({
           "original_text": original_text,
           "translated_text": translated_text,
           "input_language": input_language,
           "output_language": output_language,
           "user_provided_context": user_provided_context
        })
        result = self.model.invoke(prompt)
        parsed_result = self.parser.invoke(result)

        return parsed_result
