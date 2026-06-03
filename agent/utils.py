from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

class ModelManager:
    DEFAULT_MODEL_PROVIDER = "google_genai"

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model_provider = self.DEFAULT_MODEL_PROVIDER
        self._load_environment()

    def _load_environment(self):
        load_dotenv()

    def initialize_model(self):
        llm = ChatGoogleGenerativeAI(model=self.model_name, vertexai=True)
        return llm
