import getpass
from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model

class ModelManager:
    DEFAULT_MODEL_PROVIDER = "groq"

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model_provider = self.DEFAULT_MODEL_PROVIDER
        self._load_environment()

    def _load_environment(self):
        load_dotenv()
        if not os.environ.get("GROQ_API_KEY"):
            os.environ["GROQ_API_KEY"] = getpass.getpass("Enter API key for Groq: ")

    def initialize_model(self):
        return init_chat_model(self.model_name, model_provider=self.model_provider)
