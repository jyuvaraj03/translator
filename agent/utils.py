import getpass
from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from google.oauth2 import service_account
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
        llm = ChatGoogleGenerativeAI(model=self.model_name, api_key=os.environ["GOOGLE_API_KEY"])
        return llm
