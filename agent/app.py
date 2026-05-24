from agent.graph import TranslationGraph


class TranslationApp:
    def invoke(self, original_text: str, output_language: str, user_provided_context: str = "DID NOT PROVIDE"):
        graph = TranslationGraph()
        result = graph.invoke(original_text=original_text, output_language=output_language, user_provided_context=user_provided_context)
        return result

    def run_cli(self):
        original_text = input("Enter text to translate: ").strip()
        output_language = input("Enter output language: ").strip()
        user_provided_context = input("Enter user provided context: ").strip()
        print(self.invoke(original_text, output_language, user_provided_context))


if __name__ == "__main__":
    app = TranslationApp()
    app.run_cli()
