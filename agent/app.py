from agent.graph import TranslationGraph


class TranslationApp:
    def invoke(self, original_text: str, output_language: str):
        graph = TranslationGraph()
        result = graph.invoke(original_text=original_text, output_language=output_language)
        return result

    def run_cli(self):
        original_text = input("Enter text to translate: ").strip()
        output_language = input("Enter output language: ").strip()
        print(self.invoke(original_text, output_language))


if __name__ == "__main__":
    app = TranslationApp()
    app.run_cli()
