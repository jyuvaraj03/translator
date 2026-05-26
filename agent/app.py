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
        result = self.invoke(original_text, output_language, user_provided_context)
        extracted_result = { "translated_text": result["translated_text"], "translator_comment": result["translator_comment"] }
        print(extracted_result)
        return extracted_result


if __name__ == "__main__":
    app = TranslationApp()
    app.run_cli()
