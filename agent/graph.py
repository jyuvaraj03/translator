import functools
import re
from langgraph.graph import StateGraph, START, END
from .definitions import ReportEnum, State
from .ambiguity_detector import AmbiguityDetector
from .translator import Translator

class TranslationGraph:

    def __init__(self):
        self.translator = Translator()
        self.ambiguity_detector = AmbiguityDetector()

        self.graph_builder = StateGraph(State)
        self._build_graph()

    def _build_graph(self):
        self.graph_builder.add_node("translator", self._translate_english_to_other)
        self.graph_builder.add_node("ambiguity_detector", self._detect_ambiguity)
        self.graph_builder.add_node("formatter", self._check_and_fix_formatting)

        self.graph_builder.add_edge(START, "translator")
        self.graph_builder.add_edge("translator", "ambiguity_detector")
        self.graph_builder.add_edge("ambiguity_detector", "formatter")
        self.graph_builder.add_edge("formatter", END)

    def _extract_translator_comment(self, state: State):
        if not state.get("ambiguity_report"): return "None"

        return state["ambiguity_report"].translator_comment

    def _translate_english_to_other(self, state: State):
        translator = Translator()
        result = translator.translate(
                original_text=state["original_text"],
                output_language=state["output_language"],
                input_language="English",
                user_provided_context=state["user_provided_context"],
        )

        return { "translation_result": result }

    def _detect_ambiguity(self, state: State):
        ambiguity_report = self.ambiguity_detector.detect(original_text=state["original_text"], raw_translated_text=state["translation_result"].raw_translated_text, output_language=state["output_language"], input_language="English", user_provided_context=state["user_provided_context"])

        result = { "ambiguity_report": ambiguity_report, "translator_comment": None }
        if ambiguity_report.signal != ReportEnum.GREEN:
            result = result | { "translator_comment": ambiguity_report.translator_comment }
        return result

    def _check_and_fix_formatting(self, state: State):
        original_text = state["original_text"]
        raw_translated_text = state["translation_result"].raw_translated_text
        quoted_str_pattern = r'".+"'
        if not (re.search(quoted_str_pattern, original_text) and re.search(quoted_str_pattern, raw_translated_text)):
            return { "translated_text": raw_translated_text.strip('"') }
        return { "translated_text": raw_translated_text }

    @functools.cache
    def _compile(self):
        return self.graph_builder.compile()

    def invoke(self, original_text: str, output_language: str, user_provided_context: str):
        compiled_graph = self._compile()
        normalized_user_provided_context = user_provided_context or "No context provided"
        result = compiled_graph.invoke({
            "original_text": original_text,
            "output_language": output_language,
            "user_provided_context": normalized_user_provided_context
        })

        return result
