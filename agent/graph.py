import functools
import re
from langgraph.graph import StateGraph, START, END
from .definitions import EvaluationEnum, State
from .evaluator import TranslationEvaluator
from .ambiguity_detector import AmbiguityDetector
from .translator import Translator

class TranslationGraph:
    MAX_TRANSLATION_RETRIES = 2

    def __init__(self):
        self.translator = Translator()
        self.ambiguity_detector = AmbiguityDetector()

        self.graph_builder = StateGraph(State)
        self._build_graph()

    def _build_graph(self):
        self.graph_builder.add_node("translator", self._translate_english_to_other)
        self.graph_builder.add_node("ambiguity_detector", self._detect_ambiguity)
        # self.graph_builder.add_node("correctness_rater", self._rate_translation)
        self.graph_builder.add_node("formatter", self._check_and_fix_formatting)

        self.graph_builder.add_edge(START, "translator")
        self.graph_builder.add_edge("translator", "ambiguity_detector")
        self.graph_builder.add_conditional_edges("ambiguity_detector", self._conditional_router)
        self.graph_builder.add_edge("formatter", END)

    def _extract_additional_context(self, state: State):
        if not state.get("translation_evaluation"): return "None"

        return state["translation_evaluation"].what_went_wrong

    def _extract_translator_comment(self, state: State):
        if not state.get("ambiguity_evaluation"): return "None"

        return state["ambiguity_evaluation"].translator_comment

    def _translate_english_to_other(self, state: State):
        translator = Translator()
        translator_comment = self._extract_translator_comment(state)
        result = translator.translate(
                original_text=state["original_text"],
                output_language=state["output_language"],
                input_language="English",
                user_provided_context=state["user_provided_context"],
                translator_comment=translator_comment
        )

        return { "translation_result": result, "retries": state.get("retries", 0) + 1 }

    def _detect_ambiguity(self, state: State):
        ambiguity_evaluation = self.ambiguity_detector.detect(original_text=state["original_text"], translated_text=state["translation_result"].translated_text, output_language=state["output_language"], input_language="English", user_provided_context=state["user_provided_context"])

        return { "ambiguity_evaluation": ambiguity_evaluation }

    def _conditional_router(self, state: State):
        if state["retries"] > self.MAX_TRANSLATION_RETRIES or state["ambiguity_evaluation"].evaluation != EvaluationEnum.YELLOW:
            return "formatter"
        else:
            return "translator"

    def _check_and_fix_formatting(self, state: State):
        original_text = state["original_text"]
        translated_text = state["translation_result"].translated_text
        quoted_str_pattern = r'".+"'
        if not (re.search(quoted_str_pattern, original_text) and re.search(quoted_str_pattern, translated_text)):
            return { "formatted_translated_text": translated_text.strip('"') }
        return {}

    @functools.cache
    def _compile(self):
        return self.graph_builder.compile()

    def invoke(self, original_text: str, output_language: str, user_provided_context: str):
        compiled_graph = self._compile()
        result = compiled_graph.invoke({ 
            "original_text": original_text,
            "output_language": output_language,
            "user_provided_context": user_provided_context
        })

        translator_comment = ""
        if result["ambiguity_evaluation"].evaluation != EvaluationEnum.GREEN:
            translator_comment = self._extract_translator_comment(result)

        return { "translated_text": result["formatted_translated_text"], "translator_comment": translator_comment }
