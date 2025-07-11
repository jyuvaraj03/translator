import functools
import re
from langgraph.graph import StateGraph, START, END
from .definitions import EvaluationEnum, State
from .evaluator import TranslationEvaluator
from .translator import Translator

class TranslationGraph:
    MAX_TRANSLATION_RETRIES = 2

    def __init__(self):
        self.translator = Translator()
        self.evaluator = TranslationEvaluator()

        self.graph_builder = StateGraph(State)
        self._build_graph()

        pass
    
    def _build_graph(self):
        self.graph_builder.add_node("translator", self._translate_english_to_other)
        self.graph_builder.add_node("correctness_rater", self._rate_translation)
        self.graph_builder.add_node("formatter", self._check_and_fix_formatting)

        self.graph_builder.add_edge(START, "translator")
        self.graph_builder.add_edge("translator", "correctness_rater")
        self.graph_builder.add_conditional_edges("correctness_rater", self._conditional_router)
        self.graph_builder.add_edge("formatter", END)

    def _extract_additional_context(self, state: State):
        if not state.get("translation_evaluation"): return "None"
     
        return state["translation_evaluation"].what_went_wrong

    def _translate_english_to_other(self, state: State):
        translator = Translator()
        result = translator.translate(original_text=state["original_text"], output_language=state["output_language"], input_language="English", additional_context=self._extract_additional_context(state))

        return { "translated_text": result, "retries": state.get("retries", 0) + 1 }

    def _rate_translation(self, state: State):
        result = self.evaluator.evaluate(original_text=state["original_text"], translated_text=state["translated_text"], output_language=state["output_language"], input_language="English")

        return { "translation_evaluation": result }

    def show(self):
        from PIL import Image
        import io

        graph = self._compile()
        png_data = graph.get_graph().draw_mermaid_png()
        image = Image.open(io.BytesIO(png_data))
        image.show()

    def _conditional_router(self, state: State):
        if state["retries"] > self.MAX_TRANSLATION_RETRIES or state["translation_evaluation"].evaluation != EvaluationEnum.YELLOW:
            return "formatter"
        else:
            return "translator"
        
    def _check_and_fix_formatting(self, state: State):
        original_text = state["original_text"]
        translated_text = state["translated_text"]
        quoted_str_pattern = r'".+"'
        if not (re.search(quoted_str_pattern, original_text) and re.search(quoted_str_pattern, translated_text)):
            return { "translated_text": state["translated_text"].strip('"') }
        return {}
    
    @functools.cache
    def _compile(self):
        return self.graph_builder.compile()        

    # TODO: Avoid returning a primitive
    def invoke(self, original_text: str, output_language: str):
        compiled_graph = self._compile()
        result = compiled_graph.invoke({ 
            "original_text": original_text,
            "output_language": output_language
        })
        if result["translation_evaluation"].evaluation == EvaluationEnum.GREEN:
            return result["translated_text"]
        return ""