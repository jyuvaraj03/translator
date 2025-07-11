import re
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
import agent.translator as translator
import agent.correctness_evaluator as correctness_evaluator
from agent.logger import logger

MAX_TRANSLATION_RETRIES = 2

class State(TypedDict):
    original_text: str
    output_language: str
    translated_text: str
    reverse_translated_text: str
    correctness_evaluation: correctness_evaluator.CorrectnessEvaluation
    retries: int

def extract_additional_context(state: State):
    if not state.get("correctness_evaluation"): return "None"
 
    return state["correctness_evaluation"].what_went_wrong

def translate_english_to_other(state: State):
    result = translator.invoke(original_text=state["original_text"], output_language=state["output_language"], input_language="English", additional_context=extract_additional_context(state))
    return { "translated_text": result, "retries": state.get("retries", 0) + 1 }

def rate_correctness(state: State):
    result = correctness_evaluator.invoke(original_text=state["original_text"], translated_text=state["translated_text"], output_language=state["output_language"], input_language="English")
    return { "correctness_evaluation": result }

def show_graph(graph):
    from PIL import Image
    import io

    png_data = graph.get_graph().draw_mermaid_png()
    image = Image.open(io.BytesIO(png_data))
    image.show()

def conditional_router(state: State):
    if state["retries"] > MAX_TRANSLATION_RETRIES or state["correctness_evaluation"].evaluation != correctness_evaluator.EvaluationEnum.YELLOW:
        return "formatter"
    else:
        return "translator"
    
def check_and_fix_formatting(state: State):
    original_text = state["original_text"]
    translated_text = state["translated_text"]
    quoted_str_pattern = r'".+"'
    if not (re.search(quoted_str_pattern, original_text) and re.search(quoted_str_pattern, translated_text)):
        return { "translated_text": state["translated_text"].strip('"') }
    return {}

graph_builder = StateGraph(State)

graph_builder.add_node("translator", translate_english_to_other)

graph_builder.add_edge(START, "translator")
graph_builder.add_edge("translator", END)

graph_builder.add_node("translator", translate_english_to_other)
graph_builder.add_node("correctness_rater", rate_correctness)
graph_builder.add_node("formatter", check_and_fix_formatting)

graph_builder.add_edge(START, "translator")
graph_builder.add_edge("translator", "correctness_rater")
graph_builder.add_conditional_edges("correctness_rater", conditional_router)
graph_builder.add_edge("formatter", END)

# TODO: Avoid returning a primitive
def extract_translation(result: State):
    if result["correctness_evaluation"].evaluation == correctness_evaluator.EvaluationEnum.GREEN:
        return result["translated_text"]
    else:
        return ""

def invoke(original_text: str, output_language: str):
    graph = graph_builder.compile()
    result = graph.invoke({ 
        "original_text": original_text,
        "output_language": output_language
    })
    logger.info(result)
    return extract_translation(result)

def main():
    original_text = input().strip()
    output_language = input().strip()
    return invoke(original_text, output_language)

if __name__ == "__main__":
    main()
