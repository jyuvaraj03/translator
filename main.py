from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
import translator
import correctness_evaluator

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
    if state["retries"] > MAX_TRANSLATION_RETRIES or state["correctness_evaluation"].evaluation == correctness_evaluator.EvaluationEnum.GREEN:
        return END
    else:
        return "translate_english_to_other"

graph_builder = StateGraph(State)

graph_builder.add_node("translate_english_to_other", translate_english_to_other)
graph_builder.add_node("correctness_rater", rate_correctness)

graph_builder.add_edge(START, "translate_english_to_other")
graph_builder.add_edge("translate_english_to_other", "correctness_rater")
graph_builder.add_conditional_edges("correctness_rater", conditional_router)

def main():
    graph = graph_builder.compile()
    original_text = input().strip()
    output_language = input().strip()
    result = graph.invoke({ 
        "original_text": original_text,
        "output_language": output_language
    })
    print(result)
    

if __name__ == "__main__":
    main()
