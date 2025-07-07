from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
import translator

class State(TypedDict):
    original_text: str
    output_language: str
    translated_text: str


def translate_english_to_other(state: State):
    result = translator.invoke(original_text=state["original_text"], output_language=state["output_language"], input_language="English")
    return { "translated_text": result }

def translate_other_to_english(state: State):
    result = translator.invoke(original_text=state["original_text"], output_language="English", input_language=state["output_language"])
    return { "reverse_translated_text": result }

def confidence_rater(state: State):
    result = translator
    

def show_graph(graph):
    from PIL import Image
    import io

    png_data = graph.get_graph().draw_mermaid_png()
    image = Image.open(io.BytesIO(png_data))
    image.show()

graph_builder = StateGraph(State)

graph_builder.add_node("translate_english_to_other", translate_english_to_other)
graph_builder.add_node("translate_other_to_english", translate_other_to_english)
graph_builder.add_node("confidence_rater", confidence_rater)

graph_builder.add_edge(START, "translate_english_to_other")
graph_builder.add_edge("translate_english_to_other", "translate_other_to_english")
graph_builder.add_edge("translate_other_to_english", END)

def main():
    graph = graph_builder.compile()
    # show_graph(graph)
    original_text = input().strip()
    output_language = input().strip()
    result = graph.invoke({ 
        "original_text": original_text,
        "output_language": output_language
    })
    print(result)
    

if __name__ == "__main__":
    main()
