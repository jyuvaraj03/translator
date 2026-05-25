from agent.app import TranslationApp

from dotenv import load_dotenv
from langsmith import Client
from langchain_core.prompts import ChatPromptTemplate
from openevals.llm import create_llm_as_judge
from agent.utils import ModelManager


MODEL_NAME = "gemini-2.5-flash"
SYSTEM_PROMPT = """
You are an expert at comparing two translations to determine if they convey the same meaning, tone, and intent. Your task is to assess whether the provided translation is close enough to the reference translation, according to semantic fidelity and linguistic appropriateness.

<Rubric>
A correct answer:
- Conveys the same core meaning and intent as the reference translation
- Preserves important factual, logical, and relational elements
- May use different phrasing, synonyms, or sentence structure as long as the meaning remains unchanged
- Maintains appropriate tone, register, and formality for the context
- Is fluent and grammatically correct in the target language

An incorrect answer:
- Omits, adds, or changes important meaning (e.g. negation, quantity, relationships)
- Substitutes critical terms inaccurately (especially domain-specific terms)
- Uses incorrect tone or register that alters the communicative intent
- Contains major grammatical or fluency issues that impede understanding
- Wraps the translation in an extra quotes when it wasn't present in the original text
</Rubric>

<Instructions>
- Read both the reference translation and the provided translation carefully
- Extract the key facts, relationships, actions, and intentions from both
- Compare these elements to determine if they match
- Focus on meaning over surface wording; ignore harmless rephrasings
- Return a judgment on whether the translation is close enough (True/False)
- Include a short explanation that justifies your judgment based on specific points of similarity or difference
</Instructions>

<Reminder>
- Different words with the same semantic meaning are acceptable (e.g. “give” vs “hand over”)
- Differences in sentence order or structure are acceptable if the meaning and emphasis are preserved
- Be strict with any differences that change the intent, facts, or emotional tone
- Fluency issues alone do not disqualify a translation unless they affect understanding
</Reminder>
"""

HUMAN_PROMPT = """
Please grade the following example according to the above instructions:

<example>
<input>
Original text: {original_text}
Output language: {output_language}
Context: {user_provided_context}
</input>

<output>
{translated_text}
</output>

<reference_outputs>
{reference_translated_text}
</reference_outputs>
</example>
"""

app = TranslationApp()


def target(inputs: dict):
    result = app.invoke(
        inputs["original_text"], inputs["output_language"], inputs["user_provided_context"])
    return result


def _init_model_():
    model_manager = ModelManager(MODEL_NAME)
    return model_manager.initialize_model()


def correctness_evaluator(inputs: dict, outputs: dict, reference_outputs: dict):
    print("correctness_evaluator kwargs")
    print(inputs)
    print(outputs)
    print(reference_outputs)
    prompt = ChatPromptTemplate(messages=[
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT)
    ],
        input_variables=[
            "original_text",
            "output_language",
            "user_provided_context",
            "translated_text",
            "reference_translated_text"
    ])
    print(prompt)
    print(type(prompt))

    evaluator = create_llm_as_judge(
        prompt=prompt,
        feedback_key="correctness",
        judge=_init_model_()
    )

    eval_result = evaluator(
        original_text=inputs.get("original_text"),
        output_language=inputs.get("output_language"),
        user_provided_context=inputs.get("user_provided_context") or "DID NOT PROVIDE",
        translated_text=outputs.get("translated_text"),
        reference_translated_text=reference_outputs.get("translated_text")
    )
    return eval_result

def conditional_evaluator(inputs: dict, outputs: dict, reference_outputs: dict):
    # when translator comment is present on the reference output, the translation could be ambiguous.
    # so only check whether the both output and reference output contain a translator comment
    if reference_outputs['translator_comment'] or outputs['translator_comment']:
        return bool(reference_outputs['translator_comment']) and bool(outputs['translator_comment'])

    return correctness_evaluator(inputs, outputs, reference_outputs)

def experiment():
    client = Client()
    experiment_results = client.evaluate(
        target,
        data="4556224b-a0f8-482b-a9fe-1a86e9827ed8",
        # data="28b7af39-f8bb-4e59-a93a-253d7e031fc1",
        evaluators=[
            conditional_evaluator,
        ],
        experiment_prefix="translator-eval",
        max_concurrency=2,
    )
    print(experiment_results)


if __name__ == "__main__":
    load_dotenv()
    experiment()
