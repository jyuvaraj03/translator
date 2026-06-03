from agent.app import TranslationApp

from dotenv import load_dotenv
from langsmith import Client
from langchain_core.prompts import ChatPromptTemplate
from openevals.llm import create_llm_as_judge
from agent.utils import ModelManager
import math
import time


MODEL_NAME = "gemini-3.5-flash"
SYSTEM_PROMPT = """
You are an expert at comparing two translations to determine if they convey the same meaning, tone, and intent. Your task is to assess whether the provided translation is close enough to the reference translation, according to semantic fidelity and linguistic appropriateness.

<Rubric>
A correct answer:
- Conveys the same core meaning and intent as the reference translation
- Preserves important factual, logical, and relational elements
- May use different phrasing, synonyms, or sentence structure as long as the meaning remains unchanged
- Maintains appropriate tone, register, and formality for the context
- Is fluent and grammatically correct in the target language
- Uses the same polite/informal imperatives or pronouns as the reference translation

An incorrect answer:
- Omits, adds, or changes important meaning (e.g. negation, quantity, relationships)
- Substitutes critical terms inaccurately (especially domain-specific terms)
- Uses incorrect tone or register that alters the communicative intent
- Contains major grammatical or fluency issues that impede understanding
- Wraps the translation in an extra quotes when it wasn't present in the original text
- Uses an impolite imperative or pronoun when the reference translation contains a polite imperative and vice versa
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
    app_invocation_result = app.invoke(
        inputs["original_text"], inputs["output_language"], inputs["user_provided_context"]
    )
    return {
        "translated_text": app_invocation_result["translated_text"],
        "translator_comment": app_invocation_result["translator_comment"]
    }


def _init_model_():
    model_manager = ModelManager(MODEL_NAME)
    return model_manager.initialize_model()


def is_correct(inputs: dict, outputs: dict, reference_outputs: dict):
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

    evaluator = create_llm_as_judge(
        prompt=prompt,
        feedback_key="is_correct",
        judge=_init_model_()
    )

    eval_result = evaluator(
        original_text=inputs.get("original_text"),
        output_language=inputs.get("output_language"),
        user_provided_context=inputs.get(
            "user_provided_context") or "No context provided",
        translated_text=outputs.get("translated_text"),
        reference_translated_text=reference_outputs.get("translated_text")
    )
    return eval_result


def matches_translator_comment(inputs: dict, outputs: dict, reference_outputs: dict):
    # when translator comment is present on the reference output, the translation could be ambiguous.
    # so only check whether the both output and reference output contain a translator comment

    return bool(reference_outputs['translator_comment']) == bool(outputs['translator_comment'])


def calculate_consolidated_score(feedback_stats: dict) -> float:
    if not feedback_stats:
        return float('nan')

    print("\n\nCalculating\n")
    print(feedback_stats)
    correctness_score = feedback_stats.get('is_correct', {}).get('avg', 0)
    translator_comment_presence_score = feedback_stats.get(
        'matches_translator_comment', {}).get('avg', 0)

    # weighted consolidated score
    return (0.7 * correctness_score) + (0.3 * translator_comment_presence_score)


def run_post_evaluation_feedback(client, experiment_name):
    results = client.get_experiment_results(
        name=experiment_name,
    )

    print(results)

    for example_with_runs in results['examples_with_runs']:
        for run in example_with_runs.runs:
            if run.feedback_stats:
                score = calculate_consolidated_score(run.feedback_stats)
                if not math.isnan(score):
                    client.create_feedback(
                        run_id=run.id,
                        key="composite_score",
                        score=float(score)
                    )


def experiment():
    client = Client()
    experiment_results = client.evaluate(
        target,
        data="56535094-8b76-44da-8084-81b1757bf734",
        evaluators=[
            is_correct,
            matches_translator_comment
        ],
        experiment_prefix="translator-eval",
        max_concurrency=2,
    )
    print(experiment_results)

    time.sleep(10)

    run_post_evaluation_feedback(client, experiment_results.experiment_name)


if __name__ == "__main__":
    load_dotenv()
    experiment()
