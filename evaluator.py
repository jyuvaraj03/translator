import getpass
import os
from dotenv import load_dotenv
from agent import agent

from langsmith import Client
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from openevals.llm import create_llm_as_judge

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
Original text: {{inputs}}
Output language: {{inputs.output_language}}
</input>

<output>
{{outputs}}
</output>

<reference_outputs>
{{reference_outputs}}
</reference_outputs>
</example>
"""

def target(inputs: dict):
    translated_text = agent.invoke(inputs["original_text"], inputs["output_language"])
    return { "translated_text": translated_text }

def _init_model_():
    load_dotenv()
    if not os.environ.get("GROQ_API_KEY"):
      os.environ["GROQ_API_KEY"] = getpass.getpass("Enter API key for Groq: ")
    return init_chat_model("llama-3.3-70b-versatile", model_provider="groq")

def correctness_evaluator(inputs: dict, outputs: dict, reference_outputs: dict):
    prompt = ChatPromptTemplate([
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT)
    ], template_format="mustache")

    evaluator = create_llm_as_judge(
        prompt=prompt,
        feedback_key="correctness",
        judge=_init_model_()
    )
    
    eval_result = evaluator(
        inputs=inputs,
        outputs=outputs,
        reference_outputs=reference_outputs
    )
    return eval_result

def experiment():
    client = Client()
    experiment_results = client.evaluate(
        target,
        data="Half",
        evaluators=[
            correctness_evaluator,
        ],
        experiment_prefix="first-eval-in-langsmith",
        max_concurrency=2,
    )
    print(experiment_results)

if __name__ == "__main__":
    experiment()