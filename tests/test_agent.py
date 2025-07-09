import getpass
import os
from dotenv import load_dotenv
import pytest

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langsmith import testing as t
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT

from agent import agent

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

prompt = ChatPromptTemplate([
    ("system", SYSTEM_PROMPT),
    ("human", HUMAN_PROMPT)
], template_format="mustache")

def _init_model_():
    load_dotenv()
    if not os.environ.get("GROQ_API_KEY"):
      os.environ["GROQ_API_KEY"] = getpass.getpass("Enter API key for Groq: ")
    return init_chat_model("llama-3.3-70b-versatile", model_provider="groq")

correctness_evaluator = create_llm_as_judge(
    prompt=prompt,
    feedback_key="correctness",
    judge=_init_model_()
)

@pytest.mark.langsmith
def test_agent_with_single_word() -> None:
    original_text = "Members"
    output_language = "Tamil"

    t.log_inputs({"original_text": original_text, "output_language": output_language})

    expected_translated_text = "உறுப்பினர்கள்"
    t.log_reference_outputs({"translated_text": expected_translated_text})

    actual_translated_text = agent.invoke(original_text, output_language)
    t.log_outputs({"translated_text": actual_translated_text})
    
    print((original_text, output_language))
    print(actual_translated_text)
    print(expected_translated_text)
    correctness_evaluator(
       inputs=(original_text, output_language),
       outputs=actual_translated_text,
       reference_outputs=expected_translated_text
    )

@pytest.mark.langsmith
def test_agent_with_sentence() -> None:
    original_text = "Member has already borrowed maximum number of books"
    output_language = "Tamil"

    t.log_inputs({"original_text": original_text, "output_language": output_language})

    expected_translated_text = "உறுப்பினர் ஏற்கனவே அதிகபட்ச எண்ணிக்கையிலான புத்தகங்களை கடன் வாங்கியுள்ளார்"
    t.log_reference_outputs({"translated_text": expected_translated_text})

    actual_translated_text = agent.invoke(original_text, output_language)
    t.log_outputs({"translated_text": actual_translated_text})
    
    print((original_text, output_language))
    print(actual_translated_text)
    print(expected_translated_text)
    correctness_evaluator(
       inputs=(original_text, output_language),
       outputs=actual_translated_text,
       reference_outputs=expected_translated_text
    )