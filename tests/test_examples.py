"""End-to-end: the five example requests from the task. Needs OPENROUTER_API_KEY.
Run with:  pytest -m llm -s"""
import pytest

from cirs_assistant import config

EXAMPLES = [
    "According to the WHO guidance, how should a hospital handle concentrated potassium chloride on general wards? Cite the section.",
    "A nurse reports that a patient received the insulin intended for the patient in the next bed. How should this be classified under ICPS, and what measures were taken in similar cases?",
    "Which strategies does the WHO recommend to prevent insulin errors, and have such measures already been implemented in the reported insulin incidents?",
    "Welche Massnahmen wurden nach Verwechslungen von Infusionen getroffen?",
    "How have patient-identification incidents developed over the years?",
]

pytestmark = [pytest.mark.llm,
              pytest.mark.skipif(not config.OPENROUTER_API_KEY, reason="no OPENROUTER_API_KEY")]


@pytest.fixture(scope="module")
def agent():
    from cirs_assistant.agent import CIRSAgent
    return CIRSAgent()


@pytest.mark.parametrize("question", EXAMPLES)
def test_example(agent, question):
    res = agent.ask(question)
    print(f"\n### {question}\n{res.answer}\n{res.citations}")
    assert res.trace, "agent should use at least one tool"
    assert res.citations, "answer should contain citations"
    assert all(c["exists"] for c in res.citations), "cited source does not exist"
