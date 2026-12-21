"""Adaptive reasoning (session 5): which questions get the deep level, and refusal detection.

Pure functions of the RAG engine: no model, no LLM call.
"""

import pytest

import app.core.config  # noqa: F401  (puts src/ on the import path)
from telixia.services.rag_engine import could_be_refusal, needs_deep_reasoning


@pytest.mark.parametrize(
    "question",
    [
        "Quelles sont les différences entre les offres Internet Orange ?",
        "Comparez les conditions de résiliation des offres Orange.",
        "Quelle est l'offre la moins chère ?",
        "Résume les conditions de toutes les offres Livebox",
        "Which plan is the cheapest?",
        "quelle est le moin cher forfait chez orange?",  # typo: "moin"
        "quelles sont les differences entre les offres internet",  # no accents
        "Quel est le forfait le plus bas ?",
        "What is the lowest price plan?",
    ],
)
def test_comparison_questions_get_deep_reasoning(question):
    assert needs_deep_reasoning(question)


@pytest.mark.parametrize(
    "question",
    [
        "Quel est le prix de la Mobicarte Zen 200Go ?",
        "Quelle est la durée d'engagement de la Livebox Fibre ?",
        "Le forfait 500 Go 5G+ est-il disponible sans engagement ?",
        "What is the withdrawal period after buying a phone?",
    ],
)
def test_factual_questions_stay_fast(question):
    assert not needs_deep_reasoning(question)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Je ne",
        "Je ne trouve pas cette",
        "Je ne trouve pas cette information dans les documents Orange dont je dispose.",
        "**Je ne trouve pas",
        "I could not find",
    ],
)
def test_refusal_prefixes_are_held_back(text):
    assert could_be_refusal(text)


@pytest.mark.parametrize(
    "text",
    [
        "L'offre Série Spéciale",
        "Le prix de la Mobicarte",
        "Oui, le forfait",
        "The withdrawal period",
    ],
)
def test_real_answers_are_released(text):
    assert not could_be_refusal(text)
