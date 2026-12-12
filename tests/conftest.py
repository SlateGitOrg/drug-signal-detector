import pytest

from drug_signal_detector.extract import extract_corpus
from drug_signal_detector.signals import build_signals
from drug_signal_detector.synth import generate


@pytest.fixture(scope="session")
def corpus():
    return generate(13, 8000)


@pytest.fixture(scope="session")
def cases(corpus):
    return extract_corpus(corpus.texts())


@pytest.fixture(scope="session")
def table(cases):
    return build_signals(cases)


@pytest.fixture(scope="session")
def table_ignored(corpus):
    return build_signals(extract_corpus(corpus.texts(), respect_modifiers=False))
