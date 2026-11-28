from contextra.dataset import Corpus, ExecutionQuestion
from contextra.jsonio import Json
from contextra.runner import run_experiment
from contextra.strategies import ContextResult, FullContext
from tests.helpers import RecordingProvider, config, rows


class AlternateFullContext:
    strategy_id = "full_context"

    def __init__(self) -> None:
        self.delegate = FullContext()
        self.questions: list[ExecutionQuestion] = []

    def describe(self) -> dict[str, Json]:
        return self.delegate.describe()

    def prepare(self, corpus: Corpus) -> None:
        self.delegate.prepare(corpus)

    def build_context(self, question: ExecutionQuestion) -> ContextResult:
        self.questions.append(question)
        return self.delegate.build_context(question)


def test_extension_contract_without_runner_changes() -> None:
    settings = config({"strategies": {"enabled": ["full_context"]}})
    strategy = AlternateFullContext()
    provider = RecordingProvider(settings)
    result = run_experiment(settings, strategies=[strategy], provider=provider)
    assert len(strategy.questions) == len(provider.calls) == len(rows(result)) == 12
    assert not hasattr(strategy.questions[0], "answerable")
