import threading
from collections.abc import Iterator

import pytest

from adapters.shared_model_cache import clear_shared_models, get_shared_model


@pytest.fixture(autouse=True)
def empty_cache() -> Iterator[None]:
    clear_shared_models()
    yield
    clear_shared_models()


def test_slow_load_does_not_block_other_keys() -> None:
    loading, release = threading.Event(), threading.Event()

    def slow_loader() -> str:
        loading.set()
        assert release.wait(5)
        return "slow"

    cached = get_shared_model("cached", lambda: "ready")
    worker = threading.Thread(target=get_shared_model, args=("slow", slow_loader))
    worker.start()
    try:
        assert loading.wait(2)
        result: list[object] = []
        lookup = threading.Thread(
            target=lambda: result.append(get_shared_model("cached", lambda: "reloaded"))
        )
        lookup.start()
        lookup.join(1)
        assert result == [cached]
        assert get_shared_model("other", lambda: "other").model == "other"
    finally:
        release.set()
        worker.join(2)


def test_concurrent_callers_load_a_key_once() -> None:
    calls: list[int] = []
    gate = threading.Barrier(4)

    def loader() -> str:
        calls.append(1)
        return "model"

    results: list[object] = []

    def fetch() -> None:
        gate.wait(2)
        results.append(get_shared_model("shared", loader))

    threads = [threading.Thread(target=fetch) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)

    assert len(calls) == 1
    assert len(results) == 4
    assert all(result is results[0] for result in results)
