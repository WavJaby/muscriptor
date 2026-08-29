from types import SimpleNamespace

import pytest
import torch
from muscriptor.generation_batch import (
    GenerationRequest,
    TemporalGrammarConfig,
    run_generation_batch,
)
from muscriptor.tokenizer.notes import Event


def test_temporal_grammar_derives_monotonic_prompt_and_checkpoint_floors():
    vocab = (
        Event("pitch", 60),
        Event("shift", 3),
        Event("shift", 7),
        Event("velocity", 1),
    )

    config = TemporalGrammarConfig.from_vocab(vocab, (0, 1, 3, 2), (2,))

    assert config.shift_values == (-1, 3, 7, -1)
    assert config.initial_floor == 7
    assert config.checkpoint_floor == 7
    with pytest.raises(ValueError, match="decreasing shifts"):
        TemporalGrammarConfig.from_vocab(vocab, (2, 1))


def test_oom_splits_ready_rows_and_preserves_result_order(monkeypatch):
    calls = []

    def generate(*, conditions, **_kwargs):
        calls.append(tuple(conditions))
        if len(conditions) > 1:
            raise torch.cuda.OutOfMemoryError("fixture")
        yield torch.tensor([7])

    model = SimpleNamespace(
        _device=torch.device("cpu"),
        _tokenizer=SimpleNamespace(_vocab=[object()] * 8),
        _model=SimpleNamespace(generate=generate),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    requests = tuple(
        GenerationRequest(
            condition=f"row-{row}",
            prompt_ids=(),
            forbidden_token_ids=(),
            max_gen_len=8,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            eos_id=7,
        )
        for row in range(2)
    )

    results = run_generation_batch(model, requests)

    assert calls == [("row-0", "row-1"), ("row-0",), ("row-1",)]
    assert [result.emitted_eos for result in results] == [True, True]


def test_per_row_mask_uses_model_card_not_tokenizer_vocab_length():
    captured_shape = None

    def generate(*, conditions, forbidden_tokens, **_kwargs):
        nonlocal captured_shape
        captured_shape = forbidden_tokens.shape
        yield torch.full((len(conditions),), 7)

    model = SimpleNamespace(
        _device=torch.device("cpu"),
        _tokenizer=SimpleNamespace(_vocab=[object()] * 8),
        _model=SimpleNamespace(card=16, generate=generate),
    )
    request = GenerationRequest(
        condition="row",
        prompt_ids=(),
        forbidden_token_ids=(3,),
        max_gen_len=8,
        use_sampling=False,
        temperature=1.0,
        cfg_coef=1.0,
        eos_id=7,
    )

    run_generation_batch(model, (request,))

    assert captured_shape == (1, 16)


def test_dense_batch_passes_independent_temporal_floors():
    captured = None

    def generate(*, conditions, temporal_shift_values, temporal_floors, **_kwargs):
        nonlocal captured
        captured = (temporal_shift_values.tolist(), temporal_floors.tolist())
        yield torch.full((len(conditions),), 7)

    vocab = tuple(Event("shift", value) for value in range(8))
    model = SimpleNamespace(
        _device=torch.device("cpu"),
        _tokenizer=SimpleNamespace(_vocab=vocab),
        _model=SimpleNamespace(card=10, generate=generate),
    )
    requests = tuple(
        GenerationRequest(
            condition=f"row-{floor}",
            prompt_ids=(floor,),
            forbidden_token_ids=(),
            max_gen_len=8,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            eos_id=7,
            temporal_grammar=TemporalGrammarConfig.from_vocab(vocab, (floor,)),
        )
        for floor in (2, 5)
    )

    run_generation_batch(model, requests)

    assert captured == ([*range(8), -1, -1], [2, 5])


def test_dense_batch_discards_runtime_temporal_regression_suffix():
    def generate(**_kwargs):
        for token in (4, 6, 3, 7):
            yield torch.tensor([token])

    vocab = tuple(Event("shift", value) for value in range(8))
    model = SimpleNamespace(
        _device=torch.device("cpu"),
        _tokenizer=SimpleNamespace(_vocab=vocab),
        _model=SimpleNamespace(card=8, generate=generate),
    )
    request = GenerationRequest(
        condition="row",
        prompt_ids=(),
        forbidden_token_ids=(),
        max_gen_len=8,
        use_sampling=False,
        temperature=1.0,
        cfg_coef=1.0,
        eos_id=99,
        temporal_grammar=TemporalGrammarConfig.from_vocab(vocab, ()),
    )

    result = run_generation_batch(model, (request,))[0]

    assert result.tokens == (4, 6)
    assert result.guard_action == "interrupt_to_recovery"
    finding = result.guard_findings[0]
    assert finding.reason == "musical_time_regression"
    assert finding.observed_at.token_index == 2
    assert finding.last_safe_frontier.token_index == 1


def test_variable_prompt_lengths_split_generation_calls_without_padding():
    captured_prompts = []

    def generate(*, prompt, conditions, **_kwargs):
        captured_prompts.append(prompt.clone())
        yield torch.full((len(conditions),), 7)

    model = SimpleNamespace(
        _device=torch.device("cpu"),
        _tokenizer=SimpleNamespace(_vocab=[object()] * 8),
        _model=SimpleNamespace(
            card=8,
            generate=generate,
        ),
    )

    def request(prompt_ids):
        return GenerationRequest(
            condition=prompt_ids,
            prompt_ids=prompt_ids,
            forbidden_token_ids=(),
            max_gen_len=8,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            eos_id=7,
        )

    results = run_generation_batch(
        model,
        (request((1,)), request((2, 3, 4))),
    )

    assert [prompt.tolist() for prompt in captured_prompts] == [[[1]], [[2, 3, 4]]]
    assert [result.emitted_eos for result in results] == [True, True]


def test_scheduler_budgets_are_estimates_not_generation_limits():
    request = GenerationRequest(
        condition="row",
        prompt_ids=(1, 2, 3),
        forbidden_token_ids=(),
        max_gen_len=2000,
        use_sampling=False,
        temperature=1.0,
        cfg_coef=1.0,
        eos_id=7,
        prompt_bucket=16,
    )

    assert request.prefill_token_budget == 400
    assert request.remaining_decode_token_budget == 1997
    assert request.max_gen_len == 2000


def test_decode_estimate_changes_scheduler_budget_not_hard_limit():
    request = GenerationRequest(
        condition="row",
        prompt_ids=(1, 2, 3),
        forbidden_token_ids=(),
        max_gen_len=2000,
        use_sampling=False,
        temperature=1.0,
        cfg_coef=1.0,
        eos_id=7,
        decode_token_estimate=240,
    )

    assert request.remaining_decode_token_budget == 237
    assert request.max_gen_len == 2000
    assert request.initial_kv_capacity_bucket == 2048
