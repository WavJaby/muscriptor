import numpy as np
import torch
from muscriptor.generation_batch import GenerationRequest
from muscriptor.model_trace import ModelTraceCollector
from muscriptor.modules.conditioners import ConditioningAttributes


def test_collector_preserves_rows_tokens_topk_and_hidden(tmp_path):
    collector = ModelTraceCollector("final-hidden", max_mib=1)
    hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    logits = torch.tensor([[0.0, 4.0, 2.0], [5.0, 1.0, 3.0]])
    chosen = torch.tensor([1, 0])
    collector.append(hidden, logits, chosen, context=("primary", 2))
    artifact = collector.finalize(tmp_path / "trace.npz")
    with np.load(artifact["path"]) as trace:
        assert trace["g0_logits"].shape == (2, 3)
        assert trace["g0_final_hidden"].shape == (2, 2)
        assert trace["g0_chosen"].tolist() == [1, 0]
        assert trace["g0_top_ids"][:, 0].tolist() == [1, 0]
        np.testing.assert_allclose(trace["g0_top_logits"][:, 0], [4.0, 5.0])
    assert artifact["rows"] == 2
    assert artifact["bytes"] > 0
    assert len(artifact["sha256"]) == 64
    assert artifact["groups"] == 1


def test_logits_level_finalizes_without_hidden_states(tmp_path):
    """The "logits" level retains no hidden states, so finalization must not
    pair them. Only "final-hidden" was ever finalized in these tests, which is
    how an unguarded `zip(..., strict=True)` survived: every real "logits" run
    died at the end of transcription, after all the work was done."""
    collector = ModelTraceCollector("logits", max_mib=1)
    collector.append(
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        torch.tensor([[0.0, 4.0, 2.0], [5.0, 1.0, 3.0]]),
        torch.tensor([1, 0]),
        context=("primary", 2),
    )
    artifact = collector.finalize(tmp_path / "trace.npz")
    with np.load(artifact["path"]) as trace:
        assert trace["g0_logits"].shape == (2, 3)
        assert "g0_final_hidden" not in trace
        assert trace["g0_chosen"].tolist() == [1, 0]
    assert artifact["rows"] == 2
    assert artifact["groups"] == 1


def test_retained_tensors_leave_the_device(tmp_path):
    """The capacity solver has no term for a diagnostic buffer, so a trace kept
    on the GPU makes the scheduler plan widths it cannot afford."""
    collector = ModelTraceCollector("final-hidden", max_mib=1)
    collector.append(
        torch.tensor([[1.0, 2.0]]),
        torch.tensor([[0.0, 4.0, 2.0]]),
        torch.tensor([1]),
        context=("primary", 0),
    )
    retained = (
        collector._logits + collector._top_ids + collector._top_logits
        + collector._chosen + collector._logsumexp + collector._hidden
    )
    assert retained
    assert all(tensor.device.type == "cpu" for tensor in retained)


def test_collector_groups_models_with_different_shapes(tmp_path):
    collector = ModelTraceCollector("final-hidden", max_mib=1)
    collector.append(
        torch.ones(1, 2),
        torch.tensor([[0.0, 2.0, 1.0]]),
        torch.tensor([1]),
        context=("small",),
    )
    collector.append(
        torch.ones(1, 4),
        torch.tensor([[3.0, 0.0, 1.0, 2.0]]),
        torch.tensor([0]),
        context=("medium",),
    )

    artifact = collector.finalize(tmp_path / "mixed.npz")

    with np.load(artifact["path"]) as trace:
        assert trace["g0_logits"].shape == (1, 3)
        assert trace["g1_logits"].shape == (1, 4)
        assert trace["g0_final_hidden"].shape == (1, 2)
        assert trace["g1_final_hidden"].shape == (1, 4)
    assert artifact["groups"] == 2


def test_trace_fields_do_not_change_generation_compatibility():
    base = dict(
        condition=ConditioningAttributes(),
        prompt_ids=(),
        forbidden_token_ids=(),
        max_gen_len=512,
        use_sampling=False,
        temperature=1.0,
        cfg_coef=1.0,
        eos_id=1,
    )
    plain = GenerationRequest(**base)
    traced = GenerationRequest(
        **base,
        trace_collector=ModelTraceCollector("logits"),
        trace_context=("recovery", 1),
    )
    assert plain.compatibility_key == traced.compatibility_key
    assert plain.session_compatibility_key == traced.session_compatibility_key


def test_off_collector_keeps_no_tensors():
    collector = ModelTraceCollector("off")
    collector.append(torch.ones(1, 2), torch.ones(1, 3), torch.zeros(1), context=())
    assert collector.rows == 0
    assert collector._bytes == 0
