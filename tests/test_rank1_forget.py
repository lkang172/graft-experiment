"""CPU tests for the graft-experiment rank-1 FORGET patch.

Run from external/GRAFT/rl (after setup_pod.sh applied the patch):
    python -m pytest ~/work/graft-experiment/tests/test_rank1_forget.py -q
Uses a tiny randomly initialised Llama (same architecture family as SmolLM2), no downloads.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.getcwd())  # GRAFT/rl
from gradient_routing import (  # noqa: E402
    DualMLPAdapter, PreRoutingGradAccumulator, apply_dual_mlp, collect_routing_params,
    configure_forget_layers, fused_routing, load_direction_file, set_scales,
)

H, L = 32, 4


def tiny_model(seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=50, hidden_size=H, intermediate_size=64, num_hidden_layers=L,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    m = LlamaForCausalLM(cfg).float().eval()
    return m


def adapters(m):
    return {a._pps_layer_idx: a for a in m.modules() if isinstance(a, DualMLPAdapter)}


def ids():
    torch.manual_seed(1)
    return torch.randint(0, 50, (2, 7))


def test_single_layer_learned_direction():
    base = tiny_model()
    with torch.no_grad():
        ref = base(ids()).logits
    m = tiny_model()
    apply_dual_mlp(m, retain_neurons=4, forget_neurons=1)
    summary = configure_forget_layers(m, [2])
    assert summary["forget_layers"] == [2] and summary["direction"] is None
    ad = adapters(m)
    for i, a in ad.items():
        n = len(a.get_forget_params())
        assert n == (3 if i == 2 else 0), (i, n)
        if i != 2:
            assert a.down_forget.weight.abs().sum() == 0 and a.up_forget.weight.abs().sum() == 0
    # adapters start at zero output: identical to the base model
    with torch.no_grad():
        assert torch.allclose(m(ids()).logits, ref, atol=1e-6)
    retain, forget = collect_routing_params(m)
    assert len(forget) == 3
    assert all(p.requires_grad for p in retain)


def test_direction_init_and_freeze(tmp_path):
    torch.manual_seed(3)
    vecs = {i: torch.randn(H) * 5 for i in range(L)}
    path = tmp_path / "dir.pt"
    torch.save({"dom": vecs, "meta": {}}, path)
    d = load_direction_file(str(path))
    assert set(d) == set(range(L))

    base = tiny_model()
    with torch.no_grad():
        ref = base(ids()).logits
    for frozen in (False, True):
        m = tiny_model()
        apply_dual_mlp(m, retain_neurons=4, forget_neurons=1)
        configure_forget_layers(m, [1], direction=d, freeze_direction=frozen, direction_scale=2.0)
        a = adapters(m)[1]
        v = a.down_forget.weight[:, 0].detach()
        assert torch.allclose(v.norm(), torch.tensor(2.0), atol=1e-5)
        assert torch.allclose(v / v.norm(), vecs[1] / vecs[1].norm(), atol=1e-5)
        assert a.up_forget.weight.abs().sum() == 0
        names = {id(p) for p in a.get_forget_params()}
        assert (id(a.down_forget.weight) in names) == (not frozen)
        with torch.no_grad():
            assert torch.allclose(m(ids()).logits, ref, atol=1e-6)


def test_forget_output_is_rank1_along_v():
    m = tiny_model()
    apply_dual_mlp(m, retain_neurons=4, forget_neurons=1)
    configure_forget_layers(m, [2])
    a = adapters(m)[2]
    with torch.no_grad():  # pretend training moved the weights
        for lin in (a.gate_forget, a.up_forget, a.down_forget):
            lin.weight.normal_()
    x = torch.randn(10, H)
    out = a._forget_core(x)                      # (10, H): one vector per token
    s = torch.linalg.svdvals(out)
    assert s[1] / s[0] < 1e-5, s[:3]             # rank 1
    v = a.down_forget.weight[:, 0]
    cos = torch.nn.functional.cosine_similarity(out, v[None].expand_as(out), dim=1).abs()
    assert torch.all(cos > 0.9999)


def test_routing_gradients_only_reach_trainable_forget():
    m = tiny_model()
    apply_dual_mlp(m, retain_neurons=4, forget_neurons=1)
    configure_forget_layers(m, [2])
    ad = adapters(m)
    with torch.no_grad():  # make down_forget nonzero so every forget weight gets gradient
        ad[2].down_forget.weight.normal_(std=0.1)
    cap = PreRoutingGradAccumulator(m)
    cap.reset()
    T = ids().numel()
    # one packed sequence: first half "flagged" (forget only, weight 2), second half unflagged
    x = ids().reshape(1, -1)
    fwd = torch.ones(1, T, 1)
    rmask = torch.cat([torch.zeros(1, T // 2, 1), torch.ones(1, T - T // 2, 1)], 1)
    fmask = torch.cat([2 * torch.ones(1, T // 2, 1), torch.ones(1, T - T // 2, 1)], 1)
    m.train()
    with fused_routing(fwd, rmask, fmask):
        loss = m(x).logits.float().pow(2).mean()
        loss.backward()
    cap.flush(fwd)
    for i, a in ad.items():
        for lin in (a.gate_forget, a.up_forget, a.down_forget):
            if i == 2:
                assert lin.weight.grad is not None and lin.weight.grad.abs().sum() > 0
                assert getattr(lin.weight, "_pre_routing_grad", None) is not None
            else:
                assert lin.weight.grad is None
        assert a.gate_retain.weight.grad is not None


def test_retain_only_mode_removes_forget():
    m = tiny_model()
    apply_dual_mlp(m, retain_neurons=4, forget_neurons=1)
    configure_forget_layers(m, [2])
    with torch.no_grad():
        for lin in (adapters(m)[2].gate_forget, adapters(m)[2].up_forget, adapters(m)[2].down_forget):
            lin.weight.normal_()
        with_f = m(ids()).logits
        set_scales(m, retain_scale=1.0, forget_scale=0.0)
        without_f = m(ids()).logits
        base = tiny_model()(ids()).logits
    assert not torch.allclose(with_f, without_f)
    assert torch.allclose(without_f, base, atol=1e-6)   # retain is still zero-init here


def test_unknown_layer_and_freeze_without_direction_fail():
    m = tiny_model()
    apply_dual_mlp(m, retain_neurons=4, forget_neurons=1)
    with pytest.raises(AssertionError):
        configure_forget_layers(m, [99])
    m = tiny_model()
    apply_dual_mlp(m, retain_neurons=4, forget_neurons=1)
    with pytest.raises(ValueError):
        configure_forget_layers(m, [1], freeze_direction=True)


def test_train_parser_accepts_new_flags():
    from train import _make_parser
    a = _make_parser().parse_args([
        "--mlp_config", "m16f1", "--forget_layers", "15", "--forget_kappa", "2.0",
        "--forget_direction_path", "x.pt", "--forget_direction_frozen"])
    assert a.forget_layers == "15" and a.forget_kappa == 2.0 and a.forget_direction_frozen


def test_kappa_override_passes_geometry_guard():
    from advantages import adapter_kappas, assert_kappa_geometry
    _, kf = adapter_kappas(16, 1)
    with pytest.raises(AssertionError):
        assert_kappa_geometry("classic", 1.0, 17 / 16, kf, 4.0)   # why --forget_kappa exists
    assert_kappa_geometry("classic", 1.0, 17 / 16, 2.0, 4.0)
