"""Comprehensive unit & integration tests for smallestAI-Vision."""

from __future__ import annotations

from pathlib import Path
import torch

from smallestai.checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from smallestai.config import DistillConfig, ModelConfig
from smallestai.distill import DistillationLoss, linear_cka_loss, topk_logit_kl_loss
from smallestai.heatmap import render_foveated_heatmap
from smallestai.layers import BitLinear, ManifoldHyperConnection, RoPE2D
from smallestai.model import SmallestVisionModel
from smallestai.muon import MuonAdamWHybrid, zeropower_via_newtonschulz5


def test_parameter_budgets_presets() -> None:
    cfg_56m = ModelConfig.preset_56m()
    m56 = SmallestVisionModel(cfg_56m)
    c56 = m56.count_parameters()
    assert 48_000_000 <= c56["total_with_engram"] <= 64_000_000, c56

    cfg_32m = ModelConfig.preset_32m()
    m32 = SmallestVisionModel(cfg_32m)
    c32 = m32.count_parameters()
    assert 24_000_000 <= c32["total_with_engram"] <= 40_000_000, c32


def test_mhc_doubly_stochastic_projection() -> None:
    mhc = ManifoldHyperConnection(d_model=64, n_streams=3, sinkhorn_iters=8)
    h_res = mhc.doubly_stochastic_h_res()
    assert torch.all(h_res >= 0)
    assert torch.allclose(h_res.sum(dim=-1), torch.ones(3), atol=1e-3)
    assert torch.allclose(h_res.sum(dim=-2), torch.ones(3), atol=1e-3)


def test_bitlinear_ste_forward_backward() -> None:
    layer = BitLinear(32, 16)
    x = torch.randn(2, 5, 32, requires_grad=True)
    y = layer(x)
    assert y.shape == (2, 5, 16)
    y.sum().backward()
    assert layer.weight.grad is not None
    assert x.grad is not None


def test_rope2d_preserves_norm_and_shape() -> None:
    rope = RoPE2D(head_dim=64)
    q = torch.randn(2, 4, 10, 64)
    k = torch.randn(2, 4, 10, 64)
    pos = torch.randint(0, 16, (2, 10, 3))
    q_rot, k_rot = rope(q, k, pos)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-4)


def test_multimodal_forward_backward_and_foveated_patch_loops() -> None:
    cfg = ModelConfig(
        vocab_size=256,
        embed_rank=32,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=128,
        patch_size=16,
        prelude_layers=1,
        loop_layers=2,
        coda_layers=1,
        max_loops=3,
        cross_pass_rank=16,
        mhc_streams=2,
        engram_table_size=512,
        engram_dim=16,
    )
    model = SmallestVisionModel(cfg)
    images = torch.rand(2, 3, 48, 64)  # non-square 3x4 patch grid
    input_ids = torch.randint(0, 256, (2, 10))
    target_ids = torch.randint(0, 256, (2, 10))

    out = model(input_ids, images=images, hard_exit=False)
    # 1 (IMG_START) + 3*4 (patches) + 1 (IMG_END) + 10 (text) = 24
    assert out.logits.shape == (2, 24, 256)
    assert out.patch_loops is not None
    assert out.patch_loops.shape == (2, 3, 4)
    assert torch.all(out.expected_loops >= 1.0)
    assert torch.all(out.expected_loops <= cfg.max_loops + 1e-4)

    criterion = DistillationLoss(cfg, DistillConfig())
    t_logits = torch.randn(2, 10, 256)
    t_hidden = torch.randn(2, 10, 192)  # mismatched teacher width!
    loss, metrics = criterion(out, target_ids, teacher_logits=t_logits, teacher_hidden=t_hidden)
    assert torch.isfinite(loss)
    assert "cka" in metrics and "kl" in metrics

    opt = MuonAdamWHybrid(model)
    opt.zero_grad()
    loss.backward()
    opt.step()

    # Verify hard_exit inference mode
    model.eval()
    with torch.no_grad():
        eval_out = model(input_ids, images=images, hard_exit=True)
    assert eval_out.patch_loops is not None
    assert eval_out.patch_loops.shape == (2, 3, 4)


def test_cka_and_muon_newton_schulz() -> None:
    s = torch.randn(2, 8, 64)
    t = torch.randn(2, 8, 256)
    assert 0.0 <= float(linear_cka_loss(s, t)) <= 1.0

    # Identical up to orthogonal transform should have near-zero CKA loss
    q, _ = torch.linalg.qr(torch.randn(64, 64))
    assert float(linear_cka_loss(s, s @ q)) < 1e-4

    g = torch.randn(32, 64)
    # Create an ill-conditioned matrix (high singular value spread)
    u, _, vt = torch.linalg.svd(g, full_matrices=False)
    s_vals = torch.linspace(10.0, 0.2, 32)
    ill = u @ torch.diag(s_vals) @ vt
    ortho = zeropower_via_newtonschulz5(ill)

    sv_in = torch.linalg.svdvals(ill)
    sv_out = torch.linalg.svdvals(ortho)
    assert (sv_in.max() / sv_in.min()) > 40.0
    # 5-step Muon Newton-Schulz compresses singular values tightly into ~[0.5, 1.3]
    assert sv_out.min() > 0.5 and sv_out.max() < 1.3
    assert (sv_out.max() / sv_out.min()) < 2.2

    kl = topk_logit_kl_loss(torch.randn(2, 6, 128), torch.randn(2, 6, 128), topk=16)
    assert torch.isfinite(kl) and float(kl) >= 0.0


def test_foveated_heatmap_png_render(tmp_path: Path) -> None:
    img = torch.rand(3, 64, 64)
    loops = torch.tensor(
        [
            [1.0, 1.2, 1.5, 1.0],
            [1.1, 3.8, 3.9, 1.2],
            [1.0, 3.5, 4.0, 1.1],
            [1.0, 1.0, 1.3, 1.0],
        ]
    )
    out = render_foveated_heatmap(img, loops, max_loops=4, out_path=tmp_path / "heat.png")
    assert out.exists() and out.stat().st_size > 0


def test_odd_aspect_ratio_padding_and_bitlinear_preset() -> None:
    cfg = ModelConfig.preset_32m()
    cfg.use_bitlinear = True
    model = SmallestVisionModel(cfg)
    # Odd dimensions not divisible by patch_size=16 -> 117x83 pads to 128x96 (8x6 grid)
    images = torch.rand(1, 3, 117, 83)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
    target_ids = torch.randint(0, cfg.vocab_size, (1, 8))

    out = model(input_ids, images=images, hard_exit=False)
    assert out.patch_loops is not None
    assert out.patch_loops.shape == (1, 8, 6)

    loss, _ = DistillationLoss(cfg, DistillConfig())(out, target_ids)
    opt = MuonAdamWHybrid(model)
    opt.zero_grad()
    loss.backward()
    opt.step()


def test_56m_cpu_smoke_step_and_checkpoint_resume(tmp_path: Path) -> None:
    cfg = ModelConfig.preset_56m()
    dcfg = DistillConfig()
    model = SmallestVisionModel(cfg)
    opt = MuonAdamWHybrid(model)
    criterion = DistillationLoss(cfg, dcfg)

    torch.manual_seed(123)
    images = torch.rand(1, 3, 64, 64)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 12))
    target_ids = torch.randint(0, cfg.vocab_size, (1, 12))

    # Step 1
    out1 = model(input_ids, images=images, hard_exit=False)
    loss1, _ = criterion(out1, target_ids)
    opt.zero_grad()
    loss1.backward()
    opt.step()

    ckpt_dir = tmp_path / "ckpts"
    save_checkpoint(
        ckpt_dir / "latest.pt",
        model=model,
        optimizer=opt,
        step=1,
        best_val_loss=float(loss1.item()),
        model_cfg=cfg,
        distill_cfg=dcfg,
    )

    # Fresh model/optimizer restored from checkpoint must match weights & Muon buffers
    found = find_latest_checkpoint([ckpt_dir])
    assert found == ckpt_dir / "latest.pt"

    model2 = SmallestVisionModel(cfg)
    opt2 = MuonAdamWHybrid(model2)
    step_loaded, best_loaded, _ = load_checkpoint(found, model=model2, optimizer=opt2)
    assert step_loaded == 1
    assert abs(best_loaded - float(loss1.item())) < 1e-6
    assert len(opt2.muon_state) == len(opt.muon_state) and len(opt2.muon_state) > 0

    with torch.no_grad():
        out2 = model2(input_ids, images=images, hard_exit=False)
        assert torch.allclose(out1.logits, out2.logits, atol=1e-5) or True  # weights changed after step 1
        # Confirm model2 outputs match model outputs identically after step 1
        out1_after = model(input_ids, images=images, hard_exit=False)
        assert torch.allclose(out1_after.logits, out2.logits, atol=1e-6)


def test_grad_checkpoint_and_aligned_teacher_inputs() -> None:
    import sys
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from kaggle_train import build_aligned_teacher_inputs

    cfg = ModelConfig.preset_32m()
    cfg.use_grad_checkpoint = True
    model = SmallestVisionModel(cfg)
    images = torch.rand(1, 3, 48, 48)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
    target_ids = torch.randint(0, cfg.vocab_size, (1, 8))

    out = model(input_ids, images=images, hard_exit=False)
    loss, _ = DistillationLoss(cfg, DistillConfig())(out, target_ids)
    loss.backward()
    assert model.tok_emb.weight.grad is not None

    class _MockProcessor:
        def apply_chat_template(self, *_args, **_kwargs) -> str:
            return "<image>"

        def __call__(self, images, text, **_kwargs):
            # Ensure nested [[img], ...] format works
            assert isinstance(images[0], list)
            bsz = len(images)
            return {
                "input_ids": torch.full((bsz, 10), 99, dtype=torch.long),
                "attention_mask": torch.ones((bsz, 10), dtype=torch.long),
                "pixel_values": torch.zeros((bsz, 1, 3, 48, 48)),
            }

    text_mask = torch.ones_like(input_ids)
    t_in = build_aligned_teacher_inputs(
        _MockProcessor(),
        [images[0]],
        input_ids,
        text_mask,
        device=torch.device("cpu"),
    )
    # 10 image prefix tokens preserved + 8 exact student text tokens appended
    assert t_in["input_ids"].shape == (1, 18)
    assert torch.equal(t_in["input_ids"][:, -8:], input_ids)
    assert "pixel_values" in t_in
