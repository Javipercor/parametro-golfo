"""Suite de pruebas unitarias y de integridad para Golfo-Titán v4."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
V4_DIR = ROOT / "investigacion" / "v4"
if str(V4_DIR) not in sys.path:
    sys.path.insert(0, str(V4_DIR))

from flops_audit_v4 import MINIGOLFO_CAP, audit_flops_v4, count_model_params_v4
from modeling_v4 import GolfoTitanV4ForCausalLM, build_tokenizer_tables_v4, make_v4_config
from optim_v4 import NorMuonV4Optim


class TestGolfoTitanV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok_p = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
        cls.vocab = json.loads(tok_p.read_text(encoding="utf-8"))["model"]["vocab"]
        cls.tables = build_tokenizer_tables_v4(cls.vocab)

    def _make_tiny(self, seed: int = 7) -> GolfoTitanV4ForCausalLM:
        torch.manual_seed(seed)
        cfg = make_v4_config(
            "golfo_titan_v4_tiny",
            morph_vocab_size=int(self.tables["morph_vocab_size"]),
            morph_nnz=int(self.tables["morph_nnz"]),
        )
        net = GolfoTitanV4ForCausalLM(cfg).eval()
        net.load_tokenizer_tables(self.tables)
        return net

    def test_strict_causality_batch_invariance_and_eos_isolation(self):
        net = self._make_tiny(11)
        g = torch.Generator().manual_seed(123)
        x = torch.randint(2, 16384, (2, 48), generator=g)
        x[:, 0] = 1
        x[:, 24] = 1  # frontera de documento <eos>

        with torch.no_grad():
            ob, xb, mb = net.forward_with_state(x)
            o0 = net(x[:1]).logits
            x_fut = x[:1].clone()
            x_fut[:, 20:] = torch.randint(2, 16384, (1, 28), generator=g)
            ofut = net(x_fut).logits

            # Cambiar doc 0 (antes de eos en 24) no debe alterar doc 1 (posiciones >= 24)
            x_doc = x[:1].clone()
            x_doc[:, 1:24] = torch.randint(2, 16384, (1, 23), generator=g)
            odoc = net(x_doc).logits

        future_diff = (o0[:, :20] - ofut[:, :20]).abs().max().item()
        batch_diff = (ob[:1] - o0).abs().max().item()
        eos_diff = (o0[:, 24:] - odoc[:, 24:]).abs().max().item()
        lse_err = ob.logsumexp(dim=-1).abs().max().item()

        self.assertEqual(future_diff, 0.0)
        self.assertLess(batch_diff, 1e-5)
        self.assertLess(eos_diff, 1e-5)
        self.assertLess(lse_err, 1e-5)
        self.assertEqual(mb.shape[-1], 12)
        self.assertEqual(xb.shape[-1], net.config.hidden_size)

    def test_bit_exact_resume_with_polar_express_and_cautious_ademamix(self):
        net1 = self._make_tiny(19).train()
        opt1 = NorMuonV4Optim(net1, batch=4, ns_iters=6, expert_ns_iters=6, use_polar_express=True, use_ademamix=True)

        g = torch.Generator().manual_seed(99)
        batches = [torch.randint(2, 16384, (2, 33), generator=g) for _ in range(4)]

        # Run 2 steps, save snapshot, run 2 more steps
        for step_i in range(2):
            net1.zero_grad(set_to_none=True)
            loss, _, loads = net1.objective(batches[step_i][:, :-1], batches[step_i][:, 1:], use_grouped_mm=False)
            loss.backward()
            opt1.step(step_i, 10)
            net1.apply_router_bias_update(loads, 0.005)

        snap_model = {k: v.detach().cpu().clone() for k, v in net1.state_dict().items()}
        snap_opt = opt1.state_dict()

        for step_i in range(2, 4):
            net1.zero_grad(set_to_none=True)
            loss, _, loads = net1.objective(batches[step_i][:, :-1], batches[step_i][:, 1:], use_grouped_mm=False)
            loss.backward()
            opt1.step(step_i, 10)
            net1.apply_router_bias_update(loads, 0.005)

        # Resume into fresh model/opt and run steps 2..3
        net2 = self._make_tiny(999).train()
        opt2 = NorMuonV4Optim(net2, batch=4, ns_iters=6, expert_ns_iters=6, use_polar_express=True, use_ademamix=True)
        net2.load_state_dict(snap_model, strict=True)
        opt2.load_state_dict(snap_opt, "cpu")

        for step_i in range(2, 4):
            net2.zero_grad(set_to_none=True)
            loss, _, loads = net2.objective(batches[step_i][:, :-1], batches[step_i][:, 1:], use_grouped_mm=False)
            loss.backward()
            opt2.step(step_i, 10)
            net2.apply_router_bias_update(loads, 0.005)

        max_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(net1.parameters(), net2.parameters()))
        self.assertEqual(max_diff, 0.0)

    def test_full_config_param_budget_and_buffer_ratio(self):
        cfg = make_v4_config(
            "golfo_titan_v4",
            morph_vocab_size=int(self.tables["morph_vocab_size"]),
            morph_nnz=int(self.tables["morph_nnz"]),
        )
        with torch.device("meta"):
            net_meta = GolfoTitanV4ForCausalLM(cfg)
        p_info = count_model_params_v4(net_meta)
        tokens = 11936 * 64 * 1000
        flops_6nd = 6 * int(p_info["activos"]) * tokens
        self.assertLess(flops_6nd, MINIGOLFO_CAP)
        self.assertLess(float(p_info["ratio_buffers_pct"]), 0.1)

    def test_tiny_flops_audit_runs_cleanly(self):
        net = self._make_tiny(23).train()
        opt = NorMuonV4Optim(net, batch=2, ns_iters=6, expert_ns_iters=6)
        rep = audit_flops_v4(net, opt, batch=2, micro=2, steps=10, seq_len=32, device="cpu")
        self.assertTrue(rep["within_minigolfo_cap"])
        self.assertGreater(rep["flops_extended_causal"], 0)
        self.assertGreater(rep["breakdown"]["optimizer"], 0)

    def test_safetensors_roundtrip_and_buffer_match(self):
        from safetensors import safe_open

        net = self._make_tiny(31).eval()
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "ck"
            net.save_pretrained(dst, safe_serialization=True)
            total_st = 0
            with safe_open(dst / "model.safetensors", framework="pt") as f:
                for k in f.keys():
                    total_st += f.get_tensor(k).numel()
            p_info = count_model_params_v4(net)
            self.assertEqual(total_st, int(p_info["totales"]) + int(p_info["buffers_persistentes"]))


if __name__ == "__main__":
    unittest.main()
