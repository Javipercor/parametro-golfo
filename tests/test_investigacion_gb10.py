"""Invariantes de Minigolfo en CPU con tensores pequeños y sin descargas."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM

from investigacion.gb10 import entrenar as tr
from investigacion.gb10 import plan as p
from investigacion.gb10 import referencias as ref
from investigacion.gb10.modeling_cauce import CauceConfig, CauceLM, boost_copy, suffix_matches
from investigacion.gb10.optim import Optim, normalize_rows


def small():
    torch.manual_seed(101)
    return CauceLM(CauceConfig(vocab_size=32, hidden_size=32, num_hidden_layers=3, head_dim=8,
                               intermediate_size=48, pointer=8, xsa=True, gated=True, pairs=64,
                               tie_word_embeddings=False))


class Protocolo(unittest.TestCase):
    def test_control_y_limites(self):
        with torch.device("meta"):
            net = tr.build_model()
            tr.check_budget(net, Optim(net, p.BATCH))
        control = p.budget("control")
        self.assertEqual(control["flops"], 296_878_173_974_720_000)
        self.assertEqual(control["flops_6nd"], 293_969_136_000_000_000)
        self.assertEqual(list(p.CUTS), [2000, 5000, 10000, 15000, 20000])
        for arm in p.ARMS:
            budget = p.budget(arm)
            self.assertEqual(budget["tokens"], 500_000_000)
            self.assertEqual(budget["flops_prefijo"], control["flops"]//2)
            self.assertLessEqual(max(budget["flops"], budget["flops_6nd"]), p.LIMIT)
            self.assertEqual(p.switches(arm, p.FORK), p.switches("control", p.FORK))
        with patch.object(p, "LIMIT", control["flops"]-1), self.assertRaises(ValueError):
            p.budget("control")

    def test_pesos(self):
        self.assertEqual(p.language_weights(10000), (1., 1.))
        for step in (10001, 12500, 15000, 20000):
            a,b = p.language_weights(step)
            self.assertAlmostEqual(.7*a + .3*b, 1)
            self.assertLess(a, 1.)
            self.assertGreater(b, 1.)
        self.assertAlmostEqual(p.language_weights(15000)[0], .7928650970509074)
        self.assertEqual(p.language_weights(15000), p.language_weights(20000))
        self.assertIsNone(p.switches("copia", 20000)["pesos"])

    def test_microlotes_no_cambian_pesos(self):
        lang = torch.tensor([0]*17+[1]*3+[2]*3+[3]*2)
        w = p.language_weights(15000)
        nll = torch.arange(75, dtype=torch.float32).reshape(25, 3).requires_grad_()
        expected = tr.batch_loss(nll, lang, w)
        actual = sum(tr.batch_loss(n, l, w)/5 for n,l in zip(nll.split(5), lang.split(5)))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, nll)[0], torch.autograd.grad(expected, nll)[0])

    def test_argumentos(self):
        self.assertEqual(tr.parse_args(["prefijo"]).hasta, p.FORK)
        self.assertEqual(tr.parse_args(["valores"]).hasta, p.STEPS)
        self.assertEqual(tr.parse_args(["idiomas", "--desde-cero", "--hasta", "40"]).hasta, 40)
        for args in (["prefijo", "--hasta", "10001"], ["idiomas", "--hasta", "40"],
                     ["copia", "--micro", "4"], ["control", "--grupo", "../otra"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                tr.parse_args(args)


class Cambios(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_sufijo_es_causal_con_solapamientos_y_eos(self):
        ids = torch.tensor([[2,3,4,5,6,7,2,3,4,5,6,8,1,2,3,4,5,6], [3]*9+[1]+[3]*8])
        docs = ids.eq(1).cumsum(-1)
        allowed = docs[:,None,:].eq(docs[:,:,None]).tril()
        hit = suffix_matches(ids, allowed, 1, 5)
        truth = torch.zeros_like(hit)
        for b,row in enumerate(ids.tolist()):
            begin = 0
            for t,token in enumerate(row):
                if token == 1:
                    begin = t+1
                for j in range(begin+5, t+1):
                    truth[b,t,j] = row[t-4:t+1] == row[j-5:j]
        self.assertTrue(truth[0,10,5])
        self.assertTrue(truth[1,5,5])
        self.assertTrue(torch.equal(hit, truth))

    def test_normaliza_la_mezcla_total(self):
        c = torch.tensor([[[.2, .5, .3]]])
        g = torch.tensor([[.4]]).logit()
        m = torch.tensor([[[True, False, True]]])
        cc, gg = boost_copy(c, g, m)
        gen = torch.tensor([[[.6, .3, .1]]])
        prob = gen * (-gg).sigmoid().unsqueeze(-1) + cc * gg.sigmoid().unsqueeze(-1)
        torch.testing.assert_close(prob, (.6*gen + .4*c*(1+m))/(1+.4*.5))
        torch.testing.assert_close(prob.sum(-1), torch.ones(1,1))
        n, h = boost_copy(c, g, torch.zeros_like(m))
        self.assertTrue(torch.equal(c,n) and torch.equal(g,h))

    def test_modelo_no_mira_el_futuro_y_la_perdida_coincide(self):
        net = small()
        ids = torch.tensor([[1,2,3,4,5,6,7,2,3,4,5,6,7,8,1], [4]*15])
        ref = net(ids).logits.detach()
        for arm in ("copia", "valores", "idiomas-copia"):
            with self.subTest(arm=arm):
                tr.configure(net, arm, p.FORK)
                torch.testing.assert_close(net(ids).logits, ref, rtol=0, atol=0)
                tr.configure(net, arm, p.STEPS)
                result = net(ids, labels=ids)
                self.assertFalse(torch.equal(result.logits, ref))
                torch.testing.assert_close(result.logits.exp().sum(-1), torch.ones_like(ids, dtype=torch.float))
                torch.testing.assert_close(net(ids[:,:12]).logits, result.logits[:,:12])
                torch.testing.assert_close(net.objective(ids[:,:-1], ids[:,1:]), result.loss)
                net.zero_grad()
                result.loss.backward()
                self.assertTrue(all(x.grad is not None and x.grad.isfinite().all() for x in net.parameters()))

    def test_normuon_mantiene_norma_por_matriz(self):
        for shape in [(3,4,8),(3,8,4)]:
            x = torch.randn(*shape)
            x[1].zero_()
            moment = torch.zeros(*shape[:2],1)
            scaled = normalize_rows(x, moment)
            self.assertTrue(scaled.isfinite().all())
            self.assertFalse(torch.equal(x[0],scaled[0]))
            torch.testing.assert_close(x.norm(dim=(-2,-1)), scaled.norm(dim=(-2,-1)))
            torch.testing.assert_close(moment, .05*x.square().mean(-1, keepdim=True))


class Reanudacion(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        patch_plan = patch.multiple(p, STEPS=20, FORK=10, LENGTH=15, CUTS={2:10, 5:25, 10:50, 15:75, 20:100})
        patch_plan.start()
        self.addCleanup(patch_plan.stop)
        row = torch.tensor([1,2,3,4,5,6,7,2,3,4,5,6,9,10,11,1])
        self.data = (row.repeat(500,1), torch.arange(500) % 4)

    def simulate(self, arm, *args, root=None):
        opts = tr.parse_args([arm, "--sin-compilar", "--micro", "25", *args])
        cfg = tr.signature(opts, "prueba unitaria")
        net = small()
        with contextlib.redirect_stdout(io.StringIO()):
            tr.run(opts, net, Optim(net,25), tr.tokenizer(), self.data, cfg, root or self.root)
        return net

    def test_prefijo_y_reanudacion_igual_a_continuo(self):
        self.simulate("prefijo", "--hasta", "5")
        with self.assertRaisesRegex(ValueError, "50 %"):
            self.simulate("control")
        self.simulate("prefijo")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.simulate("idiomas", "--semilla", "102")
        common = tr.digest(self.root/"prefijo"/"resume.pt")
        self.simulate("normuon", "--hasta", "15")
        self.assertFalse((self.root/"normuon"/"resumen.json").exists())
        resumed = self.simulate("normuon")
        reference = self.simulate("normuon", "--desde-cero", root=self.root/"otra")
        for a,b in zip(resumed.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        state = torch.load(self.root/"normuon"/"resume.pt", weights_only=True)
        other = torch.load(self.root/"otra"/"normuon"/"resume.pt", weights_only=True)
        for key in ("ema","muon","momentos","adam"):
            torch.testing.assert_close(state[key], other[key], rtol=0, atol=0)
        self.assertEqual(state["sha256_estado_comun"],common)
        self.assertEqual(tr.digest(self.root/"prefijo"/"resume.pt"), common)
        self.assertEqual(len(state["huellas"]),5)
        with self.assertRaises(FileExistsError):
            self.simulate("normuon")

    def test_todas_las_ramas_y_exportacion_hf(self):
        self.simulate("prefijo")
        prefix = self.root/"prefijo"
        control = None
        for arm in p.ARMS:
            self.simulate(arm)
            path = self.root/arm
            r = json.loads((path/"resumen.json").read_text())
            self.assertFalse(r["parcial"])
            self.assertEqual(r["tokens"],7500)
            for name in ("ck_010","ck_025","ck_050"):
                self.assertEqual(tr.digest(prefix/name/"model.safetensors"), r["sha256_safetensors"][name])
            model = AutoModelForCausalLM.from_pretrained(path/"ck_100", trust_remote_code=True, local_files_only=True)
            self.assertEqual(model.config.copy_suffix, p.SUFFIX if "copia" in arm else 0)
            self.assertEqual(model.config.value_mix, p.VALUE_MIX if arm == "valores" else 0)
            ids = self.data[0][:1,:-1]
            pred = model(ids).logits.detach()
            if arm == "control":
                control = pred
            else:
                self.assertFalse(torch.equal(pred, control), arm)
            self.assertTrue(pred.isfinite().all())

    def test_prefijo_alterado_no_se_hereda(self):
        self.simulate("prefijo")
        (self.root/"prefijo"/"ck_050"/"model.safetensors").write_bytes(b"cambio")
        with self.assertRaisesRegex(ValueError, "cambió"):
            self.simulate("copia")


class Referencias(unittest.TestCase):
    def test_instantanea_y_urls(self):
        # La prueba no necesita historial de Git ni descargar las diez entregas.
        with patch.object(ref, "read_git", return_value=(p.ROOT/"leaderboard/LEADERBOARD.md").read_bytes()):
            rows = ref.leaderboard()
        self.assertEqual(len(rows), 10)
        for name in set(ref.TAGS) | set(ref.SUBMISSIONS):
            uri, git = ref.source(name, "100")
            self.assertTrue(uri.endswith("ck_100.json"))
            self.assertEqual(bool(git), name in ref.SUBMISSIONS)

    def test_rechaza_parcial_y_ranking_incoherente(self):
        with self.assertRaisesRegex(ValueError, "parcial"):
            ref.verify(b'{"config":{"limit":1}}')
        with self.assertRaisesRegex(ValueError, "no cuadra"):
            ref.validate_table(dict(nombre="prueba", tabla="2,0000"), {"100": {"bpb": "1.0"}})


@unittest.skipUnless(os.environ.get("GB10_TEST_CUDA") == "1", "Prueba de GPU opcional")
class EntropiaCuda(unittest.TestCase):
    def test_entropia_y_gradiente_contra_pytorch(self):
        from investigacion.gb10.entropia import entropy
        torch.manual_seed(101)
        for dtype in (torch.float32, torch.bfloat16):
            for scale in (.3, 3., 10.):
                with self.subTest(dtype=dtype, scale=scale):
                    x = (scale*torch.randn((3,129,p.VOCAB), device="cuda", dtype=dtype)).requires_grad_()
                    y = torch.randint(0, p.VOCAB, (3,130), device="cuda")[:,1:]
                    y[0,0], y[-1,-1] = 0, p.VOCAB-1
                    weights = torch.rand_like(y, dtype=torch.float32)/y.numel()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        got = entropy(x,y)
                        want = torch.nn.functional.cross_entropy(
                            x.flatten(0,1).float(), y.flatten(), reduction="none").view_as(y)
                    torch.testing.assert_close(got, want, rtol=1e-6, atol=5e-6)
                    a = torch.autograd.grad(got,x,weights)[0]
                    b = torch.autograd.grad(want,x,weights)[0]
                    tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
                    torch.testing.assert_close(a,b,rtol=tol,atol=1e-8)
