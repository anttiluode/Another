import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
import context as C


class Tok:
    eos_token_id = None
    def encode(self, s, **kw): return [3 + b % 200 for b in s.encode()]
    def decode(self, x, **kw): return bytes(max(32, min(126, i % 128)) for i in x).decode()
    def apply_chat_template(self, turns, **kw): return '<u>' + turns[0]['content'] + '</u><a>'


class LensMaths(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(20, 16) * 3

    def test_neutral_is_identity(self):
        self.assertTrue(torch.equal(C.apply(self.x, dict(zoom=1, rank=0, alpha=0)), self.x))

    def test_zoom_and_rank_keep_norms(self):
        for y in (C.zoom(self.x, 4), C.aperture(self.x, 3)):
            self.assertTrue(torch.allclose(y.norm(dim=-1), self.x.norm(dim=-1), atol=1e-4))

    def test_zoom_all_is_one_direction(self):
        y = C.zoom(self.x, 10 ** 5)
        d = torch.nn.functional.normalize(y, dim=-1)
        self.assertTrue(torch.allclose(d, d[:1].expand_as(d), atol=1e-5))

    def test_rank_one_lives_on_a_line(self):
        y = C.aperture(self.x, 1)
        # before renormalising, points are mu + t*v: rank of the centred unnormalised result is 1
        mu = self.x.mean(0, keepdim=True)
        u, s, vt = torch.linalg.svd(self.x - mu, full_matrices=False)
        raw = mu + (u[:, :1] * s[:1]) @ vt[:1]
        self.assertEqual(torch.linalg.matrix_rank(raw - raw.mean(0)).item(), 1)
        self.assertEqual(y.shape, self.x.shape)

    def test_pan_moves_centroid_exactly(self):
        t = torch.randn(16)
        y = C.pan(self.x, t, 1.0)
        self.assertTrue(torch.allclose(y.mean(0), t, atol=1e-5))
        half = C.pan(self.x, t, 0.5)
        self.assertTrue(torch.allclose(half.mean(0), (self.x.mean(0) + t) / 2, atol=1e-5))

    def test_control_same_push_other_direction(self):
        t = torch.randn(16)
        real = C.apply(self.x, dict(alpha=1.0), t) - self.x
        ctrl = C.apply(self.x, dict(alpha=1.0, control=True), t) - self.x
        self.assertTrue(torch.allclose(real.norm(dim=-1), ctrl.norm(dim=-1), atol=1e-4))
        cs = torch.nn.functional.cosine_similarity
        for knobs in (dict(zoom=4), dict(rank=2), dict(zoom=100000)):
            y = C.apply(self.x, knobs)
            c = C.apply(self.x, dict(knobs, control='random'))
            self.assertTrue(torch.allclose(cs(y, self.x, dim=-1), cs(c, self.x, dim=-1), atol=1e-4), knobs)  # same angle
            self.assertTrue(torch.allclose(y.norm(dim=-1), c.norm(dim=-1), atol=1e-3), knobs)
            self.assertLess(cs(y - self.x, c - self.x, dim=-1).abs().mean().item(), 0.6, knobs)
        pan_ctrl = C.apply(self.x, dict(alpha=1.0, control=True), t) - self.x
        d = torch.nn.functional.normalize(pan_ctrl, dim=-1)
        self.assertTrue(torch.allclose(d, d[:1].expand_as(d), atol=1e-5))  # pan control: one shared direction

    def test_shuffle_control(self):
        y = C.apply(self.x, dict(zoom=4, control='shuffle'))
        self.assertTrue(torch.allclose(y.norm(dim=-1), self.x.norm(dim=-1), atol=1e-4))
        dirs = torch.nn.functional.normalize(y, dim=-1)
        self.assertEqual(torch.unique(dirs.round(decimals=4), dim=0).shape[0], 5)  # 20 tokens, 5 shared directions
        self.assertFalse(torch.allclose(y, C.apply(self.x, dict(zoom=4))))
        self.assertTrue(torch.allclose(C.apply(self.x, dict(zoom=10 ** 5, control='shuffle')),
                                       C.apply(self.x, dict(zoom=10 ** 5)), atol=1e-5))  # 'all' is the same either way

    def test_target_on_other_device_dtype(self):
        y = C.pan(self.x.double(), torch.randn(16), 0.5)
        self.assertEqual(y.dtype, torch.float64)


class OnModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1)
        m = Qwen3ForCausalLM(Qwen3Config(vocab_size=256, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
                                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                         max_position_embeddings=4096)).eval().requires_grad_(False)
        cls.r = C.Reader(m, Tok())
        cls.text = 'the boat left the harbour at dawn and the net was torn'

    def test_span_is_the_passage(self):
        ids, (a, b) = self.r.ids(self.text)
        self.assertEqual(ids[a:b], Tok().encode(self.text))

    def test_hook_without_edit_changes_nothing(self):
        plain = self.r.run(self.text, 2, max_new=12)
        ident = self.r.run(self.text, 2, edit=lambda x: x, max_new=12)
        self.assertEqual(plain['answer'], ident['answer'])
        self.assertTrue(torch.allclose(plain['final'], ident['final']))

    def test_lens_reaches_the_answer_path(self):
        base = self.r.look(self.text, dict(layer=1))
        z = self.r.look(self.text, dict(layer=1, zoom=100000, rank=1))
        self.assertEqual(base['cos_layer'], 1.0)
        self.assertLess(z['cos_final'], 0.999)  # later layers saw the edit
        self.assertEqual(len(z['read']), len(base['tokens']))
        self.assertEqual(len(z['map']['base']), len(z['map']['lensed']))

    def test_lens_only_touches_passage(self):
        ids, (a, b) = self.r.ids(self.text)
        seen = {}
        def edit(x):
            seen['n'] = x.shape[0]
            return x
        self.r.run(self.text, 1, edit=edit, max_new=3)
        self.assertEqual(seen['n'], b - a)

    def test_read_matches_full_logits(self):
        r = self.r.run(self.text, 1, max_new=0)
        ids, (a, b) = self.r.ids(self.text)
        full = self.r.model(input_ids=torch.tensor([ids])).logits[0, a:b].argmax(-1).tolist()
        self.assertEqual(r['read'], [Tok().decode([t]) for t in full])
        self.assertEqual([row[0][0] for row in r['top5']], r['read'])
        self.assertTrue(all(len(row) == 5 and row[0][1] >= row[1][1] >= row[4][1] for row in r['top5']))

    def test_long_passage_is_chunked_not_cut(self):
        long = ('The boat left at dawn. The net was torn on the rocks. ' * 3 + '\n\n') * 4 + 'x' * 130
        parts = self.r.chunks(long, 60)
        self.assertGreater(len(parts), 4)
        self.assertTrue(all(len(Tok().encode(p)) <= 60 for p in parts))
        self.assertEqual(''.join(long.split()), ''.join(''.join(parts).split()))  # nothing lost
        z = self.r.look(long, dict(layer=1, zoom=4, chunk=60, max_new=5))
        self.assertEqual(z['chunks'], len(parts))
        self.assertEqual(len(z['read']), sum(len(Tok().encode(p)) for p in parts))
        self.assertEqual(self.r.chunks('short', 60), ['short'])

    def test_keep_going_never_ends_early(self):
        ids, _ = self.r.ids(self.text)
        first = self.r.model(input_ids=torch.tensor([ids])).logits[0, -1].argmax().item()
        tok = Tok()
        tok.eos_token_id = first          # Qwen's first word would be the stop
        r = C.Reader(self.r.model, tok)
        self.assertEqual(r.run(self.text, 1, max_new=30)['answer'], '')
        self.assertGreater(len(r.run(self.text, 1, max_new=30, keep_going=True)['answer']), 0)

    def test_pan_and_control_and_sweep(self):
        p = self.r.look(self.text, dict(layer=2, alpha=1.0, pan='storm at sea'))
        c = self.r.look(self.text, dict(layer=2, alpha=1.0, pan='storm at sea', control=True))
        self.assertLess(p['cos_layer'], 1.0)
        self.assertLess(c['cos_layer'], 1.0)
        rows = self.r.sweep(self.text, 'zoom', dict(layer=1))
        self.assertEqual(rows[0]['words_same'], 1.0)
        self.assertEqual(len(rows), len(C.SWEEPS['zoom']))
        self.assertEqual(len(self.r.sweep(self.text, 'layer', dict(zoom=4))), len(range(0, 4, 1)))



class SpaceCopy(unittest.TestCase):
    def test_space_files_match(self):
        from pathlib import Path
        for f in ('context.py', 'context.html', 'sample.txt'):
            self.assertEqual(Path(f).read_text(encoding='utf-8'), (Path('space') / f).read_text(encoding='utf-8'),
                             f'space/{f} is stale: copy it again')


if __name__ == '__main__':
    unittest.main()
