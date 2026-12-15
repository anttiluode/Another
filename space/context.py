"""Context lens: paste a chunk of text, change the lens on Qwen's hidden states, read how Qwen now retells it.

The lens never touches the words. It edits Qwen's residual stream at one layer, only at the
positions of the pasted text, only while the prompt is read (prefill). Everything after that
layer, and the whole answer, is Qwen working from the edited context.

Knobs (applied in this order):
  zoom   w   each token's state is replaced by the mean of its window of w tokens (blur along the text)
  rank   k   the text's states are projected onto their own top-k principal directions (aperture)
  pan    a   the text's states are shifted by a * (centroid of a target text - centroid of this text)
  control    random : every token is turned by exactly the angle the lens turned it, toward a random direction
                      (pure pan: the same push in one random direction). Same damage, no lens.
             shuffle: the same averaging, but windows gather tokens from random places, not neighbours
                      (does locality matter?)
Zoom and rank keep each token's norm, so the lens changes direction, not loudness.

  python3.13 context.py                                  local page (loads Qwen once)
  python3.13 context.py --text passage.txt --sweep zoom  print + save a sweep to runs/
"""
import argparse
import difflib
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

HERE = Path(__file__).parent
ASK = 'Retell the passage in your own words, in two or three sentences.'
MARK = '\u0001PASSAGE\u0001'
SWEEPS = dict(zoom=[1, 2, 4, 8, 16, 64, 100000], rank=[0, 32, 16, 8, 4, 2, 1],
              alpha=[0, 0.25, 0.5, 0.75, 1.0, 1.5], layer=None)


# ------------------------------------------------------------------ the lens itself (pure tensor maths)
def _keep_norm(new, old):
    return new * (old.norm(dim=-1, keepdim=True) / new.norm(dim=-1, keepdim=True).clamp_min(1e-6))


def zoom(x, w):
    if w <= 1:
        return x
    out = torch.empty_like(x)
    for s in range(0, x.shape[0], w):
        out[s:s + w] = x[s:s + w].mean(0, keepdim=True)
    return _keep_norm(out, x)


def aperture(x, k):
    if k <= 0 or k >= min(x.shape):
        return x
    mu = x.mean(0, keepdim=True)
    u, s, vt = torch.linalg.svd(x - mu, full_matrices=False)
    return _keep_norm(mu + (u[:, :k] * s[:k]) @ vt[:k], x)


def pan(x, target, a):
    if a == 0 or target is None:
        return x
    return x + a * (target.to(x.device, x.dtype) - x.mean(0))


def randomize(delta, shared, seed=7919):
    """Same push, random direction. Every token keeps its displacement length.
    shared=True: one random direction for all tokens (the control for a pure pan, which moves every token the same way)."""
    g = torch.Generator().manual_seed(seed)
    n, d = delta.shape
    r = torch.randn(1 if shared else n, d, generator=g).to(delta.device, delta.dtype)
    r = r / r.norm(dim=-1, keepdim=True)
    return delta.norm(dim=-1, keepdim=True) * r


def rotate_like(x, y, seed=7919):
    """Turn every token by exactly the angle the lens turned it, toward a random direction; keep its new length.
    Matches cosine to the original token by token, so the damage is the same size, only the direction is random."""
    g = torch.Generator().manual_seed(seed)
    xh = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cos = (torch.nn.functional.cosine_similarity(x, y, dim=-1)).clamp(-1, 1).unsqueeze(-1)
    u = torch.randn(x.shape, generator=g).to(x.device, x.dtype)
    u = u - (u * xh).sum(-1, keepdim=True) * xh
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return y.norm(dim=-1, keepdim=True) * (cos * xh + (1 - cos ** 2).clamp_min(0).sqrt() * u)


def shuffled(x, z, k, seed=7919):
    """The same averaging, but each window gathers tokens from random places in the passage, not neighbours."""
    g = torch.Generator().manual_seed(seed)
    p = torch.randperm(x.shape[0], generator=g).to(x.device)
    y = torch.empty_like(x)
    y[p] = aperture(zoom(x[p], z), k)
    return y


def apply(x, knobs, target=None):
    z, k = int(knobs.get('zoom', 1)), int(knobs.get('rank', 0))
    ctrl = knobs.get('control') or ''
    if ctrl is True:
        ctrl = 'random'
    if ctrl == 'shuffle':
        return pan(shuffled(x, z, k), target, float(knobs.get('alpha', 0)))
    y = pan(aperture(zoom(x, z), k), target, float(knobs.get('alpha', 0)))
    if ctrl == 'random':
        if z <= 1 and k <= 0:  # pure pan: same shared push, random shared direction
            y = x + randomize(y - x, shared=True)
        else:                  # zoom/aperture: same angle per token, random direction
            y = rotate_like(x, y)
    return y


def neutral(knobs):
    return int(knobs.get('zoom', 1)) <= 1 and int(knobs.get('rank', 0)) <= 0 and float(knobs.get('alpha', 0)) == 0


# ------------------------------------------------------------------ Qwen side
class Reader:
    def __init__(self, model, tok, device='cpu'):
        self.model, self.tok, self.device = model, tok, device
        self.layers = model.model.layers
        self.cache = {}
        self.lock = threading.Lock()

    # -- prompt with an exactly known span for the passage
    def ids(self, text, ask=ASK):
        user = f'Here is a passage:\n\n{MARK}\n\n{ask}'
        try:
            full = self.tok.apply_chat_template([dict(role='user', content=user)], add_generation_prompt=True,
                                                enable_thinking=False, tokenize=False)
        except TypeError:
            full = self.tok.apply_chat_template([dict(role='user', content=user)], add_generation_prompt=True, tokenize=False)
        pre, post = full.split(MARK)
        enc = lambda s: list(self.tok.encode(s, add_special_tokens=False)) if s else []
        a, b, c = enc(pre), enc(text), enc(post)
        return a + b + c, (len(a), len(a) + len(b))

    def _hooks(self, layer, span, edit, grab):
        s0, s1 = span

        def at_layer(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] <= 1:
                return None  # decoding steps: the lens is only on the passage, which is already in the cache
            x = h[0, s0:s1].float()
            grab['L'] = x.detach().clone()
            if edit is not None:
                y = edit(x)
                grab['L_lensed'] = y.detach().clone()
                h = h.clone()
                h[0, s0:s1] = y.to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return None

        def at_end(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] > 1:
                grab['final'] = h[0, s0:s1].float().detach().clone()

        return [self.layers[layer].register_forward_hook(at_layer), self.model.model.norm.register_forward_hook(at_end)]

    # -- long passages: cut into chunks the model can hold, each read and retold through the same lens
    def chunks(self, text, size):
        enc = lambda t: len(self.tok.encode(t, add_special_tokens=False))
        if size <= 0 or enc(text) <= size:
            return [text]
        import re
        pieces = [p for p in re.split(r'(?<=\n\n)', text) if p]
        out, cur, n = [], '', 0
        for p in pieces:
            parts = [p] if enc(p) <= size else [q for q in re.split(r'(?<=[.!?])\s+', p) if q]
            for q in parts:
                k = enc(q)
                while k > size:  # one enormous sentence: hard cut by characters
                    cut = max(1, len(q) * size // k)
                    if cur:
                        out.append(cur)
                        cur, n = '', 0
                    out.append(q[:cut])
                    q = q[cut:]
                    k = enc(q)
                if n + k > size and cur:
                    out.append(cur)
                    cur, n = '', 0
                cur += q if not cur or cur.endswith(('\n', ' ')) else ' ' + q
                n += k
        if cur.strip():
            out.append(cur)
        return out

    @torch.no_grad()
    def run(self, text, layer, edit=None, ask=ASK, max_new=400, keep_going=False):
        ids, span = self.ids(text, ask)
        grab = {}
        hooks = self._hooks(layer, span, edit, grab)
        try:
            x = torch.tensor([ids], device=self.device)
            stops = {i for i in (getattr(self.tok, 'eos_token_id', None),
                                 getattr(self.tok, 'convert_tokens_to_ids', lambda t: None)('<|im_end|>'),
                                 getattr(self.tok, 'convert_tokens_to_ids', lambda t: None)('<|endoftext|>')) if isinstance(i, int)}
            ban = torch.tensor(sorted(stops), device=self.device, dtype=torch.long) if (keep_going and stops) else None

            def pick(logits):
                if ban is not None:
                    logits = logits.clone()
                    logits[ban] = float('-inf')  # keep going: Qwen may not end, it takes its next-best word instead
                return logits.argmax().item()

            out = self.model(input_ids=x, use_cache=True, logits_to_keep=1)
            nxt, past, new = pick(out.logits[0, -1]), out.past_key_values, []
            del out
            head = self.model.lm_head
            read, top = [], []
            for i in range(0, grab['final'].shape[0], 256):  # next-word guesses over the passage, without a vocab x length matrix
                p = head(grab['final'][i:i + 256].to(head.weight.dtype)).float().softmax(-1).topk(5, dim=-1)
                read += p.indices[:, 0].tolist()
                top += [list(zip(ix, pr)) for ix, pr in zip(p.indices.tolist(), p.values.tolist())]
            for _ in range(max_new):
                if nxt in stops:
                    break
                new.append(nxt)
                o = self.model(input_ids=torch.tensor([[nxt]], device=self.device), past_key_values=past, use_cache=True)
                past, nxt = o.past_key_values, pick(o.logits[0, -1])
            del past
        finally:
            for h in hooks:
                h.remove()
        dec = lambda t: self.tok.decode(t, skip_special_tokens=True)
        cpu = lambda t: t.float().cpu()
        return dict(answer=dec(new).strip(), read=[dec([t]) for t in read],
                    top5=[[[dec([t]), round(q, 3)] for t, q in row] for row in top], tokens=[dec([t]) for t in ids[span[0]:span[1]]],
                    L=cpu(grab['L']), L_lensed=cpu(grab.get('L_lensed', grab['L'])), final=cpu(grab['final']))

    def target(self, text, layer, ask=ASK):
        if not text.strip():
            return None
        key = ('t', text, layer, ask)
        if key not in self.cache:
            self.cache[key] = self.run(text, layer, ask=ask, max_new=0)['L'].mean(0).to(self.device)
        return self.cache[key]

    def base(self, text, layer, ask=ASK, max_new=400, keep_going=False):
        key = ('b', text, layer, ask, max_new, keep_going)
        if key not in self.cache:
            if len(self.cache) > 400:
                self.cache.clear()
            self.cache[key] = self.run(text, layer, ask=ask, max_new=max_new, keep_going=keep_going)
        return self.cache[key]

    def look(self, text, knobs):
        """One lens setting -> what Qwen now says, how it reads the passage, and how far the state moved.
        A long passage is cut into chunks; each chunk gets the same lens and its own retelling."""
        with self.lock:
            layer = max(0, min(len(self.layers) - 1, int(knobs.get('layer', len(self.layers) // 2))))
            ask = knobs.get('ask') or ASK
            max_new = int(knobs.get('max_new', 400))
            go = bool(knobs.get('keep_going', False))
            parts = self.chunks(text, int(knobs.get('chunk', 2000)))
            tgt = None if neutral(knobs) else self.target(knobs.get('pan', ''), layer, ask)
            bases, runs = [], []
            for i, part in enumerate(parts):
                if len(parts) > 1:
                    print(f'  chunk {i + 1}/{len(parts)}', end='\r', flush=True)
                b = self.base(part, layer, ask, max_new, go)
                r = b if neutral(knobs) else self.run(part, layer, edit=lambda x: apply(x, knobs, tgt), ask=ask, max_new=max_new, keep_going=go)
                bases.append(b)
                runs.append(r)
            cat = lambda rs, k: torch.cat([q[k] for q in rs])
            BL, RL, BF, RF = cat(bases, 'L'), cat(runs, 'L_lensed'), cat(bases, 'final'), cat(runs, 'final')
            join = lambda rs, k: '\n\n'.join(q[k] for q in rs)
            flat = lambda rs, k: [t for q in rs for t in q[k]]
            answer, base_answer = join(runs, 'answer'), join(bases, 'answer')
            read, base_read = flat(runs, 'read'), flat(bases, 'read')
            top5, base_top5 = flat(runs, 'top5'), flat(bases, 'top5')
            cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item()
            mu = BL.mean(0)
            step = max(1, BL.shape[0] // 3000)
            _, _, vt = torch.linalg.svd(BL[::step] - mu, full_matrices=False)
            xy = lambda x: ((x[::step] - mu) @ vt[:2].T).tolist()
            sm = difflib.SequenceMatcher(None, base_answer.split(), answer.split(), autojunk=False)
            return dict(layer=layer, layers=len(self.layers), answer=answer, base_answer=base_answer,
                        read=read, base_read=base_read, top5=top5, base_top5=base_top5, tokens=flat(bases, 'tokens'), chunks=len(parts),
                        cos_layer=round(cos(RL, BL), 4), cos_final=round(cos(RF, BF), 4),
                        words_same=round(sm.ratio(), 3),
                        read_same=round(sum(a == b for a, b in zip(read, base_read)) / max(1, len(base_read)), 3),
                        map=dict(base=xy(BL), lensed=xy(RL)), knobs=knobs)

    def sweep(self, text, knob, knobs=None):
        knobs = dict(knobs or {})
        values = SWEEPS[knob] or list(range(0, len(self.layers), max(1, len(self.layers) // 7)))
        rows = []
        for v in values:
            k = dict(knobs, **{knob: v})
            r = self.look(text, k)
            rows.append(dict(value=v, answer=r['answer'], cos_layer=r['cos_layer'], cos_final=r['cos_final'],
                             words_same=r['words_same'], read_same=r['read_same'], chunks=r['chunks']))
        return rows


def load(name='Qwen/Qwen3-1.7B', device=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if device == 'cuda' else torch.float32)
    return Reader(model.to(device).eval().requires_grad_(False), tok, device)


# ------------------------------------------------------------------ page + server
def serve(reader, port, open_browser=True, host='127.0.0.1', limits=None):
    """limits (for a public Space): dict(chars=, max_new=, chunks=) caps what one request may ask for."""
    limits = limits or {}
    html = (HERE / 'context.html').read_text(encoding='utf-8')
    sample = (HERE / 'sample.txt').read_text(encoding='utf-8') if (HERE / 'sample.txt').exists() else ''
    page = html.replace('/*BOOT*/', 'window.BOOT=' + json.dumps(dict(sample=sample, layers=len(reader.layers), ask=ASK)) + ';').encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, kind):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(page, 'text/html; charset=utf-8')

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            text = str(req.get('text', ''))
            knobs = dict(req.get('knobs', {}))
            if limits:
                text = text[:limits.get('chars', len(text))]
                knobs['max_new'] = min(int(knobs.get('max_new', 400)), limits.get('max_new', 10 ** 9))
                knobs['chunk'] = max(int(knobs.get('chunk', 2000)), 200)
                if len(reader.chunks(text, knobs['chunk'])) > limits.get('chunks', 10 ** 9):
                    self._send(json.dumps(dict(ok=False, error=f"too long for this Space: over {limits['chunks']} chunks; run it locally for books")).encode(), 'application/json')
                    return
                req['knobs'] = knobs
            try:
                if self.path == '/sweep':
                    out = dict(ok=True, rows=reader.sweep(text, req.get('knob', 'zoom'), req.get('knobs', {})))
                else:
                    out = dict(ok=True, **reader.look(text, req.get('knobs', {})))
            except Exception as e:  # show the error in the page instead of a dead socket
                out = dict(ok=False, error=f'{type(e).__name__}: {e}')
            self._send(json.dumps(out).encode(), 'application/json')

    srv = ThreadingHTTPServer((host, port), H)
    url = f'http://{"127.0.0.1" if host == "0.0.0.0" else host}:{port}/'
    print('Context lens at', url, '(Ctrl+C to stop)')
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3-1.7B')
    ap.add_argument('--device')
    ap.add_argument('--port', type=int, default=8766)
    ap.add_argument('--no-open', action='store_true')
    ap.add_argument('--text', help='file with the passage (for --sweep)')
    ap.add_argument('--sweep', choices=list(SWEEPS))
    ap.add_argument('--layer', type=int)
    ap.add_argument('--pan', default='', help='target text for the alpha sweep')
    ap.add_argument('--control', nargs='?', const='random', default='', choices=['random', 'shuffle'], help='random: same damage, random direction; shuffle: average random tokens, not neighbours')
    ap.add_argument('--chunk', type=int, default=2000, help='tokens per chunk for long passages (0 = never cut)')
    ap.add_argument('--max-new', type=int, default=400, help='longest retelling per chunk, in tokens')
    ap.add_argument('--keep-going', action='store_true', help='Qwen may not end its answer; it continues until --max-new')
    ap.add_argument('--zoom', type=int, default=1, help='fixed zoom while sweeping something else')
    ap.add_argument('--rank', type=int, default=0, help='fixed aperture while sweeping something else')
    ap.add_argument('--alpha', type=float, default=0.0, help='fixed pan while sweeping something else')
    a = ap.parse_args()
    reader = load(a.model, a.device)
    if not a.sweep:
        return serve(reader, a.port, not a.no_open)
    text = Path(a.text or HERE / 'sample.txt').read_text(encoding='utf-8')
    knobs = dict(pan=a.pan, control=a.control, zoom=a.zoom, rank=a.rank, alpha=a.alpha, chunk=a.chunk, max_new=a.max_new, keep_going=a.keep_going)
    if a.layer is not None:
        knobs['layer'] = a.layer
    rows = reader.sweep(text, a.sweep, knobs)
    for r in rows:
        print(f"\n--- {a.sweep} = {r['value']}   cos@layer {r['cos_layer']:.3f}  cos@final {r['cos_final']:.3f}  "
              f"words same {r['words_same']:.2f}  read same {r['read_same']:.2f}\n{r['answer']}")
    out = HERE / 'runs' / f"{time.strftime('%Y%m%d-%H%M%S')}-context-{a.sweep}"
    out.mkdir(parents=True, exist_ok=True)
    (out / 'sweep.json').write_text(json.dumps(dict(text=text, knob=a.sweep, knobs=knobs, model=a.model, rows=rows), indent=1), encoding='utf-8')
    print('\nsaved', out / 'sweep.json')


if __name__ == '__main__':
    main()
