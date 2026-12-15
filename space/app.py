"""Context lens, Gradio Space (free CPU works).

Space variables (Settings -> Variables), all optional:
  MODEL       default Qwen/Qwen3-1.7B   (Qwen/Qwen3-0.6B is about 3x faster on free CPU)
  MAX_CHARS   default 30000             longest passage one request may send
  MAX_NEW     default 600               longest retelling per chunk, in tokens
  MAX_CHUNKS  default 6                 longer texts are refused here (run it locally for books)
"""
import difflib
import html
import json
import os

import gradio as gr
import torch

import context

ZOOM = {'off': 1, '2': 2, '4': 4, '8': 8, '16': 16, '32': 32, '64': 64, 'all': 100000}
RANK = {'off': 0, '32': 32, '16': 16, '8': 8, '4': 4, '3': 3, '2': 2, '1': 1}
CONTROL = {'none (the lens)': '', 'random: same damage, random direction': 'random',
           'shuffle: average random tokens, not neighbours': 'shuffle'}
LIMITS = dict(chars=int(os.environ.get('MAX_CHARS', 30000)), max_new=int(os.environ.get('MAX_NEW', 600)),
              chunks=int(os.environ.get('MAX_CHUNKS', 6)))
ADD, DEL = 'background:#dff1e3;border-radius:3px', 'background:#f8dedb;text-decoration:line-through;color:#777;border-radius:3px'
e = html.escape


def word_diff(a, b, show_del=True, show_ins=True):
    """Lensed retelling b against the unlensed a, word by word; paragraph breaks kept."""
    A, B = a.replace('\n\n', ' ¶ ').split(), b.replace('\n\n', ' ¶ ').split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, B, autojunk=False).get_opcodes():
        if op in ('replace', 'delete') and show_del:
            out += [f'<span style="{DEL}">{e(w)}</span>' for w in A[i1:i2] if w != '¶']
        if op in ('replace', 'insert'):
            out += [w if w == '¶' else (f'<span style="{ADD}">{e(w)}</span>' if show_ins else e(w)) for w in B[j1:j2]]
        if op == 'equal':
            out += [w if w == '¶' else e(w) for w in B[j1:j2]]
    return ' '.join(out).replace(' ¶ ', '<br><br>').replace('¶', '<br><br>')


def stats(r):
    cell = lambda v, l: f'<div style="min-width:120px"><div style="font-size:20px;font-weight:600">{v}</div><div style="color:#777;font-size:12px">{l}</div></div>'
    s = cell(f"{r['cos_layer']:.3f}", 'cosine to original, lens layer') + cell(f"{r['cos_final']:.3f}", 'cosine at the last layer')
    s += cell(f"{r['words_same'] * 100:.0f}%", 'retelling unchanged') + cell(f"{r['read_same'] * 100:.0f}%", 'next-word guesses unchanged')
    if r['chunks'] > 1:
        s += cell(r['chunks'], 'chunks, each lensed and retold')
    return f'<div style="display:flex;gap:18px;flex-wrap:wrap">{s}</div>'


def guesses(r, show_words=True, cap=3000):
    tip = lambda row: '\n'.join(f'{json.dumps(w)} {p * 100:.1f}%' for w, p in row)
    cells = []
    for i, t in enumerate(r['read'][:cap]):
        bg = '' if t == r['base_read'][i] else 'background:#f8dedb;'
        title = e(f"after {json.dumps(r['tokens'][i])}\nlens:\n{tip(r['top5'][i])}\nno lens:\n{tip(r['base_top5'][i])}")
        word = f'<span style="color:#888;font-size:10px;white-space:pre">{e(r["tokens"][i])}</span>' if show_words else ''
        cells.append(f'<span title="{title}" style="{bg}display:inline-flex;flex-direction:column;padding:1px 2px;border-radius:3px">'
                     f'{word}<span style="white-space:pre">{e(t)}</span></span>')
    more = f' <span style="color:#888">… {len(r["read"]) - cap} more</span>' if len(r['read']) > cap else ''
    return ('<div style="display:flex;flex-wrap:wrap;gap:2px 1px;font:12px/1.3 ui-monospace,Consolas,monospace">'
            + ''.join(cells) + more + '</div>')


def scatter(r, w=640, h=260):
    b, l = r['map']['base'], r['map']['lensed']
    pts = b + l
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    sx = lambda x: 8 + (x - x0) / ((x1 - x0) or 1) * (w - 16)
    sy = lambda y: 8 + (y - y0) / ((y1 - y0) or 1) * (h - 16)
    lines = ''.join(f'<line x1="{sx(p[0]):.1f}" y1="{sy(p[1]):.1f}" x2="{sx(q[0]):.1f}" y2="{sy(q[1]):.1f}" stroke="#ccc" stroke-width="0.6"/>' for p, q in zip(b, l))
    dots = ''.join(f'<circle cx="{sx(p[0]):.1f}" cy="{sy(p[1]):.1f}" r="2" fill="#9aa3ad"/>' for p in b)
    dots += ''.join(f'<circle cx="{sx(p[0]):.1f}" cy="{sy(p[1]):.1f}" r="2.4" fill="#c2491d"/>' for p in l)
    return f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto">{lines}{dots}</svg>'


def build(reader, limits=LIMITS):
    n_layers = len(reader.layers)

    def knobs_of(layer, zoom, rank, alpha, pan, control, ask, chunk, max_new, keep_going):
        return dict(layer=int(layer), zoom=ZOOM[zoom], rank=RANK[rank], alpha=float(alpha), pan=pan or '',
                    control=CONTROL[control], ask=ask or context.ASK, chunk=max(200, int(chunk)),
                    max_new=min(int(max_new), limits['max_new']), keep_going=bool(keep_going))

    def check(text, knobs):
        text = (text or '')[:limits['chars']]
        if not text.strip():
            raise gr.Error('Paste a passage first.')
        if len(reader.chunks(text, knobs['chunk'])) > limits['chunks']:
            raise gr.Error(f"Too long for this Space (over {limits['chunks']} chunks). Run it locally for books: github.com/anttiluode/Another")
        return text

    def render(r, show_del, show_ins, show_words):
        if not r:
            return '', '', '', ''
        return ('<div style="font-size:15px;line-height:1.6;overflow-wrap:anywhere">' + word_diff(r['base_answer'], r['answer'], show_del, show_ins) + '</div>', stats(r),
                guesses(r, show_words), scatter(r))

    def look(text, *args):
        *k, show_del, show_ins, show_words = args
        knobs = knobs_of(*k)
        r = reader.look(check(text, knobs), knobs)
        return (r, *render(r, show_del, show_ins, show_words))

    def sweep(text, knob, *args):
        *k, show_del, show_ins, _ = args
        knobs = knobs_of(*k)
        rows = reader.sweep(check(text, knobs), knob, knobs)
        first = rows[0]['answer']
        out = []
        for x in rows:
            v = 'all' if x['value'] == 100000 else x['value']
            out.append(f'<div style="display:grid;grid-template-columns:80px 1fr;gap:10px;border-top:1px solid #ddd;padding:8px 0">'
                       f'<div><b>{v}</b><div style="color:#777;font-size:12px">cos {x["cos_final"]:.2f}<br>same {x["words_same"] * 100:.0f}%</div></div>'
                       f'<div style="overflow-wrap:anywhere">{word_diff(first, x["answer"], show_del, show_ins)}</div></div>')
        return f'<h4 style="margin:0">Sweep: {knob} (other knobs held, each row diffed against the first)</h4>' + ''.join(out)

    with gr.Blocks(title='Context lens') as demo:
        gr.Markdown('# Context lens\nThe words stay. The lens bends Qwen\'s hidden states over the passage at one layer, then Qwen retells it from the bent context. '
                    '[Code and controls](https://github.com/anttiluode/Another). On free CPU one look takes about a minute.')
        last = gr.State(None)
        with gr.Row():
            with gr.Column(scale=5):
                text = gr.Textbox(label='Passage', lines=12, max_lines=30,
                                  value=(context.HERE / 'sample.txt').read_text(encoding='utf-8') if (context.HERE / 'sample.txt').exists() else '')
                ask = gr.Textbox(label='Question Qwen answers about it', value=context.ASK)
                with gr.Row():
                    chunk = gr.Number(label='chunk (tokens)', value=2000, minimum=200, step=100)
                    max_new = gr.Number(label='answer up to (tokens)', value=min(400, limits['max_new']), minimum=20, maximum=limits['max_new'], step=20)
                    keep_going = gr.Checkbox(label='keep going (never stop)', value=False)
                layer = gr.Slider(0, n_layers - 1, value=n_layers // 2, step=1, label='layer')
                zoom = gr.Radio(list(ZOOM), value='off', label='zoom: neighbouring tokens share one direction')
                rank = gr.Radio(list(RANK), value='off', label="aperture: keep only the passage's top-k directions")
                alpha = gr.Slider(0, 1.5, value=0, step=0.05, label='pan strength')
                pan = gr.Textbox(label='pan toward (any text)', placeholder='a storm at sea')
                control = gr.Radio(list(CONTROL), value='none (the lens)', label='control')
                go = gr.Button('Look', variant='primary')
                with gr.Row():
                    knob = gr.Dropdown(['zoom', 'rank', 'alpha', 'layer'], value='zoom', label='sweep which knob')
                    sw = gr.Button('Sweep')
            with gr.Column(scale=7):
                with gr.Row():
                    show_del = gr.Checkbox(label='show removed words', value=True)
                    show_ins = gr.Checkbox(label='highlight new words', value=True)
                    show_words = gr.Checkbox(label='show passage words over guesses', value=True)
                gr.Markdown('### Qwen retells it, through the lens\ngreen = new words, struck = words from the unlensed retelling that disappeared')
                answer = gr.HTML()
                gr.Markdown('### How far the context moved')
                st = gr.HTML()
                gr.Markdown("### Next-word guesses across the passage\nUnder each passage word, the word Qwen's last layer guesses comes next. Each guess only looks backwards from its own spot, so the row is not a sentence (it looks jumbled even with the lens off). Shaded where the lens changed the guess; hover for the top five with probabilities. One narrow readout, not Qwen's whole reading.")
                gs = gr.HTML()
                gr.Markdown('### Hidden states of the passage at this layer (top two directions)\ngrey = unlensed tokens, orange = lensed, lines join each token to where it moved')
                mp = gr.HTML()
                swout = gr.HTML()
        k = [layer, zoom, rank, alpha, pan, control, ask, chunk, max_new, keep_going]
        shows = [show_del, show_ins, show_words]
        go.click(look, [text, *k, *shows], [last, answer, st, gs, mp])
        sw.click(sweep, [text, knob, *k, *shows], [swout])
        for c in shows:
            c.change(render, [last, *shows], [answer, st, gs, mp])
    return demo


if __name__ == '__main__':
    torch.set_num_threads(os.cpu_count() or 2)
    reader = context.load(os.environ.get('MODEL', 'Qwen/Qwen3-1.7B'))
    print('device:', reader.device)
    build(reader).queue(default_concurrency_limit=1).launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)))
