# Another — a context lens

**Next:** [SemanticControlKnob](https://github.com/anttiluode/SemanticControlKnob) follows this lens with a continuous contrast knob, a sealed mode that closes the clean-passage leak (the lens edits one layer only, so the answer can still read the untouched passage below it), and a paper: [*One note and a choir*](https://github.com/anttiluode/SemanticControlKnob/blob/main/PAPER.md). Read the layer results with that leak in mind.

`index.html` is a static page (GitHub Pages) that explains the lens: what it edits, what Qwen retold, and the controls. The instrument itself is `context.py`.

![pic](pic.png)

Paste a chunk of text. Change the lens. Watch Qwen retell it.

The words of the passage never change. The lens edits **Qwen's hidden states** over the passage, at one layer, while the prompt is being read. Every later layer, and the whole answer, is Qwen working from that edited context. So what you see changing in the retelling is a change in context space, not in the prompt.

```bat
python3.13 context.py
```

Loads Qwen/Qwen3-1.7B once (BF16 on CUDA) and opens a local page. Same environment as ThoughtBuilder. `--model`, `--device cpu`, `--port`, `--no-open` work as usual.

## As a Hugging Face Space (Gradio, free CPU)

Everything for the Space is in `space/`: `app.py` (Gradio UI over the same lens code), `requirements.txt` (CPU torch, transformers 5.27.1), the Space card `README.md` (sdk gradio 6.33.1), and copies of `context.py` and `sample.txt` (a test fails if the copy goes stale). Public limits: 30,000 characters, 600 tokens per retelling, 6 chunks (Space variables `MAX_CHARS`, `MAX_NEW`, `MAX_CHUNKS`); one request at a time. Tested here with gradio 6.33.1 + transformers 5.27.1 on the tiny model; real Qwen untested in that stack.

1. On huggingface.co: New Space → name `ContextLens` → SDK **Gradio** → Blank → hardware CPU basic (free) → Create.
2. From the repo folder:

```bat
python3.13 -m pip install -U huggingface_hub
hf auth login
hf upload Aluode/ContextLens space . --repo-type space
```

The first start downloads Qwen3-1.7B (~4 GB). On free CPU a look takes about a minute; set the Space variable `MODEL=Qwen/Qwen3-0.6B` for ~3x faster.

## The knobs

| knob | what it does to the passage's hidden states at the chosen layer |
|---|---|
| layer | where the lens sits (0 to 27) |
| zoom | each token becomes the mean of its window of 2, 4, 8 … tokens, up to "all" (the whole passage collapses to one direction). Blur along the text. |
| aperture | keep only the passage's own top 32 … 1 principal directions |
| pan | shift the passage toward the centroid of any text you type (`a storm at sea`); 1.0 puts the centroid exactly there |
| control | every token gets the same size push the lens gave it, in a random direction (one shared direction for a pure pan). Works with every knob. |

Zoom and aperture keep each token's length, so they change direction, not loudness. Order: zoom → aperture → pan.

## Long texts (no end)

Paste anything, a chapter or a whole book. There is no length limit. A passage longer than **chunk** tokens (default 2000) is cut at paragraph, then sentence, boundaries; every chunk is read with the **same lens** and retold on its own, and the retellings follow each other in order. Zoom windows, aperture and the pan's centroid are computed inside each chunk. The retelling per chunk runs to its natural end (up to **answer up to** tokens, default 400), so it is no longer cut off mid-sentence. Memory stays flat: the "read" view is computed 256 tokens at a time, never as a vocabulary × length matrix. Time grows with the number of chunks (a 100-chunk book is a few minutes per look). Qwen still ends an answer when it thinks it is done. Tick **keep going (never stop)** and it is not allowed to end: when it would stop it takes its next-best word, until the token limit (raise it up to 8000). Expect it to wander or repeat once the passage is used up. Terminal equivalents: `--chunk 2000 --max-new 400 --keep-going`.

## What the page shows

- **Retelling**: Qwen's answer through the lens, word-diffed against its unlensed answer (green new, struck gone). Untick **show removed words** to read only the lensed text; untick **highlight new words** for plain text.
- **How far the context moved**: cosine to the original states at the lens layer and at the last layer, % retelling unchanged, % of next-word expectations unchanged.
- **Next-word guesses across the passage**: under each passage word, the word Qwen's last layer guesses comes next (hover: top five with probabilities, lens and no lens). Each guess looks only backwards from its own spot, so the row is not a sentence and looks jumbled even without a lens (a reviewer's correction of the earlier title "the passage as Qwen now reads it"). Shaded where the lens changed the guess. Zoom makes whole windows share one guess, which is why blocks of repeated words appear. It is one narrow readout; the retelling uses far more of the hidden state than its top word.
- **Map**: the passage's tokens in their top two directions, grey before and colour after, with lines showing where each moved.
- **Sweep**: one knob through all its settings with the other knobs held, every retelling stacked and diffed against the first row.

Without the page (results saved to `runs/…-context-<knob>/sweep.json`, push them and I'll read them):

```bat
python3.13 context.py --sweep zoom --layer 14
python3.13 context.py --sweep rank --layer 14
python3.13 context.py --sweep alpha --layer 14 --pan "a storm at sea"
python3.13 context.py --sweep alpha --layer 14 --pan "a storm at sea" --control
python3.13 context.py --sweep layer --zoom 16
python3.13 context.py --text my_passage.txt --sweep zoom
python3.13 -m unittest -v test_context
```

## First real run (Qwen3-1.7B, layer 14, the fishing passage in sample.txt)

**Zoom** (`runs/20261215-184935-context-zoom`). The retelling stays fluent all the way; detail goes first, the scene last:

| zoom | retelling (shortened) |
|---|---|
| off | Old Marta mends a torn net; grandson wants to go; wind makes the sea dangerous; she teaches him a strong knot |
| 4 | boats leave at dawn, Old Marta stays behind, teaches grandson a knot "that would hold when everything else failed" |
| 8 | "old Mary", "her son", "the sun would make things worse" (names and relations start to slip) |
| 16 | fishermen leave, a young man is warned the sea would be rough, learns to stay calm |
| all | a boy watches a woman by the shore, waiting for the wind to calm down |

**Pan toward "a storm at sea"** (`runs/20261215-185009-context-alpha`): unchanged at 0.25; at 0.5 Qwen pulls in "the sea would be angry by noon" from the passage; at 1.0 "A storm was brewing … his grandmother taught him a knot that could hold in the most dangerous conditions" (storm in, story skeleton kept); at 1.5 only the storm is left.

**Controls** (`runs/20261215-185345-context-zoom`, `runs/20261215-185426-context-alpha`): every token got the same size push as the lens gave it, in a random direction.

| | lens | random push, same size |
|---|---|---|
| pan 1.0 toward storm: cosine at lens layer | 0.897 | 0.889 (matched) |
| pan 1.0: cosine at last layer | **0.867** | 0.967 |
| pan 1.0 / 1.5: "storm" in the retelling | **2 / 3 times** | 0 / 0 |
| zoom all: cosine at lens layer | 0.681 | 0.783 |
| zoom all: cosine at last layer | **0.729** | 0.955 |
| zoom ≥ 8: Marta still in the story | **no** | yes, every row |

- The random push is **washed out** by the later layers (final cosine 0.93–0.99); the lens push **survives** to the last layer (0.73–0.87). Qwen reads the lens's directions and ignores random ones of the same size.
- Pan: same damage, only the real direction brings the storm in.
- Zoom: even at the control's strongest (layer cosine 0.783, slightly weaker than lens zoom 8 at 0.773) the story is intact with Marta, the net and the knot, while lens zoom 8 has already lost Marta's name and her relation to the boy.
- Curious side effect: the random push made Qwen quote the passage *more* closely ("the sea would be angry by noon", "the knot that holds when everything else gives way") than its unlensed paraphrase did.

**Exact controls** (`runs/20261215-192343-context-zoom` random, `runs/20261215-192429-context-zoom` shuffle). Random now turns every token by exactly the lens's angle, so the layer cosine matches to three decimals.

| zoom | lens: cos layer → last | random, same angle: cos layer → last | shuffle (random tokens averaged): cos layer → last |
|---|---|---|---|
| 2 | 0.901 → 0.892 | 0.901 → 0.984 | 0.858 → 0.866 |
| 4 | 0.830 → 0.820 | 0.830 → 0.966 | 0.774 → 0.806 |
| 8 | 0.773 → 0.776 | 0.773 → 0.943 | 0.726 → 0.773 |
| 16 | 0.738 → 0.758 | 0.738 → 0.928 | 0.703 → 0.752 |
| all | 0.681 → 0.729 | 0.681 → 0.902 | identical to lens by construction |

- **Random, same angle**: the story survives at every setting (Marta, the torn net, the knot, "angry by noon"). Equal damage in a random direction is mostly washed out by later layers (last-layer cosine ≥ 0.90). So the zoom's effect is not the size of the damage.
- **Shuffle** survives to the last layer like the lens does (averages of real token states are states Qwen reads), but it loses the story faster. Compare at about the same layer cosine:
  - lens zoom 8 (0.773): "old Mary stayed behind, tying a knot … her son went out with the others … she warned him" (characters, relation, warning, knot)
  - shuffle zoom 4 (0.774): "The sea was calm, and the man watched as the boat left the shore, while the old woman sat by the shore, tying a knot on the sea"
  - lens zoom 16 (0.738): fishermen leave, a young man is warned the sea would be rough, learns to stay calm
  - shuffle zoom 8 (0.726): "The man stayed by the shore as the tide came in … The man sat by the shore, waiting …" (looping)
- So: averaging real states keeps them readable, and averaging **neighbours** keeps more of the story per unit of change than averaging random tokens. Neighbouring tokens share meaning, and the zoom uses that. It behaves like a low-pass filter on the passage.

What this does and does not show: pan is activation steering, which is well known. The zoom (training-free, norm-keeping blockwise averaging of the residual stream as a continuous zoom) I have not seen as such, but no priority claim. One passage, one layer, so far.

## Status

Built and tested only on a tiny random Qwen3 (this workspace cannot download Qwen). Tested: the neutral lens is an exact identity; a hook that changes nothing leaves the answer identical; the lens only touches the passage's tokens; zoom and aperture keep norms; pan with 1.0 moves the centroid exactly onto the target; the control has the same length; edits reach the last layer. **Not yet known**: what real Qwen does. Whether zooming out gives a gist, whether panning toward "storm" brings storms into the retelling, and whether the random control is any different: that is exactly what the first runs will show. If the control changes the retelling as much as the real pan, the pan is just a push, not a direction.

---

# The original verified zoo fixture (and Qwen trials)

Everything below is the earlier version: locked to the SHA-256 of `zoo.py`, with 87 behavioural cases that do execute that one fixture. It now lives in `fixture.py`, `fixture_run.py`, `test_fixture.py`, `zoo.html` (the old `index.html`; `index.html` is now the context-lens explainer). 

Zoom out from a zoo feeding loop, pan to a GPU queue, zoom back into Python. The source stays outside the moving prompt. Changing views never asks the model to reconstruct what it forgot.

## Try it on Windows

Open **zoo.html** directly, or publish the repository root with GitHub Pages. No server, network or model needed for the reference demo. Click **Play transfer**, then **Run one round** three times. Compare **Rotate priority** with fixed order. The Local policy follows you to every domain. Save Python from Fine or Local.

For a fresh, standalone HTML report generated from Python:

```bat
python3.13 fixture_run.py
```

For the actual experiment, use the same environment as ThoughtBuilder (recent PyTorch and Transformers with Qwen3 support). Only the model mode requires these dependencies; the first model load may need a download.

```bat
python3.13 -u fixture_run.py --qwen --balanced
```

Use --no-open to avoid opening the browser, --device cpu for CPU, --model to change checkpoint, --seed 43 to shuffle the menus again. Default Qwen/Qwen3-1.7B, BF16 on CUDA, float32 on CPU. Omit --balanced for a quicker but position-sensitive run. A compatible tokenizer needs single spaced A–F tokens. Results in runs/TIMESTAMP-SUFFIX/:

- **view.html** — self-contained. Pan to each destination to see the model's route and mapping, inspect the draft and compare all four views.
- **results.json** — model mode only. Includes route decisions, forced-view trials, controls and probabilities over the available letters.
- **gpu.py**, **warehouse.py**, **microgrid.py** — model proposals only if the selected mapping matches and passes the suite. Rejected proposals are saved as **.rejected.txt** instead. The reference editor always shows the verified version, not a silently repaired model draft.

To inspect a different Python file locally:

```bat
python3.13 fixture_run.py --source my_program.py
```

That path only parses syntax. Fine is the file text, Local masks common identifiers and strings, Region lists signatures/calls, Orbit counts syntax nodes. This is neither a scope-aware renamer nor a privacy filter. The HTML embeds the file; do not share it if private. Arbitrary code is never executed or ported. Only the exact built-in fixture supports verified transfer.

## Who does what?

Python holds the zoo source, role vocabulary and four target dictionaries. It transforms a closed AST, including the category literal, and can insert a rotating-priority update before return. Region and Orbit are specialized descriptions for this mechanism, not universal program inference. Fine restores the source from storage; a lossy summary alone cannot regenerate it. Editing zoo.py invalidates the fixture check by design.

Qwen starts at Fine. It can commit immediately or inspect up to two other views, including revisits. Each call receives only the current projection and task, not a growing history. The final view selects the proposal. Qwen assigns the three consumer fields (category, cost and remaining need) to target fields, choosing among all six permutations. Other slots, domains and the code generator are supplied by Python. The same choice is also scored independently at each level. No model-written code is executed.

--balanced averages candidate probabilities across cyclic menu rotations. To check for word matching, the Opaque control substitutes shuffled neutral field names into Local; No code removes the source but keeps those exact options. Compare mapping success across multiple seeds. A uniform random guess hits 1/6. Do not treat repeated shuffles or the 87 checks as independent discoveries. This is a pilot on one program, not proof of general transfer. No latent/J-space steering yet.

## What counts as a working transfer?

The checker uses the **target caller's** public fields and compares returned budget, remaining deficits and service order against the matching zoo policy on 87 cases, including empty inputs, filtering, partial budgets, oversupply and repeated calls. A wrong mapping is not inverted to help it pass. Run:

```bat
python3.13 -m unittest -v test_fixture
```

The example intentionally preserves quirks: capacity and temperature are stored but never enforced; the tag is ignored. A grant spends the full cost even if need is smaller or zero. Rotating the starting item illustrates one change, not a fairness guarantee. All domains are toy allocators, not hardware controllers. The GPU version subtracts tokens from outstanding tokens, not milliseconds.

Example of using an exported GPU reference:

```python
from types import SimpleNamespace
from gpu import GPUNode

node = GPUNode("local", 4, 55)
job = SimpleNamespace(queue_class="inference", chunk_tokens=3, remaining_tokens=9)
node.jobs.append(job)
print(node.dispatch(5), job.remaining_tokens)  # 2 6
```
