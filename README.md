# Another — a context lens

Paste a chunk of text. Change the lens. Watch Qwen retell it.

The words of the passage never change. The lens edits **Qwen's hidden states** over the passage, at one layer, while the prompt is being read. Every later layer, and the whole answer, is Qwen working from that edited context. So what you see changing in the retelling is a change in context space, not in the prompt.

```bat
python3.13 context.py
```

Loads Qwen/Qwen3-1.7B once (BF16 on CUDA) and opens a local page. Same environment as ThoughtBuilder. `--model`, `--device cpu`, `--port`, `--no-open` work as usual.

## The knobs

| knob | what it does to the passage's hidden states at the chosen layer |
|---|---|
| layer | where the lens sits (0 to 27) |
| zoom | each token becomes the mean of its window of 2, 4, 8 … tokens, up to "all" (the whole passage collapses to one direction). Blur along the text. |
| aperture | keep only the passage's own top 32 … 1 principal directions |
| pan | shift the passage toward the centroid of any text you type (`a storm at sea`); 1.0 puts the centroid exactly there |
| control | every token gets the same size push the lens gave it, in a random direction (one shared direction for a pure pan). Works with every knob. |

Zoom and aperture keep each token's length, so they change direction, not loudness. Order: zoom → aperture → pan.

## What the page shows

- **Retelling**: Qwen's answer through the lens, word-diffed against its unlensed answer (green new, struck gone).
- **How far the context moved**: cosine to the original states at the lens layer and at the last layer, % retelling unchanged, % of next-word expectations unchanged.
- **The passage as Qwen now reads it**: at every word, the word Qwen expects next; shaded where the lens changed that expectation.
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

Not yet shown: the **control**. Its first run crashed (a random vector made on the CPU, fixed). Until the same-size random push has been run, these could be "any push of this size" rather than "this lens". Commands:

```bat
python3.13 context.py --sweep zoom --layer 14 --control
python3.13 context.py --sweep alpha --layer 14 --pan "a storm at sea" --control
```

## Status

Built and tested only on a tiny random Qwen3 (this workspace cannot download Qwen). Tested: the neutral lens is an exact identity; a hook that changes nothing leaves the answer identical; the lens only touches the passage's tokens; zoom and aperture keep norms; pan with 1.0 moves the centroid exactly onto the target; the control has the same length; edits reach the last layer. **Not yet known**: what real Qwen does. Whether zooming out gives a gist, whether panning toward "storm" brings storms into the retelling, and whether the random control is any different: that is exactly what the first runs will show. If the control changes the retelling as much as the real pan, the pan is just a push, not a direction.

---

# The original verified zoo fixture (and Qwen trials)

Everything below is the earlier version: locked to the SHA-256 of `zoo.py`, with 87 behavioural cases that do execute that one fixture. It now lives in `fixture.py`, `fixture_run.py`, `test_fixture.py`, `index.html`. 

Zoom out from a zoo feeding loop, pan to a GPU queue, zoom back into Python. The source stays outside the moving prompt. Changing views never asks the model to reconstruct what it forgot.

## Try it on Windows

Open **index.html** directly, or publish the repository root with GitHub Pages. No server, network or model needed for the reference demo. Click **Play transfer**, then **Run one round** three times. Compare **Rotate priority** with fixed order. The Local policy follows you to every domain. Save Python from Fine or Local.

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
