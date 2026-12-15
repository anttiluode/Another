# Another — a structural zoom lens

Zoom out from a zoo feeding loop, pan to a GPU queue, zoom back into Python. The source stays outside the moving prompt. Changing views never asks the model to reconstruct what it forgot.

## Try it on Windows

Open **index.html** directly, or publish the repository root with GitHub Pages. No server, network or model needed for the reference demo. Click **Play transfer**, then **Run one round** three times. Compare **Rotate priority** with fixed order. The Local policy follows you to every domain. Save Python from Fine or Local.

For a fresh, standalone HTML report generated from Python:

```bat
python3.13 another.py
```

For the actual experiment, use the same environment as ThoughtBuilder (recent PyTorch and Transformers with Qwen3 support). Only the model mode requires these dependencies; the first model load may need a download.

```bat
python3.13 -u another.py --qwen --balanced
```

Use --no-open to avoid opening the browser, --device cpu for CPU, --model to change checkpoint, --seed 43 to shuffle the menus again. Default Qwen/Qwen3-1.7B, BF16 on CUDA, float32 on CPU. Omit --balanced for a quicker but position-sensitive run. A compatible tokenizer needs single spaced A–F tokens. Results in runs/TIMESTAMP-SUFFIX/:

- **view.html** — self-contained. Pan to each destination to see the model's route and mapping, inspect the draft and compare all four views.
- **results.json** — model mode only. Includes route decisions, forced-view trials, controls and probabilities over the available letters.
- **gpu.py**, **warehouse.py**, **microgrid.py** — model proposals only if the selected mapping matches and passes the suite. Rejected proposals are saved as **.rejected.txt** instead. The reference editor always shows the verified version, not a silently repaired model draft.

To inspect a different Python file locally:

```bat
python3.13 another.py --source my_program.py
```

That path only parses syntax. Fine is the file text, Local masks common identifiers and strings, Region lists signatures/calls, Orbit counts syntax nodes. This is neither a scope-aware renamer nor a privacy filter. The HTML embeds the file; do not share it if private. Arbitrary code is never executed or ported. Only the exact built-in fixture supports verified transfer.

## Who does what?

Python holds the zoo source, role vocabulary and four target dictionaries. It transforms a closed AST, including the category literal, and can insert a rotating-priority update before return. Region and Orbit are specialized descriptions for this mechanism, not universal program inference. Fine restores the source from storage; a lossy summary alone cannot regenerate it. Editing zoo.py invalidates the fixture check by design.

Qwen starts at Fine. It can commit immediately or inspect up to two other views, including revisits. Each call receives only the current projection and task, not a growing history. The final view selects the proposal. Qwen assigns the three consumer fields (category, cost and remaining need) to target fields, choosing among all six permutations. Other slots, domains and the code generator are supplied by Python. The same choice is also scored independently at each level. No model-written code is executed.

--balanced averages candidate probabilities across cyclic menu rotations. To check for word matching, the Opaque control substitutes shuffled neutral field names into Local; No code removes the source but keeps those exact options. Compare mapping success across multiple seeds. A uniform random guess hits 1/6. Do not treat repeated shuffles or the 87 checks as independent discoveries. This is a pilot on one program, not proof of general transfer. No latent/J-space steering yet.

## What counts as a working transfer?

The checker uses the **target caller's** public fields and compares returned budget, remaining deficits and service order against the matching zoo policy on 87 cases, including empty inputs, filtering, partial budgets, oversupply and repeated calls. A wrong mapping is not inverted to help it pass. Run:

```bat
python3.13 -m unittest -v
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
