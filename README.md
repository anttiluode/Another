# Another — paste code, change the lens, see what changes

Paste any Python. Switch between four views of the same program, pan it into another domain's vocabulary, and see exactly what each lens did to the context.

```bat
python3.13 another.py
```

That opens a local page (standard library only, no model, no network). Paste into the left box; the right side shows **Fine / Local / Region / Orbit / Pan**, a "show change from previous view" diff, and a size/vocabulary table. Or without a server:

```bat
python3.13 another.py --source my_program.py --frame GPU
python3.13 another.py --source my_program.py --html out.html
python3.13 -m unittest -v
```

| view | what it is |
|---|---|
| Fine | your text, untouched |
| Local | same control flow; every name *you* chose becomes a typed slot (`T1` class, `f1` function, `p1` parameter, `v1` variable, `a1` field, `S1` string). Builtins, imports and library calls stay. |
| Region | generated summary per function: what it loops over, branches on, writes, reads, calls |
| Orbit | control-flow skeleton only, e.g. `f1 = set loop{if{set}} ret` |
| Pan | Local's slots filled from another domain's vocabulary (Zoo, GPU, Warehouse, Microgrid built in), giving real code again |

## What is checked, and what is not

Checked on every paste, all deterministic, **none of it runs your code** (it is only parsed):

- the panned program parses;
- it has the same Local view as the original (same structure, renamed);
- renaming back gives the identical syntax tree (round trip);
- the renaming is one-to-one, and no frame word collides with a library or builtin name (a clash is renamed with a `_2` suffix and reported).

**Not** checked: that the renamed program *behaves* the same. Field names looked up as strings (`getattr`, dict keys, JSON, `**kwargs`) are not followed, and renaming is consistent per identifier rather than full scope analysis (a local called `max` shadowing the builtin is renamed everywhere). String literals in Pan keep their original words (the "author words left" column shows this). Region and Orbit are one-way summaries, not reversible.

## What this does and does not show about models

The lens changes the *view* of the source; the source itself never moves. The table makes the effect on the context measurable without a model (e.g. Local removes every author-chosen word; Orbit is a small fraction of the characters). **Whether a language model reasons better, worse or differently from a lens-changed view has not been tested in this general tool**; the earlier Qwen trials (below) used only the single zoo fixture, where the Region and Orbit views were hand-written templates and the mapping step was the model's actual choice.

---

# The original verified zoo fixture (and Qwen trials)

Everything below is the earlier version: locked to the SHA-256 of `zoo.py`, with 87 behavioural cases that do execute that one fixture. It now lives in `fixture.py`, `fixture_run.py`, `test_fixture.py`, `index.html`. The general tool above does not replace its behavioural verification; it generalises the views.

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
