---
title: Context Lens
emoji: 🔍
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Zoom, aperture and pan on Qwen's hidden states over a passage
---

# Context lens

Paste a passage. The words never change: the lens bends Qwen3's hidden states over the passage at one layer, and Qwen retells it from the bent context.

- **zoom**: neighbouring tokens share one direction (blur along the text). Details go first, the setting last.
- **aperture**: keep only the passage's own top-k directions.
- **pan**: push the passage toward any text you type.
- **control**: the same damage in a random direction, or averaging random tokens instead of neighbours. Use it to check the lens is doing the work.

On free CPU hardware one look takes roughly a minute with Qwen3-1.7B (each look generates two retellings the first time). For speed set the variable `MODEL=Qwen/Qwen3-0.6B`, or pick GPU hardware and change the torch line in the Dockerfile to `--index-url https://download.pytorch.org/whl/cu124`. One request runs at a time.

Code, write-up and controls: https://github.com/anttiluode/Another
