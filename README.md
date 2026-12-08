# lifeanimation

Artificial life where every cell has its own recurrent neural network brain. Cells live on a toroidal grid with an energy field, moving suns, chemical signals, predation, mitosis with per-weight mutation, and death. No fitness function is written in: whatever survives and divides is what evolves.

**Live (WebGPU):** https://gakonst.github.io/lifeanimation/

Inspired by [this post](https://x.com/fraserpricee/status/2129943442667262031).

## Model

- **Brain:** each cell has `24 inputs → 32 recurrent hidden (tanh) → 12 outputs`, which is 2,220 parameters per cell. Every cell owns its own copy of the weights.
- **Senses:** its own energy, age, hidden-state feedback, and the energy, signals and occupants of nearby cells.
- **Actions:** move, eat field energy (photosynthesis-like), bite a neighbour (predation), divide, and emit signals.
- **Reproduction:** a daughter gets a copy of the parent's brain, with each weight mutated with a small probability. Lineage colour drifts with the mutations, so related cells look alike.
- **Death:** energy runs out, or the cell gets eaten.
- **Diet:** the HUD shows the average plant-to-predator ratio, which shows predators emerging and collapsing over time.

## Web (WebGPU)

`docs/` is a static page with no build step. Everything runs in WGSL compute shaders: field diffusion, a parallel think pass for all cells, 16 interleaved act phases on a 4×4 lattice (so no two acting cells touch the same slot), deferred brain copies with mutation, and a GPU free list for cell slots.

URL parameters:

| param | default | meaning |
|---|---|---|
| `n` | 512 | grid side (multiple of 4) |
| `h` | 32 | hidden size (8/16/32/64) |
| `seed` | 7 | RNG seed |
| `init` | 0.05 | initial fill fraction |
| `sun` | 0.03 | sun strength |
| `cap` | auto | max cells |
| `spf` | 2 | sim steps per frame |

The maximum population is `min(0.75·n², maxStorageBufferBindingSize / brain size)`. With a 1 GiB buffer limit and h=32 that is about 110k cells. GPUs with larger limits fit more.

Run locally: `cd docs && python3 -m http.server` and open http://localhost:8000.

## Native (Rust, CPU)

`native/` is the multi-core CPU version (rayon) that writes raw RGB frames to stdout. It reached about 2.8M live cells on a 2048² grid on a 192-core machine.

```sh
cd native && cargo build --release
# args: grid cap steps frame_every seed downsample
INIT=0.05 ./target/release/evo 2048 3500000 12000 8 7 1 \
  | ffmpeg -f rawvideo -pix_fmt rgb24 -s 2048x2048 -r 30 -i - -pix_fmt yuv420p out.mp4
```

## License

MIT
