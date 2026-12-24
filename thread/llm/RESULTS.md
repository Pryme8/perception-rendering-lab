# Thread order on neural-network weights

**Verdict: essentially no. Ordering the neurons of an MLP block saves under 0.1% on float32 weights and 0.2 to 1% on int8,
and differencing to the previous neuron always made those blocks bigger; the one visible gain is 2% on the int8 token
embedding, which is one table of one small model with one coder.**

Model: `distilgpt2` `model.safetensors`, float32, 352,824,413 bytes, Apache-2.0,
<https://huggingface.co/distilgpt2/resolve/main/model.safetensors> (kept in git-ignored `thread/external/llm_distilgpt2/`,
with the full logs `blocks.log` and `embed.log`; SHA-256 starts `e1ff18884359`).
Script: `python -I weights_compare.py <model> blocks|embed`. Every compressed stream is decoded and compared.

MLP blocks 0 / 2 / 5 (3,072 neurons of 1,537 weights each). Bytes per weight, blocks 0 / 2 / 5:

| Case | Original order | Thread (Euclidean) |
|---|---|---|
| float32, byte planes + deflate | 3.413 / 3.406 / 3.401 | 3.412 / 3.404 / 3.400 |
| float32, byte planes + lzma | 3.385 / 3.378 / 3.374 | 3.383 / 3.377 / 3.374 |
| float32, planes + integer delta + deflate | 3.481 / 3.475 / 3.475 | 3.471 / 3.471 / 3.473 |
| float32, deflate only | 3.725 / 3.719 / 3.717 | 3.724 / 3.718 / 3.717 |
| bf16 (rounded from float32), planes + deflate | 1.413 / 1.405 / 1.400 | 1.411 / 1.403 / 1.399 |
| int8 per tensor, deflate | 0.482 / 0.604 / 0.631 | 0.480 / 0.601 / 0.629 |
| int8, lzma | 0.431 / 0.552 / 0.585 | 0.427 / 0.550 / 0.584 |
| int8, delta + deflate (XOR or subtract, better one) | 0.539 / 0.648 / 0.672 | 0.526 / 0.641 / 0.668 |

Random order matches original order to within 0.0002 with deflate (lzma delta rows vary by up to 0.015). Cosine thread
and a first-principal-component sort are no meaningful improvement on the Euclidean thread. zstd was not available.

**Nearest-neighbour / random-pair distance** (blocks 0, 2, 5): Euclidean 0.82, 0.83, 0.85; cosine 0.79, 0.80, 0.82.
Gaussian noise with the same per-column mean and spread: 0.94 and 0.89. So neurons are a little clustered, not enough:
for near-zero-mean vectors a difference is shorter than the value itself only below about 0.71 (inferred, not measured).

**Token embedding** (50,257 x 768), permutation cost included (98.5 kB, 0.0026 per weight), deflate:

| | Original | Random | Thread cosine | Thread Euclidean |
|---|---|---|---|---|
| float32, planes | 3.397 | 3.400 | 3.399 | 3.399 |
| float32, planes + delta | 3.465 | 3.468 | 3.435 | 3.436 |
| int8, plain | 0.715 | 0.718 | 0.717 | 0.717 |
| int8, delta (subtract) | 0.742 | 0.745 | 0.701 | 0.701 |

Ratios 0.63 (Euclidean), 0.42 (cosine): rows really do have neighbours. Best int8 falls 0.715 to 0.701 (2.0%); float32 does not improve.

**Why the ceiling is low** (counting argument): choosing an order can carry at most log2(H!) bits. For an MLP block
that is 0.00083 bytes per weight (0.02% of float32, under 0.2% of int8). 3D points gain because each has only a few
bytes against a log2(n) of 17 bits or so; a neuron has thousands of weights against 10 bits. The int8 gains above are
larger than this bound, so (inferred) they come from deflate/lzma being far from ideal coders, and a better coder
should get them without reordering. For the embedding the bound equals the ideal cost of the stored permutation.

**Prior work** (7 searches; nothing found that measures this exact lossless test, which is not proof of absence):
- Basu & Varshney, sorting hidden units to remove order redundancy before arithmetic coding: <https://arxiv.org/abs/1804.02800>
- MCWC, aligns permutation-symmetric blocks to predict across layers (lossy, from its abstract): <https://arxiv.org/abs/2605.24754>
- Permute, Quantize, and Fine-tune, permutations to help lossy quantisation: <https://arxiv.org/abs/2010.15703>
- He et al., bits back from rotational symmetries of weights: <https://arxiv.org/abs/2410.01309>
- ZipNN, lossless byte grouping, the real baseline: <https://arxiv.org/abs/2411.05239>
- NeuZip, exponent entropy coding: <https://arxiv.org/abs/2410.20650>; DeepCABAC: <https://arxiv.org/abs/1907.11900>

**Not tested / unverified:** one old 82M model; no model trained in bf16, no gated MLPs, attention heads or 4-bit formats
(the ceiling argument applies to MLP neurons regardless); 3 of 6 blocks; no zstd or context-mixing coder; embedding
only with deflate; greedy thread only, no better tour; prior-work entries read as search summaries or abstracts only.
The reordered blocks give the same output up to float rounding (max relative difference 5e-6, 64 random inputs);
the whole model was never run.
