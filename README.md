# Learning a Swarm Protocol from Zero

Ronak Patel · Avon Labs · ronak@avonlabs.com

[Paper](paper/main.pdf) · [Source](paper/main.tex) · [Results](data/results.json) · [Learning curves](figures/learning.pdf) · [Relay](figures/relay.pdf)

Four sensors invent token assignments locally. A listener starts with no dictionary and learns unknown action conventions from binary correctness feedback. All four protocols use the same alphabet and turn schedule. The team knows the factor boundaries and the slot order. The main experiment gives a correctness bit per action and permits retries. Section 13 treats joint reward alone.

## Main results

A block of length b over V values needs exactly (V−1)V^(b−1) carefully chosen training states to identify independent permutation rows. Section 5 gives the exact distribution under uniform independent draws. With four attributes of size four, median identification takes 6 draws for slots, 32 for pairs and 801 for the full prefix tree. At eight draws the mean held-out joint accuracies were 96.27%, 39.53% and 7.25% over 256 runs.

The lower bounds apply to independent conventions. A public reversible shear achieves the same predictions as slots despite a wire rank correlation of 0.155. Capacity alone permits nonproduct optima. The sharp distortion gap applies to causal permutation maps. The interaction comparison is a separate distributed indexing game with a fresh database and a scheduled query followed by a reply.

## Reproduce

The recorded run used Python 3.14.8, the packages in [requirements.txt](requirements.txt) and Tectonic 0.17.0 with cached LaTeX resources. Use a Python environment with the pinned packages and run from the repository root. The build option needs Tectonic on PATH or its executable in the TECTONIC environment variable. Ensure the TeX bundle is cached before the offline build. Poppler utilities provide PDF checks.

```sh
sha256sum -c SHA256SUMS.txt
python scripts/verify_and_run.py --build
git diff --exit-code -- SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
```

The first command validates the distributed files. The script reruns the exhaustive checks and simulations, writes JSON and PDF figures, optionally rebuilds the paper, then regenerates the manifest. The Git comparison tests replay against the committed hashes. Omit the build flag to keep the distributed paper. The hash-only flag skips the experiment. Byte equality is intended for the same software, fonts and TeX bundle. No downloads, pretrained weights or external datasets are needed for replay.

## Reading the data

Every model has 21 checkpoints. Each row reports means and standard errors across independent runs. Counts are independent draws (n), unique combinations (distinct), and total trials including retries (episodes). Every held-out state receives equal weight within its run. Accuracy scores one random completion, bayes averages over unresolved actions, identified measures forced recovery, perfect measures realized universal success, and exact_cdf is the theoretical probability of forced recovery. The speaker Spearman statistic uses all unordered distinct state pairs with midranks. It is constant within each run. Quantiles are computed through 1,400 draws, beyond the 768 simulated draws.

The checks cover small causal maps and all training subsets against identity targets, flat dictionaries, coverage counts, edge penalties, binary indexing and ternary joint-reward calibration. Simulation is a tabular construction with architecturally enforced sharing. It does not test spontaneous discovery of the factors by gradient descent.
