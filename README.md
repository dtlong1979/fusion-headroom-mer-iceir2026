# fusion-headroom-mer-iceir2026

Code for the ICEIR 2026 paper *How Much Is Fusion Worth? Headroom and Baselines in
Multimodal Emotion Recognition*. It reproduces every measurement the paper made itself.

Install `requirements.txt`, then run everything from this directory with `PYTHONPATH=src`.

## Features

The corpora are not redistributed here. This pulls the released MOSI and MOSEI feature
files and checks their MD5 against the files the results were run on:

    python scripts/fetch_features.py data-features

MELD is re-extracted from its own public media with encoders that are never fine-tuned:

    python scripts/extract_meld_frozen.py --blocks text,audio --annotations <meld>/annotations --media <meld>/media --out data-features/meld_frozen.pkl

## The two diagnostics

`experiments/headroom.py` reads `docs/headroom-data.json`, which holds the unimodal and
fused scores taken from each source paper, and prints the headroom of all ten matched
comparisons:

    python experiments/headroom.py

`experiments/theory_check.py` verifies Proposition 1 against the closed forms and runs the
garbling experiment the collapse figure is drawn from. It needs no data and no arguments:

    python experiments/theory_check.py

## First-hand measurements

Twenty seeds everywhere, which is what the paper reports.

    python experiments/mosi_mosei_headroom.py --mosi-root data-features --mosei-file data-features/unimodal_mosei_3way.pickle --seeds 20
    python experiments/mosi_mosei_midfusion.py --mosi-root data-features --mosei-file data-features/unimodal_mosei_3way.pickle --seeds 20
    python experiments/meld_headroom.py --features data-features/meld_frozen.pkl --seeds 20

Gated and cross-modal attention fusion run one corpus at a time, then `report` collects
them. Both share the encoders and the schedule of mid fusion and take no tuning:

    python experiments/fusion_attention_gated.py run --corpus MOSI --data data-features --seeds 20 --out results/fusion_attn_gated_mosi.json
    python experiments/fusion_attention_gated.py report

`report` writes the file in `results/`: for every corpus and metric, the headroom of each
of the five fusion styles with its bootstrap interval, permutation p and effect size, and
which style the held-out data select. `experiments/mosi_mosei_report.py` prints the same
selection for the three simpler styles alone.

## The case study

Ten seeds for weighted and macro F1, five for kappa and MCC:

    python experiments/run_synth.py --seeds 5 --tag main
    python experiments/run_synth.py --seeds 5 --seed-start 5 --tag main2
    python experiments/synth_kappa_report.py

The first two build the synthetic benchmark and train the missing-modality framework
against its comparators; the third prints the margins.

`src/uacmd/` holds that framework: the encoders, the evidential heads, the vacuity gate,
the losses, and the training loop. `experiments/paired_stats.py` is the bootstrap
interval, the sign-flip permutation test and Cohen's d_z used throughout.
