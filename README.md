# Predicting CTCF binding sites from DNA sequence with a CNN

A small 1D convolutional neural network (PyTorch) that classifies 200 bp human DNA sequences as CTCF-bound or not. It is trained on ENCODE ChIP-seq peaks from GM12878 cells (hg38), and the 128 first-layer filters are turned into sequence logos to see what the model learned.

## Results

Held-out test set (about 8,200 sequences, half positive and half negative):

| Metric | Value |
|---|---|
| Accuracy | 0.9119 |
| Precision | 0.9124 |
| Recall | 0.9111 |
| F1 | 0.9117 |
| ROC AUC | 0.9680 |

![ROC curve](results/roc_curve.png)

One of the 128 first-layer filters, drawn as a sequence logo (filter 1, chosen because it is first, not because it matches CTCF best):

![Filter 1 motif](results/motifs/motif_1.png)

All 128 logos are in `results/motifs/`.

## How much to trust these numbers

- **The negatives are easy.** Negatives are random 200 bp windows that do not overlap a CTCF peak. They are not matched to the positives for GC content, repeats or chromatin accessibility, so the model may be separating "peak-like region" from "random region" as much as "CTCF site" from "non-CTCF site". The scores above are probably optimistic.
- **The split is random, not by chromosome.** The balanced set of 81,898 windows is split 80/10/10 at random (65,518 train, 8,189 validation, 8,191 test). Neighboring windows can land on both sides of the split, and a chromosome-held-out test is the stricter check. It has not been run.
- **No fixed random seed.** Balancing and splitting use `torch.randperm` and `random_split` without a seed, so a rerun gives slightly different numbers.
- **Some negatives come from unplaced or alternate contigs.** About 3.8% of the random windows (37,812 of 1,000,000, before filtering) are on `chrUn_*` and other non-primary contigs, whose sequence can differ from the main chromosomes. Eight positive windows are on such contigs.
- **No baseline.** I did not compare against a simple model such as a CTCF position weight matrix or logistic regression on k-mer counts, so I cannot say how much the CNN adds.
- **Motifs are judged by eye.** The logos are not true position frequency matrices (see Method, step 7), and I have not matched them against a motif database such as JASPAR with TOMTOM.
- One cell line, one training run, no replicates.

## Data

| File | Source | Used for |
|---|---|---|
| `data/raw/ENCFF356LIU.bed` | ENCODE, CTCF ChIP-seq narrow peaks, GM12878, hg38 (40,949 peaks) | Positive examples |
| `data/raw/hg38.chrom.sizes` | UCSC Genome Browser | Sampling negatives |
| `data/raw/random_regions.bed` | 1,000,000 random 200 bp windows from `bedtools random` | Negative candidates |
| `hg38.fa` (about 3.1 GB) | UCSC Genome Browser | Sequence extraction |

`hg38.fa` is too large for GitHub. Download it from UCSC and place it in `data/raw/`. The sequence FASTA files are not stored in the repo either, so the steps below create them.

## Method

1. **Positives.** Take the summit of each of the 40,949 ENCODE peaks and cut a 200 bp window centered on it (`data/processed/CTCF_peaks_200bp.bed`).
2. **Negatives.** Remove every random window that overlaps a positive window. This leaves 994,956 of the 1,000,000 (`data/processed/non_ctcf_random_regions.bed`).
3. **Sequences.** Extract the DNA for both sets with `bedtools getfasta`.
4. **Balancing and split.** `get_dataloaders` in `scripts/data_preparation.py` one-hot encodes each sequence (A, C, G, T, with N as all zeros), keeps 40,949 sequences from each class, and splits the 81,898 into train, validation and test.
5. **Model.** `DNAClassifier` in `scripts/model_training.py` has a single convolutional layer: Conv1d with 128 filters of width 10, ReLU, max pooling (width 3), dropout 0.25, then two fully connected layers (64 units, then 1) with a sigmoid output.
6. **Training.** Binary cross-entropy loss, Adam optimizer, learning rate 0.001, batch size 64, 10 epochs, on Apple's MPS GPU backend (CPU if unavailable). The weights from the epoch with the lowest validation loss are saved to `data/models/dna_classifier_ctcf.pth` and used for the test set.
7. **Interpretation.** `scripts/model_interpretation.py` takes the 128 first-layer filters, sets negative weights to zero, scales each position to sum to 1, and draws a logo with `logomaker`. This shows which bases push a filter up. It is a quick readout of the weights, not a frequency matrix built from sequences that activate the filter.

## How to run

There is no environment file. The code was developed with Python 3.8. Install `bedtools` and `samtools` (for example with conda), and the Python packages in `requirements.txt`.

```bash
# 1. Put hg38.fa in data/raw/, then index it
samtools faidx data/raw/hg38.fa

# 2. 200 bp windows centered on each peak summit (narrowPeak column 10 is the summit offset)
awk 'BEGIN{OFS="\t"}{c=$2+$10; print $1,c-100,c+100,"peak_"NR}' \
  data/raw/ENCFF356LIU.bed > data/processed/CTCF_peaks_200bp.bed

# 3. Drop random windows that overlap a peak window
bedtools intersect -v -a data/raw/random_regions.bed \
  -b data/processed/CTCF_peaks_200bp.bed > data/processed/non_ctcf_random_regions.bed

# 4. Extract sequences (tab-separated id and sequence, which is what the loader reads)
bedtools getfasta -fi data/raw/hg38.fa -bed data/processed/CTCF_peaks_200bp.bed \
  -tab > data/processed/positive_sequences.fasta
bedtools getfasta -fi data/raw/hg38.fa -bed data/processed/non_ctcf_random_regions.bed \
  -tab > data/processed/negative_sequences.fasta

# 5. Train and evaluate (also writes results/roc_curve.png), then draw the motif logos
python scripts/model_training.py
python scripts/model_interpretation.py
```

`random_regions.bed` is included so you do not need to resample. Sampling it again with `bedtools random -l 200 -n 1000000 -g data/raw/hg38.chrom.sizes` gives a different set unless you add `-seed`.

## Possible next steps

- Hold out whole chromosomes for testing, and fix the random seeds.
- Use GC-matched negatives, or unbound sites that contain a CTCF-like motif, and drop unplaced contigs.
- Add a PWM or k-mer logistic regression baseline.
- Test the GM12878 model on CTCF peaks from another cell line.
- Match the learned filters to JASPAR motifs quantitatively.

## About the AI assistance

I am new to computational biology. I used Google Gemini for conceptual guidance and some code snippets, and to help draft the first version of this README. I ran the code, debugged it and made the analysis choices myself.

## Contact

Atharva Bandekar, [LinkedIn](https://www.linkedin.com/in/atharva-bandekar/)
