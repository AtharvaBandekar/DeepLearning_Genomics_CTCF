# Predicting CTCF binding sites from DNA sequence with a CNN

A 1D convolutional neural network (PyTorch) that classifies 200 bp human DNA sequences as CTCF-bound or not. It is trained on ENCODE ChIP-seq peaks from GM12878 cells (hg38), and the first-layer filters are converted into sequence logos to see what the model learned.

## Results

Held-out test set:

| Metric | Value |
|---|---|
| Accuracy | 0.9119 |
| Precision | 0.9124 |
| Recall | 0.9111 |
| F1 | 0.9117 |
| ROC AUC | 0.9680 |

![ROC curve](results/roc_curve.png)

Example of a learned first-layer filter, shown as a sequence logo:

![Learned motif 1](results/motifs/motif_1.png)

## How much to trust these numbers

- **The negatives are easy.** Negative examples are random 200 bp genomic windows that do not overlap a CTCF peak. They are not matched to the positives for GC content, repeats or chromatin accessibility, so the model may be separating "peak-like region" from "random region" as much as "CTCF site" from "non-CTCF site". The scores above are probably optimistic.
- **[FILL IN: how the train/validation/test split was made.]** If windows were split at random, overlapping or neighboring windows can sit on both sides of the split. A chromosome-held-out split (for example, test on chr8 only) is the stricter check and has not been run.
- **No baseline.** I did not compare against a simple model such as a CTCF position weight matrix or logistic regression on k-mer counts, so I cannot say how much the CNN adds.
- **Motifs are judged by eye.** Several filters look like the known CTCF consensus, but I have not matched them against a motif database (for example, JASPAR with TOMTOM).
- One cell line, one training run, no replicates.

## Data

| File | Source | Used for |
|---|---|---|
| `ENCFF356LIU.bed` | ENCODE, CTCF ChIP-seq narrow peaks, GM12878, hg38 | Positive examples |
| `hg38.fa` (about 3.1 GB) | UCSC Genome Browser | Sequence extraction |
| `hg38.chrom.sizes` | UCSC Genome Browser | Sampling negatives |

`hg38.fa` is too large for GitHub, so download it yourself and place it in `data/raw/`. `negative_sequences.fasta` is also not stored here; the steps below regenerate it.

## Method

1. **Positives.** Extract a 200 bp window centered on each CTCF peak with `bedtools getfasta`.
2. **Negatives.** Sample 1 million random 200 bp regions with `bedtools random`, drop any that overlap a CTCF peak with `bedtools intersect -v`, and extract their sequences.
3. **Encoding.** One-hot encode A, C, G, T. The `DNADataset` class in `scripts/data_preparation.py` handles encoding, padding or truncation to 200 bp, and balancing positives against negatives. [FILL IN: number of positives, number of negatives kept after balancing, and the train/validation/test sizes.]
4. **Model.** `DNAClassifier` in `scripts/model_training.py`: 1D convolutional layers, ReLU, max pooling, dropout, then fully connected layers with a sigmoid output. [FILL IN: number of conv layers, number of filters in layer 1, filter width.]
5. **Training.** Binary cross-entropy loss, Adam optimizer, [FILL IN: epochs and learning rate], run on Apple's MPS GPU backend. The best weights are saved to `data/models/dna_classifier_ctcf.pth`.
6. **Evaluation.** Accuracy, precision, recall, F1 and ROC AUC on the held-out test set. The ROC plot goes to `results/roc_curve.png`.
7. **Interpretation.** Take the first-layer convolution weights, convert them to position frequency matrices, and draw logos with `logomaker` (saved in `results/motifs/`).

## How to run

```bash
conda env create -f environment.yml        # [FILL IN: or the file you actually use]
conda activate [FILL IN: env name]

# put hg38.fa in data/raw/, then:
samtools faidx data/raw/hg38.fa
[FILL IN: commands or script that run the bedtools steps]
python scripts/data_preparation.py
python scripts/model_training.py
[FILL IN: evaluation and motif scripts or notebooks]
```

## Possible next steps

- Hold out whole chromosomes for testing.
- Use GC-matched negatives, or unbound sites that contain a CTCF-like motif.
- Add a PWM or k-mer logistic regression baseline.
- Test the GM12878 model on CTCF peaks from another cell line.
- Match the learned filters to JASPAR motifs quantitatively.

## About the AI assistance

I am new to computational biology. I used Google Gemini for conceptual guidance and some code snippets, and to help draft the first version of this README. I ran the code, debugged it and made the analysis choices myself.

## Contact

Atharva Bandekar, [LinkedIn](https://www.linkedin.com/in/atharva-bandekar/)
