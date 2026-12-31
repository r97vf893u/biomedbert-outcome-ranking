# Ranking Clinical Trial Outcomes in Publication Abstracts with a BiomedBERT Cross-Encoder

[![tests](https://github.com/r97vf893u/biomedbert-outcome-ranking/actions/workflows/tests.yml/badge.svg)](https://github.com/r97vf893u/biomedbert-outcome-ranking/actions/workflows/tests.yml)

A clinical trial registers its primary outcome in ClinicalTrials.gov, and the publication reports
that outcome in prose. This project fine-tunes a biomedical text encoder to find the sentences of an
abstract that report a registered outcome, and compares it with two baselines on identical
candidates. Matching the two statements is the first step in checking whether a trial reported what
it registered. The project only matches and does not judge whether the statements agree.

## Model and design

This project treats the task as a ranking problem, in which the system scores a pool of about 48
candidate sentences for every registered outcome and places those most likely to report it first.
The pool combines sentences from the linked abstract with result sentences from other trials. A good
ranking must therefore recognize both the correct trial and the sentences that report results.

The model is a cross-encoder built on BiomedBERT, a BERT model with about 110 million parameters
that was pretrained on biomedical literature. The registered outcome and one candidate sentence are
read together as a single input, which lets the model compare their wording directly. A
classification layer on top of the encoder converts the pair into one relevance score, and the
candidates are ordered by that score.

All encoder layers are fine-tuned with AdamW at a learning rate of $2 \times 10^{-5}$, a batch size
of 32, and a linear schedule with 10 percent warmup. The training runs for at most three epochs.

The two baselines place the results in context. BM25 measures how far word overlap goes, and MedCPT
shows what a biomedical ranking model achieves without training on this task.

## Data and labels

The cohort is drawn from interventional trials in ClinicalTrials.gov that cite a result publication.

| Stage | Count |
| --- | --- |
| Trials matching the registry query | 34,202 |
| Trials with a primary outcome | 33,153 |
| Trials citing one result publication | 17,647 |
| Trials whose publication is cited by no other trial in the query | 15,813 |
| Trials sampled at random | 10,000 |
| Primary outcomes of those trials | 18,105 |
| Outcomes with a candidate pool | 11,457 |

Labels come from the section headings of the publication, not from the manual annotation. A sentence
is positive when it belongs to the linked abstract and its section reports results. Sections with a
mixed or unclear heading, such as "Methods and Results" or "Recent Findings", are omitted because
their sentences cannot be labeled either way.

Each outcome is ranked against a pool of 48 to 51 sentences. The pool holds the sentences of the
linked abstract, except those in excluded sections or shorter than 25 characters, and result
sentences of other trials fill the remainder. Half of the outside sentences are requested from
trials in the same condition area. Many areas have few trials, and the share reached is 34 percent
in training and 21 percent in test.

## Method

- **Splits.** The trials are stratified by condition area and divided into training, validation, and
  test splits in a 70/15/15 ratio. All outcomes of a trial stay in one split, and candidates never
  cross a split boundary.


- **Input.** The outcome includes its registered description, and pairs are limited to 256 tokens,
  which truncates 1.4 percent of the fine-tuning pairs.


- **Training.** For each outcome, the fine-tuning set retains all positive sentences and samples at
  most eight negatives. The loss gives both classes equal weight. The same balanced loss on the full
  validation pools selects the checkpoint, and training stops after an epoch without improvement.


- **BM25 baseline.** The parameters are $k_1 = 1.5$ and $b = 0.75$ and they are not tuned. Also,
  term statistics come from the candidate sentences of the split being ranked.


- **Pretrained baseline.** MedCPT is a cross-encoder trained on PubMed search logs, and it is used
  without fine-tuning.


- **Scoring.** The three systems share one set of pools and one scoring implementation. Equal scores
  are ordered at random under a fixed seed, which prevents the sentence identifier from favoring any
  system.

## Results

The test split holds 1,743 registered outcomes from 996 trials, with 83,664 candidate sentences.

| Metric | BM25 | Pretrained encoder | Fine-tuned encoder | Ceiling |
| --- | --- | --- | --- | --- |
| Mean reciprocal rank | 0.424 | 0.496 | 0.839 | 1.000 |
| Success at 1 | 0.201 | 0.269 | 0.759 | 1.000 |
| Success at 5 | 0.733 | 0.798 | 0.941 | 1.000 |
| Success at 10 | 0.864 | 0.909 | 0.980 | 1.000 |
| Recall at 1 | 0.047 | 0.063 | 0.190 | 0.265 |
| Recall at 5 | 0.257 | 0.315 | 0.620 | 0.917 |
| Recall at 10 | 0.414 | 0.531 | 0.817 | 0.999 |

![Scores of the baselines and the fine-tuned model](results/figures/metric_comparison.png)

Success at $k$ is the share of outcomes with at least one reporting sentence in the top $k$. Recall
at $k$ is the share of the reporting sentences of an outcome found in the top $k$. Additionally, the
ceiling is the score of a perfect ranking, which falls below one for recall when an outcome has more
than $k$ reporting sentences.

**Significance.** Fine-tuning raises mean reciprocal rank by 0.343 over the pretrained encoder, with
a 95 percent interval of 0.313 to 0.372, and by 0.414 over BM25, with an interval of 0.385 to 0.440.
The intervals come from a paired bootstrap that resamples whole trials, and those of all nine
metrics exclude zero. Every metric attains an adjusted $p$ value of 0.0045, which is the lowest
value possible with 2,000 resamples and a Holm correction across nine metrics. The correction is
applied separately to each comparison. An exact McNemar test on one outcome per trial agrees. At
rank 1, only the fine-tuned model succeeds in 587 trials and only the pretrained encoder in 23.

![Difference from each baseline with its interval](results/figures/metric_delta.png)

**Large trials.** Every outcome counts once in the table, which gives more weight to trials with
many outcomes. When each trial counts once, mean reciprocal rank is 0.863 for the fine-tuned model,
0.487 for the pretrained encoder, and 0.416 for BM25.

**Errors.** The fine-tuned model misses at rank 1 for 420 outcomes, and in 388 of them it chose a
result sentence from another trial. Trials in the same condition area account for 205 of those 388
misses, although they supply only 21 percent of the outside candidates. The mean reciprocal rank is
0.894 when a pool holds none of these candidates and 0.801 when it holds part of the requested
share. However, both baselines fail in a different way. In 1,075 of 1,393 misses by BM25 and 1,008
of 1,274 by the pretrained encoder, the sentence came from the correct abstract but from outside its
results section.

**Training.** The validation loss was 0.364 after the first epoch and 0.431 after the second.
Training stopped there, and the first checkpoint was kept.

## Ablations

Each variant changes one setting and is trained under three seeds. All variants are validated and
scored on the standard pools. The table gives the mean over seeds, and the interval comes from the
bootstrap described above.

| Comparison | Metric | Reference | Variant | Difference | 95 percent interval |
| --- | --- | --- | --- | --- | --- |
| Biomedical against general encoder | Mean reciprocal rank | 0.833 | 0.762 | 0.071 | 0.057 to 0.085 |
| | Recall at 10 | 0.813 | 0.657 | 0.156 | 0.140 to 0.170 |
| Title with description against title only | Mean reciprocal rank | 0.833 | 0.809 | 0.024 | 0.012 to 0.036 |
| | Recall at 10 | 0.813 | 0.778 | 0.035 | 0.026 to 0.044 |
| Area matched against random negatives | Mean reciprocal rank | 0.833 | 0.830 | 0.003 | -0.007 to 0.013 |
| | Recall at 10 | 0.813 | 0.799 | 0.014 | 0.007 to 0.022 |

Biomedical pretraining matters most, and the registered description adds a smaller gain. Area
matched negatives have a small effect on recall at 5 and 10 and a negligible one on the other
metrics.

The reference scores 0.833 on average, and its seeds span 0.015. The headline model is the reference
under seed 13, which was fixed before training.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/config.py` | Settings and paths for every stage |
| `src/registry.py` | Registry download, trial filters, and sampling |
| `src/abstracts.py` | PubMed download and section labels |
| `src/transfer.py` | Network retries and interruption-safe file writes |
| `src/sentences.py` | Sentence splitting |
| `src/splits.py` | Training, validation, and test assignment |
| `src/pairs.py` | Candidate pools and labels |
| `src/encoder.py` | Batching, device selection, and encoder scores |
| `src/train.py` | Fine-tuning and checkpoints |
| `src/lexical.py` | BM25 scores |
| `src/ranking.py` | Ranked candidates for every system |
| `evaluation/` | Metrics, significance tests, and the report |
| `ablations/studies.py` | Controlled comparisons |
| `api/main.py` | Web service |
| `EDA/eda.ipynb` | Description of the labeled set |
| `tests/` | Unit tests |
| `.github/workflows/tests.yml` | Automated test run |
| `results/metrics/` | Tables, rankings, and the report |
| `results/ablations/` | Ablation tables |

## Running the pipeline

The pinned versions are used with Python 3.14. The reported results were produced with `torch` 2.12.0
and `transformers` 5.13.0.

```
pip install -r requirements.txt
make data
make eda
make train
make rank
make score
make report
make ablations
```

On an Apple M4 with 128 GB of memory, training took about 70 minutes, and the ablations require
about 14 hours and 20 GB of disk space. The code also supports NVIDIA GPUs and falls back to the
processor when neither type of GPU is available. A device with less memory may need a smaller batch
size, which is set in `src/config.py`.

PubMed asks automated clients for a contact address, which is read from `NCBI_EMAIL`. An optional
key in `NCBI_API_KEY` shortens the pause between requests.

Downloads are cached in `results/cache`, and an interrupted download continues from the last
complete file. Training also saves its state after every epoch and resumes when the settings and the
rows are unchanged. The saved state does not track the code. After a change to the training code,
`results/checkpoints` and `results/ablations` must be deleted before the next run. The registry and
PubMed change over time, and a new download can produce a different cohort.

The report is written to `results/metrics/report_test.md`. The ranking, scoring, and report stages
use the test split by default, and the validation split can be selected with
`make rank score report SPLIT=validation`.

## Service

The service ranks the sentences of one abstract against one outcome. The image includes the trained
checkpoint and must be built after training.

```
make image
docker run --rm -p 8000:8000 outcome-alignment
```

```
curl http://localhost:8000/align -H 'Content-Type: application/json' -d '{
  "outcome": "Change in systolic blood pressure at 12 weeks",
  "abstract": "We enrolled 200 patients. Systolic blood pressure fell by 11 mm Hg.",
  "top_k": 1
}'
```

The response gives the rank, score, text, and character positions of every returned sentence. The
score determines the order of the sentences and is not a probability. As in training, sentences
shorter than 25 characters are skipped. The command `make api` starts the service without Docker.

## Tests

The command `make test` runs without network access or a trained checkpoint. The suite covers the
registry filters, section labels, sentence splitting, splits, candidate pools, BM25, ranking,
metrics, significance tests, the report, ablation variants, out-of-memory recovery, interrupted
training, and request validation. GitHub Actions runs it on every push to `main` and on every pull
request.

## Limitations

- **Labels are indirect.** A positive sentence reports a result of the correct trial, which may
  belong to a different outcome of that trial. Sentences in the conclusions count as negatives even
  when they restate the result.


- **Registry links are taken as given.** The code does not check that a cited publication reports
  the trial, and some cited publications are review articles.


- **The cohort is selective.** Trials that cite several result publications are excluded, as are
  abstracts without a labeled results section. The scores may not hold for those trials.


- **The pools are constructed.** Performance is measured on about 48 candidates per outcome, not on
  a search across all publications. The share of candidates from the same condition area is below
  the requested half, and the model scores lower on pools that hold any of them.


- **Only abstracts are used.** Full-text access to many publications is restricted by paywalls.
  However, abstracts are freely available through PubMed. Therefore, the analysis is limited to
  abstracts, and outcomes reported only in the full text fall outside its scope.


- **Section headings are unseen in training.** An abstract pasted into the service with headings in
  its text differs from the training sentences, and the effect on the scores was not measured.


- **Some sentences repeat across trials.** In the test split, 22 of 4,733 positive sentences also
  appear word for word among the training positives.

## Future work

- **Outcome-specific labels.** Manual annotation of a sample would show whether the model finds the
  sentence for one particular outcome or only the results of the correct trial.


- **Full text.** Open-access articles in PubMed Central would extend the search to outcomes that the
  abstract leaves out.


- **Larger candidate sets.** Ranking against every sentence in a split, with more trials from the
  same condition area, would bring the evaluation closer to practical use.

## References

- Devlin, J., Chang, M., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional
  Transformers for Language Understanding. *Proceedings of NAACL-HLT 2019*, 4171-4186.
  https://doi.org/10.18653/v1/N19-1423


- Gu, Y., Tinn, R., Cheng, H., et al. (2021). Domain-Specific Language Model Pretraining for
  Biomedical Natural Language Processing. *ACM Transactions on Computing for Healthcare*, 3(1),
  Article 2. https://doi.org/10.1145/3458754


- Jin, Q., Kim, W., Chen, Q., et al. (2023). MedCPT: Contrastive Pre-trained Transformers with
  Large-scale PubMed Search Logs for Zero-shot Biomedical Information Retrieval. *Bioinformatics*,
  39(10). https://arxiv.org/abs/2307.00589


- Robertson, S., and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
  *Foundations and Trends in Information Retrieval*, 3(4), 333-389.
  https://doi.org/10.1561/1500000019

## License

The code is available under the [MIT License](LICENSE). Content from ClinicalTrials.gov and PubMed
remains subject to the terms of those sources.
