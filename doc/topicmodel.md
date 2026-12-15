# Topic modeling

`fuel::topicmodel` implements LDA algorithms over `TopicCorpus`. A corpus can
be constructed from document token ID lists or CSR rows containing word IDs
and integer frequencies. The algorithms retain separate implementations for
collapsed Gibbs, uncollapsed Gibbs, CVB, CVB0, mean-field variational Bayes,
and online variational Bayes.

`CollapsedGibbs` samples assignments using count-based conditional
probabilities with the Dirichlet parameters integrated out. `Gibbs` samples
explicit document-topic and topic-word Dirichlet distributions (`theta` and
`phi`) and then samples assignments conditional on those distributions. Both
target the same LDA posterior over assignments, so their benchmark clustering
scores can be similar. The shared Python result reports comparable expected
document-topic and topic-word counts; the Rust `GibbsResult` also exposes its
sampled `theta` and `phi`.

## Gibbs sampling

`CollapsedGibbs::new(topics, iterations, seed)` and `Gibbs::new(...)` use exact
cumulative categorical sampling by default. Both expose `fit_with_sampler` for
a reusable `TopicSampler` strategy; the example uses the collapsed variant:

```rust,ignore
use fuel::topicmodel::{CollapsedGibbs, MetropolisHastingsSampler, TopicCorpus};

let corpus = TopicCorpus::from_documents(&documents, vocabulary_size)?;
let mut model = CollapsedGibbs::new(50, 2_000, 42);
model.burn_in = 1_000;
model.sampling_interval = 5;
let result = model.fit_with_sampler(
    &corpus,
    &mut MetropolisHastingsSampler::new(4),
)?;
```

Both Gibbs implementations support burn-in and sampling intervals. The
default burn-in is half of the configured sweeps. The default sampling
interval is one sweep. `document_topic`, `topic_word`, `topic_totals`, and
`assignments` describe the final chain state. `mean_document_topic`,
`mean_topic_word`, and `mean_topic_totals` are averages over retained states;
`samples` reports how many states contributed. Burn-in may equal, but not
exceed, the sweep count. Sampling intervals must be positive.

The built-in sampler strategies are:

* `CategoricalSampler` draws an exact categorical sample by scanning the
  supplied weights.
* `WalkerAliasSampler` uses Walker's alias table after preparing weights. It
  has O(K) preparation and O(1) draws, so it is most useful when drawing many
  times from unchanged weights. Standard Gibbs conditionals usually change
  after each token update.
* `MetropolisHastingsSampler` performs the configured number of transitions
  with a symmetric uniform topic proposal. A transition is not an independent
  exact draw, but the chain has the requested conditional as its stationary
  distribution.

`TopicSampler` has separate `prepare` and `sample` operations and is generic
over the RNG, so additional dense-weight strategies can be supplied without
changing the Gibbs count updates. The current interface receives dense topic
weights and is not the path used by WarpLDA.

`WarpLDA` performs alternating word/document MH proposal phases with delayed
global topic counts, and samples count-proportional proposals by selecting a
token posting. Independent word and document rows are processed in parallel
with Rayon while each phase uses the same delayed global topic-count snapshot.
Its `mh_steps` defaults to one. This does not include WarpLDA's cache-specialized
CSR/CSC layout, so no paper-level throughput claim applies to this implementation.

`SparseLDA` samples the collapsed Gibbs conditional by decomposing it into
three exact buckets: smoothing, active document-topic counts, and active
word-topic counts. A Fenwick tree samples the smoothing bucket while sparse
active-topic lists handle the other two. This avoids scanning all topics for
the document and word buckets. The implementation uses dense count/result
matrices, so its memory use is still proportional to documents times topics
and topics times vocabulary.

`FastLDA` uses a Holder upper bound on the collapsed conditional's remaining
normalization mass and refines the bound as topics are evaluated. It draws
with exact rejection against those residual bounds and favors topics already
common in the document. It maintains document-topic order and Holder vector
norms incrementally as assignments change, so each draw can stop after
examining only a prefix of topics. At very small topic counts, this machinery
can cost more than scanning the full conditional. See [Fast Collapsed Gibbs Sampling for
LDA](https://datalab.ics.uci.edu/papers/fastLDA_2008.pdf).

`FPlusLDA` samples the dense smoothing mass with a shared Fenwick tree and
the active document-topic mass by scanning the document's active topics. It
visits tokens word by word, updating only the affected tree leaves and
preserving exact collapsed Gibbs sampling. See the [F+LDA
decomposition](https://www.cs.utexas.edu/~inderjit/Talks/nomad_nips14.pdf).

`AliasLDA` uses the sparse document-topic contribution and a cached alias
proposal for the smoothed word-topic contribution. Metropolis-Hastings
acceptance corrects proposals against the current collapsed conditional.
`proposal_refresh_interval` controls how often the word proposal tables are
rebuilt, and `mh_steps` defaults to two. This follows the stale-proposal
strategy described in [Reducing the Sampling Complexity of Topic Models](https://www.sravi.org/pubs/fastlda-kdd2014.pdf).

`LightLDA` alternates document-topic and word-topic Metropolis-Hastings
proposals. Both proposal draws use token postings and uniform prior mass, and
the corresponding acceptance ratios target the collapsed Gibbs conditional.
`mh_steps` defaults to two, so each token receives one document proposal and
one word proposal per sweep. The proposal design follows
[LightLDA](https://www.cs.cmu.edu/~jinlianw/papers/www15_lightlda.pdf).

`ADLDA` partitions documents into local shards processed in parallel with
Rayon. At each sweep, each shard samples against a copy of the preceding
global word-topic counts; shard count deltas are then reduced to produce the
next global counts. This is intentionally an approximate parallelization of
collapsed Gibbs sampling, as described in [Newman et al.](https://jmlr.csail.mit.edu/papers/volume10/newman09a/newman09a.pdf).
Set `workers` to control the number of shards; zero uses the active Rayon pool
size. AD-LDA is distinct from parallelizing independent rows in WarpLDA.

## Variational inference

`Cvb` is collapsed variational Bayes with a Gaussian variance correction;
`Cvb0` uses the zero-order collapsed update. `MeanFieldVariationalBayes`
retains the factorized Dirichlet and topic-assignment approximation. Its
`digamma` field accepts `DigammaApproximation::Fast` (the default) or
`DigammaApproximation::Accurate` for comparison. The shared fast approximation
uses the recurrence and asymptotic expansion from Bernardo's Algorithm AS 103.
`OnlineVb` uses the same implementation and also defaults to `Fast`. In Python,
`TopicModelParams.fast_digamma=None` keeps each algorithm's default, while
`True` or `False` selects the same approximation for both.
`OnlineVb` performs minibatch local inference and stochastic global updates.
Within each minibatch, its independent document-local inference now runs in
parallel with Rayon. The shared topic-word parameters are only updated after
all documents in that minibatch finish. Local inference allows up to 50
iterations by default and stops early when the mean absolute change in the
document Dirichlet parameters falls below `local_tolerance` (default `1e-3`).
It initializes local document and global topic-word parameters from
`Gamma(100, 0.01)`. Its
`batch_size`, `local_iterations`, `local_tolerance`, `tau0`, and `kappa` fields
control the stochastic optimization. `iterations` counts full passes over the
corpus, so it is not directly comparable to a batch algorithm's iteration
count: Online VB performs one global update for each minibatch in every pass.
Topic-word decay is maintained lazily and minibatch updates touch only observed
terms, avoiding a dense vocabulary scan per update.

CVB and CVB0 currently update expected document-topic, topic-word, and total
counts after each document-word entry. Later entries consume those updated
counts, so parallel batches would use stale values and define a different
coordinate-update schedule. A synchronous or block-update version can be
added as a separate variant with its own convergence checks.

`Scvb0` implements stochastic collapsed variational Bayes zero. It keeps
stochastic document-topic statistics and updates global topic-word counts from
document minibatches, without storing responsibilities for every corpus
token. It uses seeded random initial responsibilities to break topic symmetry.
Its `batch_size`, `burn_in`, `tau0`, and `kappa` fields control the minibatch
and Robbins-Monro updates. The method follows [Stochastic Collapsed
Variational Bayesian Inference](https://citeseerx.ist.psu.edu/document?doi=0b47da795210e49c1c1fc04c6db27eeb4539569e&repid=rep1&type=pdf) and is
distinct from batch `Cvb0` and uncollapsed `OnlineVb`.

`Plsi` fits probabilistic latent semantic indexing with maximum-likelihood EM.
It returns normalized document-topic and topic-word probabilities and the
final E-step likelihood. Unlike LDA, pLSI has no Dirichlet priors and estimates
a separate topic mixture for each training document.

`Lsi` computes classic latent semantic indexing with randomized truncated SVD
of the sparse document-term matrix. Its default weighting is smoothed TF-IDF;
`LsiWeighting::Raw` uses counts directly. `document_embeddings` contains the
left singular vectors scaled by singular values, and `term_components`
contains the right singular vectors. `power_iterations` and `oversampling`
control the randomized range finder. The Python wrapper exposes CSR input as
`lsi_csr` because document-term input is naturally sparse.

The Python wrapper exposes collapsed Gibbs, uncollapsed Gibbs, SparseLDA,
FastLDA, F+LDA, AliasLDA, LightLDA, WarpLDA, AD-LDA, CVB, CVB0, SCVB0,
mean-field VB, online VB, and pLSI
on both integer NumPy document arrays and SciPy CSR count matrices. LSI uses
SciPy CSR input. Each
algorithm has a list input function (for example, `alias_lda`) and a CSR
function (for example, `alias_lda_csr`). `TopicModelParams` configures sampler
burn-in and interval, online minibatch settings, and the fast digamma option.
Its `workers` field controls AD-LDA's shard count (zero uses the Rayon pool
size), and `proposal_refresh_interval` configures AliasLDA's cached word
proposals. Its `sampler` option
selects `categorical` (default), `walker`, or `metropolis_hastings`; `mh_steps`
sets the number of MH transitions per token update.
