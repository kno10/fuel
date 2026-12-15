use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::topicmodel::TopicCorpus;
use crate::topicmodel::util::digamma_fast;

/// Mean-field variational inference for LDA using expected log Dirichlet
/// parameters, retaining the latent topic and Dirichlet variables in the
/// factorized variational posterior.
#[derive(Clone, Debug)]
pub struct MeanFieldVariationalBayes {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub digamma: DigammaApproximation,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct MeanFieldVariationalBayesResult {
    pub document_topic: Vec<Vec<f64>>,
    pub topic_word: Vec<Vec<f64>>,
    pub topic_totals: Vec<f64>,
    /// Per unique document-word pair posterior topic probabilities.
    pub assignments: Vec<Vec<Vec<f64>>>,
}

/// Digamma approximation for positive arguments, using recurrence followed
/// by an asymptotic expansion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DigammaApproximation {
    /// Recurrence and a high-order asymptotic expansion.
    Accurate,
    /// Fast recurrence and asymptotic approximation.
    #[default]
    Fast,
}

fn digamma_accurate(mut x: f64) -> f64 {
    let mut result = 0.0;
    while x < 8.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result + x.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2
                    * (1.0 / 120.0
                        - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 * (1.0 / 132.0)))))
}

impl DigammaApproximation {
    pub(crate) fn evaluate(self, x: f64) -> f64 {
        if self == Self::Accurate {
            return digamma_accurate(x);
        }
        digamma_fast(x)
    }
}

impl MeanFieldVariationalBayes {
    pub fn new(topics: usize, iterations: usize) -> Self {
        Self {
            topics,
            alpha: 0.1,
            beta: 0.01,
            iterations,
            digamma: DigammaApproximation::Fast,
            seed: 0,
        }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<MeanFieldVariationalBayesResult, String> {
        let (k, v, d) = (self.topics, corpus.vocabulary_size(), corpus.len());
        if k == 0
            || !self.alpha.is_finite()
            || !self.beta.is_finite()
            || self.alpha <= 0.0
            || self.beta <= 0.0
        {
            return Err("topics, alpha, and beta must be positive".into());
        }
        let mut ndk = vec![vec![0.0; k]; d];
        let mut nkw = vec![vec![0.0; v]; k];
        let mut nk = vec![0.0; k];
        let mut rng = Pcg32::seed_from_u64(self.seed);
        let mut phi: Vec<Vec<Vec<f64>>> = Vec::with_capacity(d);
        for (di, doc) in corpus.documents().iter().enumerate() {
            let mut row = Vec::with_capacity(doc.len());
            for &(word, count) in doc {
                let mut probs: Vec<f64> = (0..k).map(|_| rng.random::<f64>()).collect();
                let sum: f64 = probs.iter().sum();
                probs.iter_mut().for_each(|x| *x /= sum);
                for topic in 0..k {
                    let mass = count as f64 * probs[topic];
                    ndk[di][topic] += mass;
                    nkw[topic][word] += mass;
                    nk[topic] += mass;
                }
                row.push(probs);
            }
            phi.push(row);
        }
        for _ in 0..self.iterations {
            for (di, doc) in corpus.documents().iter().enumerate() {
                for (wi, &(word, count)) in doc.iter().enumerate() {
                    let old = phi[di][wi].clone();
                    let doc_total = ndk[di].iter().sum::<f64>() - count as f64;
                    let mut log_weights = vec![0.0; k];
                    let mut max_log = f64::NEG_INFINITY;
                    for topic in 0..k {
                        let excluded = count as f64 * old[topic];
                        let log_weight = self
                            .digamma
                            .evaluate(ndk[di][topic] - excluded + self.alpha)
                            - self.digamma.evaluate(doc_total + self.alpha * k as f64)
                            + self.digamma.evaluate(nkw[topic][word] - excluded + self.beta)
                            - self.digamma.evaluate(nk[topic] - excluded + self.beta * v as f64);
                        log_weights[topic] = log_weight;
                        max_log = max_log.max(log_weight);
                    }
                    let mut normalizer = 0.0;
                    for weight in &mut log_weights {
                        *weight = (*weight - max_log).exp();
                        normalizer += *weight;
                    }
                    for topic in 0..k {
                        let probability = log_weights[topic] / normalizer;
                        let delta = count as f64 * (probability - old[topic]);
                        ndk[di][topic] += delta;
                        nkw[topic][word] += delta;
                        nk[topic] += delta;
                        phi[di][wi][topic] = probability;
                    }
                }
            }
        }
        Ok(MeanFieldVariationalBayesResult {
            document_topic: ndk,
            topic_word: nkw,
            topic_totals: nk,
            assignments: phi,
        })
    }
}
