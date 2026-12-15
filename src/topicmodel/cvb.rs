use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::topicmodel::TopicCorpus;

/// Collapsed variational Bayes for LDA with the Gaussian variance correction.
#[derive(Clone, Debug)]
pub struct Cvb {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct CvbResult {
    pub document_topic: Vec<Vec<f64>>,
    pub topic_word: Vec<Vec<f64>>,
    pub topic_totals: Vec<f64>,
    /// Per unique document-word pair posterior topic probabilities.
    pub assignments: Vec<Vec<Vec<f64>>>,
}

impl Cvb {
    pub fn new(topics: usize, iterations: usize, seed: u64) -> Self {
        Self { topics, alpha: 0.1, beta: 0.01, iterations, seed }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<CvbResult, String> {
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
        let mut ndk_var = vec![vec![0.0; k]; d];
        let mut nkw = vec![vec![0.0; v]; k];
        let mut nkw_var = vec![vec![0.0; v]; k];
        let mut nk = vec![0.0; k];
        let mut nk_var = vec![0.0; k];
        let mut rng = Pcg32::seed_from_u64(self.seed);
        let mut phi: Vec<Vec<Vec<f64>>> = Vec::with_capacity(d);
        for (di, doc) in corpus.documents().iter().enumerate() {
            let mut row = Vec::with_capacity(doc.len());
            for &(word, count) in doc {
                let mut probs: Vec<f64> = (0..k).map(|_| rng.random::<f64>()).collect();
                let sum: f64 = probs.iter().sum();
                probs.iter_mut().for_each(|x| *x /= sum);
                for topic in 0..k {
                    let p = probs[topic];
                    let mass = count as f64 * p;
                    let variance = count as f64 * p * (1.0 - p);
                    ndk[di][topic] += mass;
                    ndk_var[di][topic] += variance;
                    nkw[topic][word] += mass;
                    nkw_var[topic][word] += variance;
                    nk[topic] += mass;
                    nk_var[topic] += variance;
                }
                row.push(probs);
            }
            phi.push(row);
        }
        for _ in 0..self.iterations {
            for (di, doc) in corpus.documents().iter().enumerate() {
                for (wi, &(word, count)) in doc.iter().enumerate() {
                    let old = phi[di][wi].clone();
                    let mut weights = vec![0.0; k];
                    let mut normalizer = 0.0;
                    for topic in 0..k {
                        // Remove one token's Bernoulli mean and variance, as in CVB.
                        let doc_mean = (ndk[di][topic] - old[topic]).max(0.0);
                        let doc_var =
                            (ndk_var[di][topic] - old[topic] * (1.0 - old[topic])).max(0.0);
                        let word_mean = (nkw[topic][word] - old[topic]).max(0.0);
                        let word_var =
                            (nkw_var[topic][word] - old[topic] * (1.0 - old[topic])).max(0.0);
                        let topic_mean = (nk[topic] - old[topic]).max(0.0);
                        let topic_var = (nk_var[topic] - old[topic] * (1.0 - old[topic])).max(0.0);
                        let a = self.alpha + doc_mean;
                        let b = self.beta + word_mean;
                        let c = self.beta * v as f64 + topic_mean;
                        let log_correction = -doc_var / (2.0 * a * a) - word_var / (2.0 * b * b)
                            + topic_var / (2.0 * c * c);
                        weights[topic] = a * b / c * log_correction.exp();
                        normalizer += weights[topic];
                    }
                    if normalizer <= 0.0 || !normalizer.is_finite() {
                        return Err("CVB update produced invalid topic weights".into());
                    }
                    for topic in 0..k {
                        let probability = weights[topic] / normalizer;
                        let old_p = old[topic];
                        let mean_delta = count as f64 * (probability - old_p);
                        let variance_delta = count as f64
                            * (probability * (1.0 - probability) - old_p * (1.0 - old_p));
                        ndk[di][topic] += mean_delta;
                        ndk_var[di][topic] += variance_delta;
                        nkw[topic][word] += mean_delta;
                        nkw_var[topic][word] += variance_delta;
                        nk[topic] += mean_delta;
                        nk_var[topic] += variance_delta;
                        phi[di][wi][topic] = probability;
                    }
                }
            }
        }
        Ok(CvbResult { document_topic: ndk, topic_word: nkw, topic_totals: nk, assignments: phi })
    }
}
