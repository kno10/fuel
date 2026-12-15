use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::topicmodel::TopicCorpus;

/// Collapsed variational Bayes 0 inference for LDA.
#[derive(Clone, Debug)]
pub struct Cvb0 {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct Cvb0Result {
    /// Expected document-topic token counts.
    pub document_topic: Vec<Vec<f64>>,
    /// Expected topic-word token counts.
    pub topic_word: Vec<Vec<f64>>,
    pub topic_totals: Vec<f64>,
    /// Per unique document-word pair posterior topic probabilities, in corpus row order.
    pub assignments: Vec<Vec<Vec<f64>>>,
}

impl Cvb0 {
    pub fn new(topics: usize, iterations: usize, seed: u64) -> Self {
        Self { topics, alpha: 0.1, beta: 0.01, iterations, seed }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<Cvb0Result, String> {
        let (k, v, d) = (self.topics, corpus.vocabulary_size(), corpus.len());
        if k == 0 || self.alpha <= 0.0 || self.beta <= 0.0 {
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
                let mut p: Vec<f64> = (0..k).map(|_| rng.random::<f64>()).collect();
                let sum: f64 = p.iter().sum();
                p.iter_mut().for_each(|x| *x /= sum);
                for topic in 0..k {
                    let mass = count as f64 * p[topic];
                    ndk[di][topic] += mass;
                    nkw[topic][word] += mass;
                    nk[topic] += mass;
                }
                row.push(p);
            }
            phi.push(row);
        }
        for _ in 0..self.iterations {
            for (di, doc) in corpus.documents().iter().enumerate() {
                for (wi, &(word, count)) in doc.iter().enumerate() {
                    let mut weights = vec![0.0; k];
                    let old = phi[di][wi].clone();
                    for topic in 0..k {
                        let excluded = count as f64 * old[topic];
                        weights[topic] = (ndk[di][topic] - excluded + self.alpha)
                            * (nkw[topic][word] - excluded + self.beta)
                            / (nk[topic] - excluded + v as f64 * self.beta);
                    }
                    let z: f64 = weights.iter().sum();
                    for topic in 0..k {
                        let mass = count as f64 * weights[topic] / z;
                        ndk[di][topic] += mass - count as f64 * old[topic];
                        nkw[topic][word] += mass - count as f64 * old[topic];
                        nk[topic] += mass - count as f64 * old[topic];
                        phi[di][wi][topic] = weights[topic] / z;
                    }
                }
            }
        }
        Ok(Cvb0Result { document_topic: ndk, topic_word: nkw, topic_totals: nk, assignments: phi })
    }
}
