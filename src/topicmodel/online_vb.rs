use std::collections::HashMap;

use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Gamma};
use rand_pcg::Pcg32;
use rayon::prelude::*;

use crate::topicmodel::{DigammaApproximation, TopicCorpus};

/// Stochastic online variational Bayes for LDA.
#[derive(Clone, Debug)]
pub struct OnlineVb {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    /// Number of passes over the corpus.
    pub iterations: usize,
    pub batch_size: usize,
    pub local_iterations: usize,
    /// Stop local document inference when the relative change in gamma is below this value.
    pub local_tolerance: f64,
    /// Digamma approximation used by local variational inference.
    pub digamma: DigammaApproximation,
    pub tau0: f64,
    pub kappa: f64,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct OnlineVbResult {
    /// Document-topic expected token counts from the last local inference pass.
    pub document_topic: Vec<Vec<f64>>,
    /// Global topic-word expected counts (Dirichlet parameters minus beta).
    pub topic_word: Vec<Vec<f64>>,
    pub topic_totals: Vec<f64>,
    /// Per unique document-word pair local topic probabilities.
    pub assignments: Vec<Vec<Vec<f64>>>,
    pub global_topic_word: Vec<Vec<f64>>,
    pub updates: usize,
}

impl OnlineVb {
    pub fn new(topics: usize, iterations: usize, batch_size: usize, seed: u64) -> Self {
        Self {
            topics,
            alpha: 0.1,
            beta: 0.01,
            iterations,
            batch_size,
            local_iterations: 50,
            local_tolerance: 1e-3,
            digamma: DigammaApproximation::Fast,
            tau0: 64.0,
            kappa: 0.7,
            seed,
        }
    }

    fn infer_document(
        &self, doc: &[(usize, usize)], exp_topic_word: &[Vec<f64>], initial_gamma: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        let k = self.topics;
        let mut gamma = initial_gamma.to_vec();
        let mut probs = vec![vec![1.0 / k as f64; k]; doc.len()];
        for _ in 0..self.local_iterations {
            crate::poll_interrupted()?;
            let previous_gamma = gamma.clone();
            let digamma_gamma: Vec<f64> = gamma.iter().map(|&x| self.digamma.evaluate(x)).collect();
            let gamma_sum = self.digamma.evaluate(gamma.iter().sum());
            let exp_doc_topic: Vec<f64> =
                digamma_gamma.iter().map(|&x| (x - gamma_sum).exp()).collect();
            gamma.fill(self.alpha);
            for (wi, &(word, count)) in doc.iter().enumerate() {
                crate::poll_interrupted()?;
                let mut norm = 0.0;
                for topic in 0..k {
                    let weight = exp_doc_topic[topic] * exp_topic_word[topic][word];
                    probs[wi][topic] = weight;
                    norm += weight;
                }
                norm += f64::EPSILON;
                for topic in 0..k {
                    let probability = probs[wi][topic] / norm;
                    probs[wi][topic] = probability;
                    gamma[topic] += count as f64 * probability;
                }
            }
            let mean_change =
                gamma.iter().zip(&previous_gamma).map(|(new, old)| (new - old).abs()).sum::<f64>()
                    / k as f64;
            if mean_change < self.local_tolerance {
                break;
            }
        }
        Ok((gamma.into_iter().map(|x| x - self.alpha).collect(), probs))
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<OnlineVbResult, String> {
        let (k, v, d) = (self.topics, corpus.vocabulary_size(), corpus.len());
        if k == 0
            || self.batch_size == 0
            || self.local_iterations == 0
            || !self.local_tolerance.is_finite()
            || self.local_tolerance <= 0.0
            || !self.alpha.is_finite()
            || !self.beta.is_finite()
            || self.alpha <= 0.0
            || self.beta <= 0.0
            || !self.tau0.is_finite()
            || self.tau0 <= 0.0
            || !self.kappa.is_finite()
            || !(0.5..=1.0).contains(&self.kappa)
        {
            return Err("invalid online variational Bayes parameters".into());
        }
        let mut rng = Pcg32::seed_from_u64(self.seed);
        let initialization = Gamma::new(100.0, 0.01).map_err(|error| error.to_string())?;
        // Store lambda - beta divided by a shared scale. An online update
        // decays every vocabulary entry by the same factor; keeping that
        // factor lazy avoids scanning the full topic-vocabulary matrix per
        // minibatch.
        let mut lambda = vec![vec![0.0; v]; k];
        for row in &mut lambda {
            for value in row {
                *value = initialization.sample(&mut rng);
            }
        }
        let mut lambda_scale = 1.0;
        let mut lambda_totals: Vec<f64> =
            lambda.iter().map(|row| row.iter().map(|&value| self.beta + value).sum()).collect();
        let mut doc_topic = vec![Vec::new(); d];
        let mut assignments = vec![Vec::new(); d];
        let mut update = 0usize;
        for _ in 0..self.iterations {
            crate::poll_interrupted()?;
            let mut order: Vec<usize> = (0..d).collect();
            for i in (1..order.len()).rev() {
                let j = rng.random_range(0..=i);
                order.swap(i, j);
            }
            for batch in order.chunks(self.batch_size) {
                crate::poll_interrupted()?;
                let mut exp_topic_word = Vec::with_capacity(k);
                for (row, &total) in lambda.iter().zip(&lambda_totals) {
                    crate::poll_interrupted()?;
                    let log_normalizer = self.digamma.evaluate(total);
                    let mut expected = Vec::with_capacity(v);
                    for (word, &value) in row.iter().enumerate() {
                        if word % 1024 == 0 {
                            crate::poll_interrupted()?;
                        }
                        expected.push(
                            (self.digamma.evaluate(self.beta + lambda_scale * value)
                                - log_normalizer)
                                .exp(),
                        );
                    }
                    exp_topic_word.push(expected);
                }
                let mut sufficient: Vec<HashMap<usize, f64>> =
                    (0..k).map(|_| HashMap::new()).collect();
                let mut sufficient_totals = vec![0.0; k];
                let initial_gamma: Vec<Vec<f64>> = batch
                    .iter()
                    .map(|_| (0..k).map(|_| initialization.sample(&mut rng)).collect())
                    .collect();
                // Every document in a minibatch reads the same frozen global
                // parameters, so these local variational updates are independent.
                let local_results: Vec<_> = batch
                    .par_iter()
                    .zip(initial_gamma.par_iter())
                    .map(|(&di, gamma)| {
                        crate::poll_interrupted()?;
                        let (local_doc_topic, probs) =
                            self.infer_document(&corpus.documents()[di], &exp_topic_word, gamma)?;
                        Ok((di, local_doc_topic, probs))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                for (di, local_doc_topic, probs) in local_results {
                    doc_topic[di] = local_doc_topic;
                    assignments[di] = probs.clone();
                    for (wi, &(word, count)) in corpus.documents()[di].iter().enumerate() {
                        for topic in 0..k {
                            let mass = count as f64 * probs[wi][topic];
                            *sufficient[topic].entry(word).or_default() += mass;
                            sufficient_totals[topic] += mass;
                        }
                    }
                }
                update += 1;
                let rate = (self.tau0 + update as f64).powf(-self.kappa);
                let scale = d as f64 / batch.len() as f64;
                let decay = 1.0 - rate;
                lambda_scale *= decay;
                for topic in 0..k {
                    lambda_totals[topic] = decay * lambda_totals[topic]
                        + rate * (v as f64 * self.beta + scale * sufficient_totals[topic]);
                    for (&word, &mass) in &sufficient[topic] {
                        lambda[topic][word] += rate * scale * mass / lambda_scale;
                    }
                }
                if lambda_scale < 1e-50 {
                    for row in &mut lambda {
                        for value in row {
                            *value *= lambda_scale;
                        }
                    }
                    lambda_scale = 1.0;
                }
            }
        }
        for row in &mut lambda {
            crate::poll_interrupted()?;
            for value in row {
                *value = self.beta + lambda_scale * *value;
            }
        }
        let topic_word: Vec<Vec<f64>> =
            lambda.iter().map(|row| row.iter().map(|&value| value - self.beta).collect()).collect();
        let topic_totals = topic_word.iter().map(|row| row.iter().sum()).collect();
        Ok(OnlineVbResult {
            document_topic: doc_topic,
            topic_word,
            topic_totals,
            assignments,
            global_topic_word: lambda,
            updates: update,
        })
    }
}
