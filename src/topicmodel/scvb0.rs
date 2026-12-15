use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::topicmodel::TopicCorpus;

/// Stochastic collapsed variational Bayes zero (SCVB0) for LDA.
#[derive(Clone, Debug)]
pub struct Scvb0 {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    /// Number of passes over the corpus.
    pub iterations: usize,
    pub batch_size: usize,
    /// Local-only passes before a document contributes to global statistics.
    pub burn_in: usize,
    pub tau0: f64,
    pub kappa: f64,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct Scvb0Result {
    pub document_topic: Vec<Vec<f64>>,
    pub topic_word: Vec<Vec<f64>>,
    pub topic_totals: Vec<f64>,
    pub assignments: Vec<Vec<Vec<f64>>>,
    pub global_document_topic: Vec<Vec<f64>>,
    pub updates: usize,
}

impl Scvb0 {
    pub fn new(topics: usize, iterations: usize, batch_size: usize, seed: u64) -> Self {
        Self {
            topics,
            alpha: 0.1,
            beta: 0.01,
            iterations,
            batch_size,
            burn_in: 1,
            tau0: 64.0,
            kappa: 0.7,
            seed,
        }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<Scvb0Result, String> {
        let (k, v, d) = (self.topics, corpus.vocabulary_size(), corpus.len());
        if k == 0
            || self.batch_size == 0
            || !self.alpha.is_finite()
            || !self.beta.is_finite()
            || self.alpha <= 0.0
            || self.beta <= 0.0
            || !self.tau0.is_finite()
            || self.tau0 <= 0.0
            || !self.kappa.is_finite()
            || !(0.5..=1.0).contains(&self.kappa)
        {
            return Err("invalid SCVB0 parameters".into());
        }
        let total_tokens: usize = corpus.documents().iter().flatten().map(|&(_, n)| n).sum();
        let mut rng = Pcg32::seed_from_u64(self.seed);
        let mut ndk = vec![vec![0.0; k]; d];
        let mut nkw = vec![vec![0.0; v]; k];
        let mut assignments = Vec::with_capacity(d);
        for (di, doc) in corpus.documents().iter().enumerate() {
            let mut row = Vec::with_capacity(doc.len());
            for &(word, count) in doc {
                let mut probabilities: Vec<f64> = (0..k).map(|_| rng.random::<f64>()).collect();
                let normalizer: f64 = probabilities.iter().sum();
                for probability in &mut probabilities {
                    *probability /= normalizer;
                }
                for topic in 0..k {
                    let mass = count as f64 * probabilities[topic];
                    ndk[di][topic] += mass;
                    nkw[topic][word] += mass;
                }
                row.push(probabilities);
            }
            assignments.push(row);
        }
        let mut nk: Vec<f64> = nkw.iter().map(|row| row.iter().sum()).collect();
        let mut local_steps = vec![0usize; d];
        let mut updates = 0usize;
        for _pass in 0..self.iterations {
            let mut order: Vec<usize> = (0..d).collect();
            for i in (1..order.len()).rev() {
                let j = rng.random_range(0..=i);
                order.swap(i, j);
            }
            for docs in order.chunks(self.batch_size) {
                let batch_tokens: usize = docs
                    .iter()
                    .map(|&di| corpus.documents()[di].iter().map(|&(_, n)| n).sum::<usize>())
                    .sum();
                let mut sufficient = vec![vec![0.0; v]; k];
                for &di in docs {
                    let doc = &corpus.documents()[di];
                    let length: usize = doc.iter().map(|&(_, n)| n).sum();
                    let mut word_order: Vec<usize> = (0..doc.len()).collect();
                    for _ in 0..self.burn_in {
                        for i in (1..word_order.len()).rev() {
                            let j = rng.random_range(0..=i);
                            word_order.swap(i, j);
                        }
                        for &wi in &word_order {
                            let (word, count) = doc[wi];
                            for _ in 0..count {
                                let probs = update_probabilities(
                                    &ndk[di], &nkw, &nk, word, self.alpha, self.beta, v,
                                );
                                update_local_counts(
                                    &mut ndk[di],
                                    &probs,
                                    length as f64,
                                    self.tau0,
                                    self.kappa,
                                    &mut local_steps[di],
                                );
                                assignments[di][wi] = probs;
                            }
                        }
                    }
                    for i in (1..word_order.len()).rev() {
                        let j = rng.random_range(0..=i);
                        word_order.swap(i, j);
                    }
                    for &wi in &word_order {
                        let (word, count) = doc[wi];
                        for _ in 0..count {
                            let probs = update_probabilities(
                                &ndk[di], &nkw, &nk, word, self.alpha, self.beta, v,
                            );
                            update_local_counts(
                                &mut ndk[di],
                                &probs,
                                length as f64,
                                self.tau0,
                                self.kappa,
                                &mut local_steps[di],
                            );
                            for topic in 0..k {
                                sufficient[topic][word] += probs[topic];
                            }
                            assignments[di][wi] = probs;
                        }
                    }
                }
                if batch_tokens > 0 && total_tokens > 0 {
                    updates += 1;
                    let rate = (self.tau0 + updates as f64).powf(-self.kappa);
                    let scale = d as f64 / docs.len() as f64;
                    for topic in 0..k {
                        for word in 0..v {
                            let target = scale * sufficient[topic][word];
                            nkw[topic][word] = (1.0 - rate) * nkw[topic][word] + rate * target;
                        }
                    }
                    for topic in 0..k {
                        nk[topic] = nkw[topic].iter().sum();
                    }
                }
            }
        }
        Ok(Scvb0Result {
            document_topic: ndk.clone(),
            topic_word: nkw,
            topic_totals: nk,
            assignments,
            global_document_topic: ndk,
            updates,
        })
    }
}

fn update_probabilities(
    ndk: &[f64], nkw: &[Vec<f64>], nk: &[f64], word: usize, alpha: f64, beta: f64, v: usize,
) -> Vec<f64> {
    let k = ndk.len();
    let mut probs = vec![0.0; k];
    let mut total = 0.0;
    for topic in 0..k {
        probs[topic] =
            (ndk[topic] + alpha) * (nkw[topic][word] + beta) / (nk[topic] + v as f64 * beta);
        total += probs[topic];
    }
    if total > 0.0 {
        for p in &mut probs {
            *p /= total;
        }
    } else {
        probs.fill(1.0 / k as f64);
    }
    probs
}

fn update_local_counts(
    ndk: &mut [f64], probs: &[f64], length: f64, tau0: f64, kappa: f64, step: &mut usize,
) {
    *step += 1;
    let rate = (tau0 + *step as f64).powf(-kappa);
    for topic in 0..ndk.len() {
        ndk[topic] = (1.0 - rate) * ndk[topic] + rate * length * probs[topic];
    }
}
