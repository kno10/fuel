use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Gamma};
use rand_pcg::Pcg32;

use crate::topicmodel::{CategoricalSampler, TopicCorpus, TopicSampler};

/// Standard Gibbs sampler for LDA with explicit document-topic and topic-word
/// multinomial parameters.
#[derive(Clone, Debug)]
pub struct Gibbs {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
    pub burn_in: usize,
    pub sampling_interval: usize,
}

#[derive(Clone, Debug)]
pub struct GibbsResult {
    pub document_topic: Vec<Vec<usize>>,
    pub topic_word: Vec<Vec<usize>>,
    pub topic_totals: Vec<usize>,
    pub assignments: Vec<Vec<usize>>,
    /// Sampled document-topic distributions.
    pub theta: Vec<Vec<f64>>,
    /// Sampled topic-word distributions.
    pub phi: Vec<Vec<f64>>,
    pub mean_document_topic: Vec<Vec<f64>>,
    pub mean_topic_word: Vec<Vec<f64>>,
    pub mean_topic_totals: Vec<f64>,
    pub samples: usize,
}

impl Gibbs {
    pub fn new(topics: usize, iterations: usize, seed: u64) -> Self {
        Self {
            topics,
            alpha: 0.1,
            beta: 0.01,
            iterations,
            seed,
            burn_in: iterations / 2,
            sampling_interval: 1,
        }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<GibbsResult, String> {
        self.fit_with_sampler(corpus, &mut CategoricalSampler::default())
    }

    pub fn fit_with_sampler<S: TopicSampler>(
        &self, corpus: &TopicCorpus, sampler: &mut S,
    ) -> Result<GibbsResult, String> {
        let (k, v, d) = (self.topics, corpus.vocabulary_size(), corpus.len());
        if k == 0
            || !self.alpha.is_finite()
            || !self.beta.is_finite()
            || self.alpha <= 0.0
            || self.beta <= 0.0
        {
            return Err("topics, alpha, and beta must be positive".into());
        }
        if self.sampling_interval == 0 || self.burn_in > self.iterations {
            return Err(
                "sampling interval must be positive and burn-in cannot exceed sweeps".into()
            );
        }
        let mut rng = Pcg32::seed_from_u64(self.seed);
        let mut ndk = vec![vec![0usize; k]; d];
        let mut nkw = vec![vec![0usize; v]; k];
        let mut nk = vec![0usize; k];
        let mut words = Vec::with_capacity(d);
        let mut z = Vec::with_capacity(d);
        for (di, doc) in corpus.documents().iter().enumerate() {
            let mut dw = Vec::new();
            let mut dz = Vec::new();
            for &(word, count) in doc {
                for _ in 0..count {
                    let topic = rng.random_range(0..k);
                    ndk[di][topic] += 1;
                    nkw[topic][word] += 1;
                    nk[topic] += 1;
                    dw.push(word);
                    dz.push(topic);
                }
            }
            words.push(dw);
            z.push(dz);
        }
        let mut theta = Vec::with_capacity(d);
        for doc_counts in &ndk {
            theta.push(sample_dirichlet(doc_counts, self.alpha, &mut rng)?);
        }
        let mut phi = Vec::with_capacity(k);
        for topic_counts in &nkw {
            phi.push(sample_dirichlet(topic_counts, self.beta, &mut rng)?);
        }
        let mut mean_document_topic = vec![vec![0.0; k]; d];
        let mut mean_topic_word = vec![vec![0.0; v]; k];
        let mut mean_topic_totals = vec![0.0; k];
        let mut samples = 0usize;
        let mut weights = vec![0.0; k];
        for sweep in 0..self.iterations {
            for di in 0..d {
                for i in 0..words[di].len() {
                    let word = words[di][i];
                    let old = z[di][i];
                    ndk[di][old] -= 1;
                    nkw[old][word] -= 1;
                    nk[old] -= 1;
                    for topic in 0..k {
                        weights[topic] = theta[di][topic] * phi[topic][word];
                    }
                    sampler.prepare(&weights)?;
                    let selected = sampler.sample(old, &mut rng);
                    if selected >= k {
                        return Err("topic sampler returned an out-of-range topic".into());
                    }
                    z[di][i] = selected;
                    ndk[di][selected] += 1;
                    nkw[selected][word] += 1;
                    nk[selected] += 1;
                }
            }
            for di in 0..d {
                theta[di] = sample_dirichlet(&ndk[di], self.alpha, &mut rng)?;
            }
            for topic in 0..k {
                phi[topic] = sample_dirichlet(&nkw[topic], self.beta, &mut rng)?;
            }
            if sweep >= self.burn_in && (sweep - self.burn_in) % self.sampling_interval == 0 {
                samples += 1;
                for di in 0..d {
                    for topic in 0..k {
                        mean_document_topic[di][topic] += ndk[di][topic] as f64;
                    }
                }
                for topic in 0..k {
                    mean_topic_totals[topic] += nk[topic] as f64;
                    for word in 0..v {
                        mean_topic_word[topic][word] += nkw[topic][word] as f64;
                    }
                }
            }
        }
        if samples > 0 {
            let divisor = samples as f64;
            for value in mean_document_topic.iter_mut().flatten() {
                *value /= divisor;
            }
            for value in mean_topic_word.iter_mut().flatten() {
                *value /= divisor;
            }
            for value in &mut mean_topic_totals {
                *value /= divisor;
            }
        }
        Ok(GibbsResult {
            document_topic: ndk,
            topic_word: nkw,
            topic_totals: nk,
            assignments: z,
            theta,
            phi,
            mean_document_topic,
            mean_topic_word,
            mean_topic_totals,
            samples,
        })
    }
}

fn sample_dirichlet(counts: &[usize], prior: f64, rng: &mut Pcg32) -> Result<Vec<f64>, String> {
    let mut values = Vec::with_capacity(counts.len());
    let mut total = 0.0;
    for &count in counts {
        let value = Gamma::new(count as f64 + prior, 1.0).map_err(|e| e.to_string())?.sample(rng);
        values.push(value);
        total += value;
    }
    if total > 0.0 {
        for value in &mut values {
            *value /= total;
        }
    }
    Ok(values)
}
