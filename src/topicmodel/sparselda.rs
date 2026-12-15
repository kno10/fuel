use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::topicmodel::TopicCorpus;

/// SparseLDA collapsed Gibbs sampling using smoothing, document, and
/// topic-word buckets.
#[derive(Clone, Debug)]
pub struct SparseLDA {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
    pub burn_in: usize,
    pub sampling_interval: usize,
}

#[derive(Clone, Debug)]
pub struct SparseLDAResult {
    pub document_topic: Vec<Vec<usize>>,
    pub topic_word: Vec<Vec<usize>>,
    pub topic_totals: Vec<usize>,
    pub assignments: Vec<Vec<usize>>,
    pub mean_document_topic: Vec<Vec<f64>>,
    pub mean_topic_word: Vec<Vec<f64>>,
    pub mean_topic_totals: Vec<f64>,
    pub samples: usize,
}

struct FenwickTree {
    tree: Vec<f64>,
    values: Vec<f64>,
    total: f64,
}

impl FenwickTree {
    fn new(values: Vec<f64>) -> Self {
        let mut result =
            Self { tree: vec![0.0; values.len() + 1], values: vec![0.0; values.len()], total: 0.0 };
        for (i, value) in values.into_iter().enumerate() {
            result.set(i, value);
        }
        result
    }

    fn set(&mut self, index: usize, value: f64) {
        let delta = value - self.values[index];
        self.values[index] = value;
        self.total += delta;
        let mut i = index + 1;
        while i < self.tree.len() {
            self.tree[i] += delta;
            i += i & i.wrapping_neg();
        }
    }

    fn sample(&self, mut draw: f64) -> usize {
        let mut index = 0usize;
        let mut bit = 1usize;
        while bit << 1 < self.tree.len() {
            bit <<= 1;
        }
        while bit > 0 {
            let next = index + bit;
            if next < self.tree.len() && self.tree[next] <= draw {
                index = next;
                draw -= self.tree[next];
            }
            bit >>= 1;
        }
        index.min(self.values.len() - 1)
    }
}

impl SparseLDA {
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

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<SparseLDAResult, String> {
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
        let mut assignments = Vec::with_capacity(d);
        let mut words = Vec::with_capacity(d);
        let mut doc_active = vec![Vec::<usize>::new(); d];
        let mut word_active = vec![Vec::<usize>::new(); v];

        for (di, doc) in corpus.documents().iter().enumerate() {
            let mut dw = Vec::new();
            let mut dz = Vec::new();
            for &(word, count) in doc {
                for _ in 0..count {
                    let topic = rng.random_range(0..k);
                    if ndk[di][topic] == 0 {
                        doc_active[di].push(topic);
                    }
                    if nkw[topic][word] == 0 {
                        word_active[word].push(topic);
                    }
                    ndk[di][topic] += 1;
                    nkw[topic][word] += 1;
                    nk[topic] += 1;
                    dw.push(word);
                    dz.push(topic);
                }
            }
            words.push(dw);
            assignments.push(dz);
        }

        let mut smoothing = FenwickTree::new(
            nk.iter().map(|&count| smoothing_weight(count, self.alpha, self.beta, v)).collect(),
        );
        let mut mean_document_topic = vec![vec![0.0; k]; d];
        let mut mean_topic_word = vec![vec![0.0; v]; k];
        let mut mean_topic_totals = vec![0.0; k];
        let mut samples = 0;
        let mut doc_weights = Vec::new();
        let mut word_weights = Vec::new();

        for sweep in 0..self.iterations {
            for di in 0..d {
                for (i, &word) in words[di].iter().enumerate() {
                    let old = assignments[di][i];
                    ndk[di][old] -= 1;
                    if ndk[di][old] == 0 {
                        remove_topic(&mut doc_active[di], old);
                    }
                    nkw[old][word] -= 1;
                    if nkw[old][word] == 0 {
                        remove_topic(&mut word_active[word], old);
                    }
                    nk[old] -= 1;
                    smoothing.set(old, smoothing_weight(nk[old], self.alpha, self.beta, v));

                    doc_weights.clear();
                    let mut doc_total = 0.0;
                    for &topic in &doc_active[di] {
                        let weight = ndk[di][topic] as f64 * self.beta
                            / (nk[topic] as f64 + v as f64 * self.beta);
                        doc_total += weight;
                        doc_weights.push((topic, weight));
                    }
                    word_weights.clear();
                    let mut word_total = 0.0;
                    for &topic in &word_active[word] {
                        let weight = nkw[topic][word] as f64 * (ndk[di][topic] as f64 + self.alpha)
                            / (nk[topic] as f64 + v as f64 * self.beta);
                        word_total += weight;
                        word_weights.push((topic, weight));
                    }
                    let total = smoothing.total + doc_total + word_total;
                    let mut draw = rng.random::<f64>() * total;
                    let selected = if draw < smoothing.total {
                        smoothing.sample(draw)
                    } else if {
                        draw -= smoothing.total;
                        draw < doc_total
                    } {
                        sample_sparse(&doc_weights, draw)
                    } else {
                        draw -= doc_total;
                        sample_sparse(&word_weights, draw)
                    };

                    assignments[di][i] = selected;
                    if ndk[di][selected] == 0 {
                        doc_active[di].push(selected);
                    }
                    if nkw[selected][word] == 0 {
                        word_active[word].push(selected);
                    }
                    ndk[di][selected] += 1;
                    nkw[selected][word] += 1;
                    nk[selected] += 1;
                    smoothing
                        .set(selected, smoothing_weight(nk[selected], self.alpha, self.beta, v));
                }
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
        Ok(SparseLDAResult {
            document_topic: ndk,
            topic_word: nkw,
            topic_totals: nk,
            assignments,
            mean_document_topic,
            mean_topic_word,
            mean_topic_totals,
            samples,
        })
    }
}

fn smoothing_weight(topic_total: usize, alpha: f64, beta: f64, vocabulary: usize) -> f64 {
    alpha * beta / (topic_total as f64 + vocabulary as f64 * beta)
}

fn remove_topic(active: &mut Vec<usize>, topic: usize) {
    let position =
        active.iter().position(|&candidate| candidate == topic).expect("active topic exists");
    active.swap_remove(position);
}

fn sample_sparse(weights: &[(usize, f64)], mut draw: f64) -> usize {
    for &(topic, weight) in weights {
        draw -= weight;
        if draw < 0.0 {
            return topic;
        }
    }
    weights.last().expect("positive sparse bucket").0
}

#[cfg(test)]
mod tests {
    use super::{sample_sparse, smoothing_weight};

    #[test]
    fn three_bucket_masses_reconstruct_the_collapsed_conditional() {
        let (alpha, beta, vocabulary) = (0.3, 0.07, 6);
        let document = [0usize, 3, 0, 2];
        let word = [2usize, 1, 0, 3];
        let totals = [9usize, 4, 6, 8];
        for topic in 0..4 {
            let smooth = smoothing_weight(totals[topic], alpha, beta, vocabulary);
            let doc =
                document[topic] as f64 * beta / (totals[topic] as f64 + vocabulary as f64 * beta);
            let term = word[topic] as f64 * (document[topic] as f64 + alpha)
                / (totals[topic] as f64 + vocabulary as f64 * beta);
            let collapsed = (document[topic] as f64 + alpha) * (word[topic] as f64 + beta)
                / (totals[topic] as f64 + vocabulary as f64 * beta);
            assert!((smooth + doc + term - collapsed).abs() < 1e-12);
        }
        let weights = [(1, 2.0), (4, 3.0)];
        assert_eq!(sample_sparse(&weights, 0.5), 1);
        assert_eq!(sample_sparse(&weights, 2.5), 4);
    }
}
