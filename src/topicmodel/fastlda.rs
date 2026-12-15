use std::collections::BTreeMap;

use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::topicmodel::TopicCorpus;

/// Exact collapsed Gibbs sampling with FastLDA-style Holder bounds and
/// incremental refinement of the topic normalization.
#[derive(Clone, Debug)]
pub struct FastLDA {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
    pub burn_in: usize,
    pub sampling_interval: usize,
}

#[derive(Clone, Debug)]
pub struct FastLDAResult {
    pub document_topic: Vec<Vec<usize>>,
    pub topic_word: Vec<Vec<usize>>,
    pub topic_totals: Vec<usize>,
    pub assignments: Vec<Vec<usize>>,
    pub mean_document_topic: Vec<Vec<f64>>,
    pub mean_topic_word: Vec<Vec<f64>>,
    pub mean_topic_totals: Vec<f64>,
    pub samples: usize,
}

impl FastLDA {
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

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<FastLDAResult, String> {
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
            return Err("sampling interval must be positive; burn-in cannot exceed sweeps".into());
        }
        let mut words = Vec::with_capacity(d);
        for doc in corpus.documents() {
            let mut row = Vec::new();
            for &(word, count) in doc {
                row.extend(std::iter::repeat_n(word, count));
            }
            words.push(row);
        }
        let mut rng = Pcg32::seed_from_u64(self.seed);
        let mut z: Vec<Vec<usize>> = words
            .iter()
            .map(|row| (0..row.len()).map(|_| rng.random_range(0..k)).collect())
            .collect();
        let mut ndk = vec![vec![0usize; k]; d];
        let mut nkw = vec![vec![0usize; v]; k];
        let mut nk = vec![0usize; k];
        for di in 0..d {
            for i in 0..words[di].len() {
                let (w, t) = (words[di][i], z[di][i]);
                ndk[di][t] += 1;
                nkw[t][w] += 1;
                nk[t] += 1;
            }
        }
        let mut topic_order: Vec<Vec<usize>> = (0..d).map(|_| (0..k).collect()).collect();
        let mut topic_positions = vec![vec![0usize; k]; d];
        let mut document_a2 = vec![0.0; d];
        for di in 0..d {
            topic_order[di].sort_unstable_by_key(|&topic| std::cmp::Reverse(ndk[di][topic]));
            for (position, &topic) in topic_order[di].iter().enumerate() {
                topic_positions[di][topic] = position;
                document_a2[di] += (ndk[di][topic] as f64 + self.alpha).powi(2);
            }
        }
        let mut word_b2 = vec![0.0; v];
        for (word, norm) in word_b2.iter_mut().enumerate() {
            *norm = (0..k).map(|topic| (nkw[topic][word] as f64 + self.beta).powi(2)).sum();
        }
        let mut topic_count_frequencies = BTreeMap::new();
        for &count in &nk {
            *topic_count_frequencies.entry(count).or_insert(0usize) += 1;
        }
        let (mut mean_d, mut mean_w, mut mean_k) =
            (vec![vec![0.0; k]; d], vec![vec![0.0; v]; k], vec![0.0; k]);
        let mut sample_weights = vec![0.0; k];
        let mut samples = 0;
        for sweep in 0..self.iterations {
            for di in 0..d {
                for (i, &word) in words[di].iter().enumerate() {
                    let old = z[di][i];
                    document_a2[di] -= (ndk[di][old] as f64 + self.alpha).powi(2);
                    word_b2[word] -= (nkw[old][word] as f64 + self.beta).powi(2);
                    ndk[di][old] -= 1;
                    nkw[old][word] -= 1;
                    document_a2[di] += (ndk[di][old] as f64 + self.alpha).powi(2);
                    word_b2[word] += (nkw[old][word] as f64 + self.beta).powi(2);
                    decrement_frequency(&mut topic_count_frequencies, nk[old]);
                    nk[old] -= 1;
                    increment_frequency(&mut topic_count_frequencies, nk[old]);
                    move_topic_down(&mut topic_order[di], &mut topic_positions[di], &ndk[di], old);
                    let min_topic_count = *topic_count_frequencies
                        .first_key_value()
                        .expect("there is at least one topic")
                        .0;
                    let selected = fastlda_sample_ordered(
                        &ndk[di],
                        &nkw,
                        &nk,
                        word,
                        self.alpha,
                        self.beta,
                        v,
                        &topic_order[di],
                        document_a2[di],
                        word_b2[word],
                        min_topic_count,
                        &mut rng,
                        &mut sample_weights,
                    )?;
                    z[di][i] = selected;
                    document_a2[di] -= (ndk[di][selected] as f64 + self.alpha).powi(2);
                    word_b2[word] -= (nkw[selected][word] as f64 + self.beta).powi(2);
                    ndk[di][selected] += 1;
                    nkw[selected][word] += 1;
                    document_a2[di] += (ndk[di][selected] as f64 + self.alpha).powi(2);
                    word_b2[word] += (nkw[selected][word] as f64 + self.beta).powi(2);
                    decrement_frequency(&mut topic_count_frequencies, nk[selected]);
                    nk[selected] += 1;
                    increment_frequency(&mut topic_count_frequencies, nk[selected]);
                    move_topic_up(
                        &mut topic_order[di],
                        &mut topic_positions[di],
                        &ndk[di],
                        selected,
                    );
                }
            }
            if sweep >= self.burn_in && (sweep - self.burn_in) % self.sampling_interval == 0 {
                samples += 1;
                for di in 0..d {
                    for t in 0..k {
                        mean_d[di][t] += ndk[di][t] as f64;
                    }
                }
                for t in 0..k {
                    mean_k[t] += nk[t] as f64;
                    for w in 0..v {
                        mean_w[t][w] += nkw[t][w] as f64;
                    }
                }
            }
        }
        if samples > 0 {
            let n = samples as f64;
            for x in mean_d
                .iter_mut()
                .flatten()
                .chain(mean_w.iter_mut().flatten())
                .chain(mean_k.iter_mut())
            {
                *x /= n;
            }
        }
        Ok(FastLDAResult {
            document_topic: ndk,
            topic_word: nkw,
            topic_totals: nk,
            assignments: z,
            mean_document_topic: mean_d,
            mean_topic_word: mean_w,
            mean_topic_totals: mean_k,
            samples,
        })
    }
}

#[cfg(test)]
fn fastlda_sample<R: RngExt + ?Sized>(
    ndk: &[usize], nkw: &[Vec<usize>], nk: &[usize], word: usize, alpha: f64, beta: f64,
    vocabulary: usize, rng: &mut R,
) -> Result<usize, String> {
    let mut order: Vec<usize> = (0..ndk.len()).collect();
    order.sort_unstable_by_key(|&topic| std::cmp::Reverse(ndk[topic]));
    let document_a2 = ndk.iter().map(|&n| (n as f64 + alpha).powi(2)).sum();
    let word_b2: f64 = nkw.iter().map(|row| (row[word] as f64 + beta).powi(2)).sum();
    let min_topic_count = *nk.iter().min().expect("there is at least one topic");
    let mut sample_weights = vec![0.0; ndk.len()];
    fastlda_sample_ordered(
        ndk,
        nkw,
        nk,
        word,
        alpha,
        beta,
        vocabulary,
        &order,
        document_a2,
        word_b2,
        min_topic_count,
        rng,
        &mut sample_weights,
    )
}

fn fastlda_sample_ordered<R: RngExt + ?Sized>(
    ndk: &[usize], nkw: &[Vec<usize>], nk: &[usize], word: usize, alpha: f64, beta: f64,
    vocabulary: usize, order: &[usize], document_a2: f64, word_b2: f64, min_topic_count: usize,
    rng: &mut R, sample_weights: &mut [f64],
) -> Result<usize, String> {
    let c_max = 1.0 / (min_topic_count as f64 + vocabulary as f64 * beta);
    let initial_bound = document_a2.sqrt() * word_b2.sqrt() * c_max;
    if !initial_bound.is_finite() || initial_bound <= 0.0 {
        return Err("FastLDA produced an invalid normalization bound".into());
    }
    let u = rng.random::<f64>();
    let mut prefix_mass = 0.0;
    let mut previous_sum = 0.0;
    let mut previous_bound = initial_bound;
    let mut remaining_a2 = document_a2;
    let mut remaining_b2 = word_b2;
    for (position, &topic) in order.iter().enumerate() {
        let a = ndk[topic] as f64 + alpha;
        let b = nkw[topic][word] as f64 + beta;
        let c = 1.0 / (nk[topic] as f64 + vocabulary as f64 * beta);
        let weight = a * b * c;
        sample_weights[position] = weight;
        prefix_mass += weight;
        remaining_a2 = (remaining_a2 - a * a).max(0.0);
        remaining_b2 = (remaining_b2 - b * b).max(0.0);
        let bound = prefix_mass + remaining_a2.sqrt() * remaining_b2.sqrt() * c_max;
        if u * bound > prefix_mass {
            previous_sum = prefix_mass;
            previous_bound = bound;
            continue;
        }
        if position == 0 || u * bound > previous_sum {
            return Ok(topic);
        }
        let denominator = previous_bound - bound;
        let mut target = (u * previous_bound - previous_sum) * bound / denominator;
        for (prior_position, &prior_topic) in order[..position].iter().enumerate() {
            target -= sample_weights[prior_position];
            if target <= 0.0 {
                return Ok(prior_topic);
            }
        }
        return Ok(order[position - 1]);
    }
    unreachable!("the final bound equals the exact normalization")
}

fn increment_frequency(frequencies: &mut BTreeMap<usize, usize>, value: usize) {
    *frequencies.entry(value).or_default() += 1;
}

fn decrement_frequency(frequencies: &mut BTreeMap<usize, usize>, value: usize) {
    let frequency = frequencies.get_mut(&value).expect("topic count is tracked");
    *frequency -= 1;
    if *frequency == 0 {
        frequencies.remove(&value);
    }
}

fn move_topic_down(order: &mut [usize], positions: &mut [usize], counts: &[usize], topic: usize) {
    let mut position = positions[topic];
    while position + 1 < order.len() && counts[order[position]] < counts[order[position + 1]] {
        order.swap(position, position + 1);
        positions[order[position]] = position;
        positions[order[position + 1]] = position + 1;
        position += 1;
    }
}

fn move_topic_up(order: &mut [usize], positions: &mut [usize], counts: &[usize], topic: usize) {
    let mut position = positions[topic];
    while position > 0 && counts[order[position]] > counts[order[position - 1]] {
        order.swap(position, position - 1);
        positions[order[position]] = position;
        positions[order[position - 1]] = position - 1;
        position -= 1;
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand_pcg::Pcg32;

    use super::fastlda_sample;

    #[test]
    fn holder_bound_sampling_matches_the_exact_collapsed_conditional() {
        let ndk = [2, 0, 4];
        let nkw = [vec![3, 0], vec![1, 0], vec![2, 0]];
        let nk = [5, 2, 6];
        let (alpha, beta, vocabulary, word) = (0.3, 0.07, 2, 0);
        let expected_weights: Vec<f64> = (0..3)
            .map(|t| {
                (ndk[t] as f64 + alpha) * (nkw[t][word] as f64 + beta)
                    / (nk[t] as f64 + vocabulary as f64 * beta)
            })
            .collect();
        let normalizer: f64 = expected_weights.iter().sum();
        let expected: Vec<f64> = expected_weights.iter().map(|x| x / normalizer).collect();
        let mut rng = Pcg32::seed_from_u64(202);
        let mut counts = [0usize; 3];
        for _ in 0..100_000 {
            let topic =
                fastlda_sample(&ndk, &nkw, &nk, word, alpha, beta, vocabulary, &mut rng).unwrap();
            counts[topic] += 1;
        }
        for topic in 0..3 {
            let actual = counts[topic] as f64 / 100_000.0;
            assert!((actual - expected[topic]).abs() < 0.01, "{actual} != {}", expected[topic]);
        }
    }
}
