use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;
use rayon::prelude::*;

use crate::topicmodel::TopicCorpus;

/// Approximate Distributed LDA (AD-LDA), using independent document shards
/// that sample against copies of the previous sweep's global word-topic counts.
#[derive(Clone, Debug)]
pub struct ADLDA {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
    pub burn_in: usize,
    pub sampling_interval: usize,
    /// Number of independent local replicas. Zero uses the active Rayon pool size.
    pub workers: usize,
}

#[derive(Clone, Debug)]
pub struct ADLDAResult {
    pub document_topic: Vec<Vec<usize>>,
    pub topic_word: Vec<Vec<usize>>,
    pub topic_totals: Vec<usize>,
    pub assignments: Vec<Vec<usize>>,
    pub mean_document_topic: Vec<Vec<f64>>,
    pub mean_topic_word: Vec<Vec<f64>>,
    pub mean_topic_totals: Vec<f64>,
    pub samples: usize,
}

struct ShardResult {
    start: usize,
    assignments: Vec<Vec<usize>>,
    word_delta: Vec<Vec<i64>>,
}

impl ADLDA {
    pub fn new(topics: usize, iterations: usize, seed: u64) -> Self {
        Self {
            topics,
            alpha: 0.1,
            beta: 0.01,
            iterations,
            seed,
            burn_in: iterations / 2,
            sampling_interval: 1,
            workers: 0,
        }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<ADLDAResult, String> {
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
        let workers =
            if self.workers == 0 { rayon::current_num_threads().max(1) } else { self.workers };
        let shard_size = d.div_ceil(workers).max(1);
        let mut words = Vec::with_capacity(d);
        for doc in corpus.documents() {
            let mut row = Vec::new();
            for &(word, count) in doc {
                row.extend(std::iter::repeat_n(word, count));
            }
            words.push(row);
        }
        let mut rng = Pcg32::seed_from_u64(self.seed);
        let mut assignments: Vec<Vec<usize>> = words
            .iter()
            .map(|row| (0..row.len()).map(|_| rng.random_range(0..k)).collect())
            .collect();
        let mut ndk = vec![vec![0usize; k]; d];
        let mut nkw = vec![vec![0usize; v]; k];
        let mut nk = vec![0usize; k];
        for di in 0..d {
            for i in 0..words[di].len() {
                let (w, t) = (words[di][i], assignments[di][i]);
                ndk[di][t] += 1;
                nkw[t][w] += 1;
                nk[t] += 1;
            }
        }
        let (mut mean_d, mut mean_w, mut mean_k) =
            (vec![vec![0.0; k]; d], vec![vec![0.0; v]; k], vec![0.0; k]);
        let mut samples = 0;
        for sweep in 0..self.iterations {
            let global_word = &nkw;
            let global_totals = &nk;
            let shard_results: Vec<ShardResult> = (0..d)
                .step_by(shard_size)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|start| {
                    let end = (start + shard_size).min(d);
                    let mut local_word = global_word.to_vec();
                    let mut local_totals = global_totals.to_vec();
                    let mut local_assignments = assignments[start..end].to_vec();
                    let mut local_doc: Vec<Vec<usize>> =
                        local_assignments.iter().map(|_| vec![0; k]).collect();
                    for (offset, row) in local_assignments.iter().enumerate() {
                        for &t in row {
                            local_doc[offset][t] += 1;
                        }
                    }
                    let seed =
                        self.seed ^ (sweep as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ start as u64;
                    let mut local_rng = Pcg32::seed_from_u64(seed);
                    for offset in 0..local_assignments.len() {
                        let di = start + offset;
                        for i in 0..words[di].len() {
                            let word = words[di][i];
                            let old = local_assignments[offset][i];
                            local_doc[offset][old] -= 1;
                            local_word[old][word] -= 1;
                            local_totals[old] -= 1;
                            let mut weights = vec![0.0; k];
                            for t in 0..k {
                                weights[t] = (local_doc[offset][t] as f64 + self.alpha)
                                    * (local_word[t][word] as f64 + self.beta)
                                    / (local_totals[t] as f64 + v as f64 * self.beta);
                            }
                            let total: f64 = weights.iter().sum();
                            let mut draw = local_rng.random::<f64>() * total;
                            let mut selected = k - 1;
                            for (t, weight) in weights.into_iter().enumerate() {
                                draw -= weight;
                                if draw < 0.0 {
                                    selected = t;
                                    break;
                                }
                            }
                            local_assignments[offset][i] = selected;
                            local_doc[offset][selected] += 1;
                            local_word[selected][word] += 1;
                            local_totals[selected] += 1;
                        }
                    }
                    let mut delta = vec![vec![0i64; v]; k];
                    for t in 0..k {
                        for word in 0..v {
                            delta[t][word] =
                                local_word[t][word] as i64 - global_word[t][word] as i64;
                        }
                    }
                    ShardResult { start, assignments: local_assignments, word_delta: delta }
                })
                .collect();
            for shard in shard_results {
                for (offset, row) in shard.assignments.into_iter().enumerate() {
                    assignments[shard.start + offset] = row;
                }
                for t in 0..k {
                    for word in 0..v {
                        let updated = nkw[t][word] as i64 + shard.word_delta[t][word];
                        nkw[t][word] = updated as usize;
                    }
                }
            }
            ndk.fill(vec![0; k]);
            nk.fill(0);
            for di in 0..d {
                for i in 0..words[di].len() {
                    let t = assignments[di][i];
                    ndk[di][t] += 1;
                    nk[t] += 1;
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
                    for word in 0..v {
                        mean_w[t][word] += nkw[t][word] as f64;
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
        Ok(ADLDAResult {
            document_topic: ndk,
            topic_word: nkw,
            topic_totals: nk,
            assignments,
            mean_document_topic: mean_d,
            mean_topic_word: mean_w,
            mean_topic_totals: mean_k,
            samples,
        })
    }
}
