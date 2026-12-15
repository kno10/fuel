use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::topicmodel::TopicCorpus;

/// LightLDA collapsed Gibbs inference with alternating document- and
/// word-proposal Metropolis-Hastings transitions.
#[derive(Clone, Debug)]
pub struct LightLDA {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
    pub burn_in: usize,
    pub sampling_interval: usize,
    pub mh_steps: usize,
}

#[derive(Clone, Debug)]
pub struct LightLDAResult {
    pub document_topic: Vec<Vec<usize>>,
    pub topic_word: Vec<Vec<usize>>,
    pub topic_totals: Vec<usize>,
    pub assignments: Vec<Vec<usize>>,
    pub mean_document_topic: Vec<Vec<f64>>,
    pub mean_topic_word: Vec<Vec<f64>>,
    pub mean_topic_totals: Vec<f64>,
    pub samples: usize,
}

impl LightLDA {
    pub fn new(topics: usize, iterations: usize, seed: u64) -> Self {
        Self {
            topics,
            alpha: 0.1,
            beta: 0.01,
            iterations,
            seed,
            burn_in: iterations / 2,
            sampling_interval: 1,
            // One document proposal followed by one word proposal.
            mh_steps: 2,
        }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<LightLDAResult, String> {
        let (k, v, d) = (self.topics, corpus.vocabulary_size(), corpus.len());
        if k == 0
            || !self.alpha.is_finite()
            || !self.beta.is_finite()
            || self.alpha <= 0.0
            || self.beta <= 0.0
        {
            return Err("topics, alpha, and beta must be positive".into());
        }
        if self.mh_steps == 0 || self.sampling_interval == 0 || self.burn_in > self.iterations {
            return Err(
                "MH steps and sampling interval must be positive; burn-in cannot exceed sweeps"
                    .into(),
            );
        }
        let mut words = Vec::with_capacity(d);
        for doc in corpus.documents() {
            let mut row = Vec::new();
            for &(word, count) in doc {
                row.extend(std::iter::repeat_n(word, count));
            }
            words.push(row);
        }
        let mut word_tokens = vec![Vec::<(usize, usize)>::new(); v];
        let mut word_position = words.iter().map(|row| vec![0usize; row.len()]).collect::<Vec<_>>();
        for di in 0..d {
            for i in 0..words[di].len() {
                let word = words[di][i];
                word_position[di][i] = word_tokens[word].len();
                word_tokens[word].push((di, i));
            }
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
        let (mut mean_d, mut mean_w, mut mean_k) =
            (vec![vec![0.0; k]; d], vec![vec![0.0; v]; k], vec![0.0; k]);
        let mut samples = 0;
        for sweep in 0..self.iterations {
            for di in 0..d {
                for i in 0..words[di].len() {
                    let word = words[di][i];
                    let mut topic = z[di][i];
                    ndk[di][topic] -= 1;
                    nkw[topic][word] -= 1;
                    nk[topic] -= 1;
                    for step in 0..self.mh_steps {
                        let proposal = if step % 2 == 0 {
                            draw_doc_proposal(&z[di], i, self.alpha, k, &mut rng)
                        } else {
                            draw_word_proposal(
                                &word_tokens[word],
                                word_position[di][i],
                                &z,
                                self.beta,
                                k,
                                &mut rng,
                            )
                        };
                        let ratio = if step % 2 == 0 {
                            word_likelihood(&nkw, &nk, word, proposal, self.beta, v)
                                / word_likelihood(&nkw, &nk, word, topic, self.beta, v)
                        } else {
                            (ndk[di][proposal] as f64 + self.alpha)
                                / (ndk[di][topic] as f64 + self.alpha)
                                * (nk[topic] as f64 + v as f64 * self.beta)
                                / (nk[proposal] as f64 + v as f64 * self.beta)
                        };
                        if rng.random::<f64>() < ratio.min(1.0) {
                            topic = proposal;
                        }
                    }
                    z[di][i] = topic;
                    ndk[di][topic] += 1;
                    nkw[topic][word] += 1;
                    nk[topic] += 1;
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
        Ok(LightLDAResult {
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

fn draw_doc_proposal<R: RngExt + ?Sized>(
    topics: &[usize], current: usize, prior: f64, k: usize, rng: &mut R,
) -> usize {
    let others = topics.len() - 1;
    if rng.random::<f64>() * (others as f64 + k as f64 * prior) < others as f64 {
        let mut position = rng.random_range(0..others);
        if position >= current {
            position += 1;
        }
        topics[position]
    } else {
        rng.random_range(0..k)
    }
}

fn draw_word_proposal<R: RngExt + ?Sized>(
    tokens: &[(usize, usize)], current: usize, assignments: &[Vec<usize>], prior: f64, k: usize,
    rng: &mut R,
) -> usize {
    let others = tokens.len() - 1;
    if rng.random::<f64>() * (others as f64 + k as f64 * prior) < others as f64 {
        let mut position = rng.random_range(0..others);
        if position >= current {
            position += 1;
        }
        let (di, i) = tokens[position];
        assignments[di][i]
    } else {
        rng.random_range(0..k)
    }
}

fn word_likelihood(
    nkw: &[Vec<usize>], nk: &[usize], word: usize, topic: usize, beta: f64, v: usize,
) -> f64 {
    (nkw[topic][word] as f64 + beta) / (nk[topic] as f64 + v as f64 * beta)
}
