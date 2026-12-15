use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::topicmodel::{TopicCorpus, TopicSampler, WalkerAliasSampler};

/// AliasLDA collapsed Gibbs inference with an exact sparse document term,
/// cached word proposals, and Metropolis-Hastings correction.
#[derive(Clone, Debug)]
pub struct AliasLDA {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
    pub burn_in: usize,
    pub sampling_interval: usize,
    pub mh_steps: usize,
    /// Rebuild cached word proposals after this many complete sweeps.
    pub proposal_refresh_interval: usize,
}

#[derive(Clone, Debug)]
pub struct AliasLDAResult {
    pub document_topic: Vec<Vec<usize>>,
    pub topic_word: Vec<Vec<usize>>,
    pub topic_totals: Vec<usize>,
    pub assignments: Vec<Vec<usize>>,
    pub mean_document_topic: Vec<Vec<f64>>,
    pub mean_topic_word: Vec<Vec<f64>>,
    pub mean_topic_totals: Vec<f64>,
    pub samples: usize,
}

impl AliasLDA {
    pub fn new(topics: usize, iterations: usize, seed: u64) -> Self {
        Self {
            topics,
            alpha: 0.1,
            beta: 0.01,
            iterations,
            seed,
            burn_in: iterations / 2,
            sampling_interval: 1,
            mh_steps: 2,
            proposal_refresh_interval: 1,
        }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<AliasLDAResult, String> {
        let (k, v, d) = (self.topics, corpus.vocabulary_size(), corpus.len());
        if k == 0
            || !self.alpha.is_finite()
            || !self.beta.is_finite()
            || self.alpha <= 0.0
            || self.beta <= 0.0
        {
            return Err("topics, alpha, and beta must be positive".into());
        }
        if self.mh_steps == 0
            || self.proposal_refresh_interval == 0
            || self.sampling_interval == 0
            || self.burn_in > self.iterations
        {
            return Err("MH steps, refresh interval, and sampling interval must be positive; burn-in cannot exceed sweeps".into());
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
        let (mut aliases, mut stale) = build_word_proposals(&nkw, &nk, self.beta, v);
        let (mut mean_d, mut mean_w, mut mean_k) =
            (vec![vec![0.0; k]; d], vec![vec![0.0; v]; k], vec![0.0; k]);
        let mut active_by_doc = vec![Vec::<usize>::new(); d];
        for di in 0..d {
            for t in 0..k {
                if ndk[di][t] > 0 {
                    active_by_doc[di].push(t);
                }
            }
        }
        let mut samples = 0;
        for sweep in 0..self.iterations {
            for di in 0..d {
                for i in 0..words[di].len() {
                    let word = words[di][i];
                    let mut topic = z[di][i];
                    ndk[di][topic] -= 1;
                    nkw[topic][word] -= 1;
                    nk[topic] -= 1;
                    if ndk[di][topic] == 0 {
                        remove_topic(&mut active_by_doc[di], topic);
                    }
                    let sparse_mass: f64 = active_by_doc[di]
                        .iter()
                        .map(|&t| ndk[di][t] as f64 * likelihood(&nkw, &nk, word, t, self.beta, v))
                        .sum();
                    for _ in 0..self.mh_steps {
                        let mass = sparse_mass + self.alpha;
                        let proposal = if rng.random::<f64>() * mass < sparse_mass {
                            draw_sparse_doc(
                                &active_by_doc[di],
                                &ndk[di],
                                &nkw,
                                &nk,
                                word,
                                self.beta,
                                v,
                                sparse_mass,
                                &mut rng,
                            )
                        } else {
                            aliases[word].sample(topic, &mut rng)
                        };
                        let current_target = (ndk[di][topic] as f64 + self.alpha)
                            * likelihood(&nkw, &nk, word, topic, self.beta, v);
                        let proposal_target = (ndk[di][proposal] as f64 + self.alpha)
                            * likelihood(&nkw, &nk, word, proposal, self.beta, v);
                        let q_current = (ndk[di][topic] as f64
                            * likelihood(&nkw, &nk, word, topic, self.beta, v)
                            + self.alpha * stale[word][topic])
                            / mass;
                        let q_proposal = (ndk[di][proposal] as f64
                            * likelihood(&nkw, &nk, word, proposal, self.beta, v)
                            + self.alpha * stale[word][proposal])
                            / mass;
                        if q_current > 0.0
                            && rng.random::<f64>()
                                < (proposal_target * q_current / (current_target * q_proposal))
                                    .min(1.0)
                        {
                            topic = proposal;
                        }
                    }
                    z[di][i] = topic;
                    if ndk[di][topic] == 0 {
                        active_by_doc[di].push(topic);
                    }
                    ndk[di][topic] += 1;
                    nkw[topic][word] += 1;
                    nk[topic] += 1;
                }
            }
            if (sweep + 1) % self.proposal_refresh_interval == 0 {
                (aliases, stale) = build_word_proposals(&nkw, &nk, self.beta, v);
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
        Ok(AliasLDAResult {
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

fn build_word_proposals(
    nkw: &[Vec<usize>], nk: &[usize], beta: f64, v: usize,
) -> (Vec<WalkerAliasSampler>, Vec<Vec<f64>>) {
    let k = nk.len();
    let mut aliases = Vec::with_capacity(v);
    let mut probabilities = Vec::with_capacity(v);
    for word in 0..v {
        let weights: Vec<f64> = (0..k).map(|t| likelihood(nkw, nk, word, t, beta, v)).collect();
        let total: f64 = weights.iter().sum();
        let mut alias = WalkerAliasSampler::default();
        alias.prepare(&weights).expect("positive smoothed word proposal");
        probabilities.push(weights.into_iter().map(|x| x / total).collect());
        aliases.push(alias);
    }
    (aliases, probabilities)
}

fn likelihood(
    nkw: &[Vec<usize>], nk: &[usize], word: usize, topic: usize, beta: f64, v: usize,
) -> f64 {
    (nkw[topic][word] as f64 + beta) / (nk[topic] as f64 + v as f64 * beta)
}

fn draw_sparse_doc<R: RngExt + ?Sized>(
    active: &[usize], ndk: &[usize], nkw: &[Vec<usize>], nk: &[usize], word: usize, beta: f64,
    v: usize, total: f64, rng: &mut R,
) -> usize {
    let mut draw = rng.random::<f64>() * total;
    for &topic in active {
        draw -= ndk[topic] as f64 * likelihood(nkw, nk, word, topic, beta, v);
        if draw < 0.0 {
            return topic;
        }
    }
    *active.last().expect("positive sparse document proposal")
}

fn remove_topic(active: &mut Vec<usize>, topic: usize) {
    let position = active.iter().position(|&t| t == topic).expect("active topic exists");
    active.swap_remove(position);
}
