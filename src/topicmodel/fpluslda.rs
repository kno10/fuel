use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::topicmodel::TopicCorpus;

/// F+LDA exact collapsed Gibbs sampling with an F+ tree.
#[derive(Clone, Debug)]
pub struct FPlusLDA {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
    pub burn_in: usize,
    pub sampling_interval: usize,
}

#[derive(Clone, Debug)]
pub struct FPlusLDAResult {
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

impl FPlusLDA {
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

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<FPlusLDAResult, String> {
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
        let mut tokens_by_word = vec![Vec::<(usize, usize)>::new(); v];
        for (di, doc) in corpus.documents().iter().enumerate() {
            let mut row = Vec::new();
            for &(word, count) in doc {
                for _ in 0..count {
                    let ti = row.len();
                    row.push(word);
                    tokens_by_word[word].push((di, ti));
                }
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
        let mut active = vec![Vec::<usize>::new(); d];
        for di in 0..d {
            for t in 0..k {
                if ndk[di][t] > 0 {
                    active[di].push(t);
                }
            }
        }
        // The F+ tree holds the dense smoothing component. During a word
        // block, add that word's counts, then remove them afterwards.
        let mut tree = FenwickTree::new(
            (0..k).map(|t| self.beta / (nk[t] as f64 + v as f64 * self.beta)).collect(),
        );
        let mut active_word = vec![Vec::<usize>::new(); v];
        for word in 0..v {
            for topic in 0..k {
                if nkw[topic][word] > 0 {
                    active_word[word].push(topic);
                }
            }
        }
        let (mut mean_d, mut mean_w, mut mean_k) =
            (vec![vec![0.0; k]; d], vec![vec![0.0; v]; k], vec![0.0; k]);
        let mut samples = 0;
        for sweep in 0..self.iterations {
            // F+LDA visits tokens word by word and reuses the dense tree.
            for word in 0..v {
                for &topic in &active_word[word] {
                    tree.set(topic, likelihood(&nkw, &nk, word, topic, self.beta, v));
                }
                for &(di, ti) in &tokens_by_word[word] {
                    let old = z[di][ti];
                    ndk[di][old] -= 1;
                    nkw[old][word] -= 1;
                    nk[old] -= 1;
                    if ndk[di][old] == 0 {
                        remove_topic(&mut active[di], old);
                    }
                    if nkw[old][word] == 0 {
                        remove_topic(&mut active_word[word], old);
                    }
                    tree.set(old, likelihood(&nkw, &nk, word, old, self.beta, v));
                    let sparse_mass: f64 = active[di]
                        .iter()
                        .map(|&t| ndk[di][t] as f64 * likelihood(&nkw, &nk, word, t, self.beta, v))
                        .sum();
                    let dense_mass = self.alpha * tree.total;
                    let mut draw = rng.random::<f64>() * (sparse_mass + dense_mass);
                    let selected = if draw < sparse_mass {
                        let mut selected =
                            *active[di].last().expect("positive sparse mass has active topics");
                        for &t in &active[di] {
                            draw -=
                                ndk[di][t] as f64 * likelihood(&nkw, &nk, word, t, self.beta, v);
                            if draw < 0.0 {
                                selected = t;
                                break;
                            }
                        }
                        selected
                    } else {
                        draw -= sparse_mass;
                        tree.sample(draw / self.alpha)
                    };
                    z[di][ti] = selected;
                    if ndk[di][selected] == 0 {
                        active[di].push(selected);
                    }
                    ndk[di][selected] += 1;
                    let was_empty = nkw[selected][word] == 0;
                    nkw[selected][word] += 1;
                    nk[selected] += 1;
                    if was_empty {
                        active_word[word].push(selected);
                    }
                    tree.set(selected, likelihood(&nkw, &nk, word, selected, self.beta, v));
                }
                for &topic in &active_word[word] {
                    tree.set(topic, self.beta / (nk[topic] as f64 + v as f64 * self.beta));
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
        Ok(FPlusLDAResult {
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

fn likelihood(
    nkw: &[Vec<usize>], nk: &[usize], word: usize, topic: usize, beta: f64, v: usize,
) -> f64 {
    (nkw[topic][word] as f64 + beta) / (nk[topic] as f64 + v as f64 * beta)
}
fn remove_topic(active: &mut Vec<usize>, topic: usize) {
    let i = active.iter().position(|&t| t == topic).expect("active topic exists");
    active.swap_remove(i);
}
