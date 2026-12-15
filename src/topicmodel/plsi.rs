use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::topicmodel::TopicCorpus;

/// Probabilistic Latent Semantic Indexing trained by maximum-likelihood EM.
#[derive(Clone, Debug)]
pub struct Plsi {
    pub topics: usize,
    pub iterations: usize,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct PlsiResult {
    /// Document-topic mixture probabilities.
    pub document_topic: Vec<Vec<f64>>,
    /// Topic-word probabilities.
    pub topic_word: Vec<Vec<f64>>,
    /// Expected topic token counts under the final E-step.
    pub topic_totals: Vec<f64>,
    /// Per unique document-word pair posterior topic probabilities.
    pub assignments: Vec<Vec<Vec<f64>>>,
    pub log_likelihood: f64,
}

impl Plsi {
    pub fn new(topics: usize, iterations: usize, seed: u64) -> Self {
        Self { topics, iterations, seed }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<PlsiResult, String> {
        let (k, v, d) = (self.topics, corpus.vocabulary_size(), corpus.len());
        if k == 0 {
            return Err("topics must be positive".into());
        }
        let mut rng = Pcg32::seed_from_u64(self.seed);
        let mut theta = vec![vec![0.0; k]; d];
        let mut phi = vec![vec![0.0; v]; k];
        for row in &mut theta {
            random_simplex(row, &mut rng);
        }
        for row in &mut phi {
            random_simplex(row, &mut rng);
        }
        let mut assignments: Vec<Vec<Vec<f64>>> =
            corpus.documents().iter().map(|doc| vec![vec![1.0 / k as f64; k]; doc.len()]).collect();
        let mut nk = vec![0.0; k];
        let mut nkw = vec![vec![0.0; v]; k];
        for _ in 0..self.iterations {
            let mut document_counts = vec![vec![0.0; k]; d];
            nkw.iter_mut().for_each(|row| row.fill(0.0));
            for (di, doc) in corpus.documents().iter().enumerate() {
                for (wi, &(word, count)) in doc.iter().enumerate() {
                    let mut total = 0.0;
                    for topic in 0..k {
                        let mass = theta[di][topic] * phi[topic][word];
                        assignments[di][wi][topic] = mass;
                        total += mass;
                    }
                    if total <= 0.0 || !total.is_finite() {
                        return Err("pLSI E-step produced invalid probabilities".into());
                    }
                    for topic in 0..k {
                        let probability = assignments[di][wi][topic] / total;
                        assignments[di][wi][topic] = probability;
                        let mass = count as f64 * probability;
                        document_counts[di][topic] += mass;
                        nkw[topic][word] += mass;
                    }
                }
            }
            nk = nkw.iter().map(|row| row.iter().sum()).collect();
            for di in 0..d {
                let length: f64 = document_counts[di].iter().sum();
                if length > 0.0 {
                    for topic in 0..k {
                        theta[di][topic] = document_counts[di][topic] / length;
                    }
                }
            }
            for topic in 0..k {
                if nk[topic] > 0.0 {
                    for word in 0..v {
                        phi[topic][word] = nkw[topic][word] / nk[topic];
                    }
                }
            }
        }
        let mut ll = 0.0;
        nkw.iter_mut().for_each(|row| row.fill(0.0));
        for (di, doc) in corpus.documents().iter().enumerate() {
            for (wi, &(word, count)) in doc.iter().enumerate() {
                let mut total = 0.0;
                for topic in 0..k {
                    let mass = theta[di][topic] * phi[topic][word];
                    assignments[di][wi][topic] = mass;
                    total += mass;
                }
                if total <= 0.0 || !total.is_finite() {
                    return Err("pLSI E-step produced invalid probabilities".into());
                }
                ll += count as f64 * total.ln();
                for topic in 0..k {
                    let probability = assignments[di][wi][topic] / total;
                    assignments[di][wi][topic] = probability;
                    nkw[topic][word] += count as f64 * probability;
                }
            }
        }
        nk = nkw.iter().map(|row| row.iter().sum()).collect();
        Ok(PlsiResult {
            document_topic: theta,
            topic_word: phi,
            topic_totals: nk,
            assignments,
            log_likelihood: ll,
        })
    }
}

fn random_simplex<R: RngExt + ?Sized>(values: &mut [f64], rng: &mut R) {
    let mut total = 0.0;
    for value in values.iter_mut() {
        *value = rng.random::<f64>();
        total += *value;
    }
    if total == 0.0 {
        values.fill(1.0 / values.len() as f64);
    } else {
        for value in values {
            *value /= total;
        }
    }
}
