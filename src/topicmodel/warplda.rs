use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;
use rayon::prelude::*;

use crate::topicmodel::TopicCorpus;

/// WarpLDA's delayed-update, alternating word/document MH algorithm.
#[derive(Clone, Debug)]
pub struct WarpLDA {
    pub topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
    pub burn_in: usize,
    pub sampling_interval: usize,
    /// Number of MH transitions from each phase's proposal distribution.
    pub mh_steps: usize,
}

#[derive(Clone, Debug)]
pub struct WarpLDAResult {
    pub document_topic: Vec<Vec<usize>>,
    pub topic_word: Vec<Vec<usize>>,
    pub topic_totals: Vec<usize>,
    /// Topic assignment of every expanded token in document order.
    pub assignments: Vec<Vec<usize>>,
    /// Mean sufficient statistics over retained MCEM iterations.
    pub mean_document_topic: Vec<Vec<f64>>,
    pub mean_topic_word: Vec<Vec<f64>>,
    pub mean_topic_totals: Vec<f64>,
    pub samples: usize,
}

impl WarpLDA {
    pub fn new(topics: usize, iterations: usize, seed: u64) -> Self {
        Self {
            topics,
            alpha: 0.1,
            beta: 0.01,
            iterations,
            seed,
            burn_in: iterations / 2,
            sampling_interval: 1,
            mh_steps: 1,
        }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<WarpLDAResult, String> {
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

        // Store token assignments once, with index lists for row and column visits.
        let mut words = Vec::with_capacity(d);
        let mut doc_tokens = Vec::with_capacity(d);
        let mut word_tokens = vec![Vec::<usize>::new(); v];
        let mut n_tokens = 0;
        for doc in corpus.documents() {
            let mut dw = Vec::new();
            for &(word, count) in doc {
                for _ in 0..count {
                    let token = n_tokens;
                    n_tokens += 1;
                    dw.push(word);
                    word_tokens[word].push(token);
                }
            }
            words.push(dw);
        }
        let mut offset = 0;
        for doc in &words {
            doc_tokens.push((offset..offset + doc.len()).collect::<Vec<_>>());
            offset += doc.len();
        }
        let mut rng = Pcg32::seed_from_u64(self.seed);
        let mut z: Vec<usize> = (0..n_tokens).map(|_| rng.random_range(0..k)).collect();
        let mut doc_proposals = vec![vec![0usize; self.mh_steps]; n_tokens];
        let mut word_proposals = vec![vec![0usize; self.mh_steps]; n_tokens];
        let mut row_count_scratch = vec![0usize; k];
        let mut touched_topics = Vec::new();

        // Seed both proposal chains from counts in the initial assignment state.
        for di in 0..d {
            fill_row_counts(&doc_tokens[di], &z, &mut row_count_scratch, &mut touched_topics);
            draw_doc_proposals(
                &doc_tokens[di],
                &z,
                &row_count_scratch,
                self.alpha,
                &mut doc_proposals,
                &mut rng,
            );
        }
        for postings in &word_tokens {
            fill_row_counts(postings, &z, &mut row_count_scratch, &mut touched_topics);
            draw_word_proposals(
                postings,
                &z,
                &row_count_scratch,
                self.beta,
                &mut word_proposals,
                &mut rng,
            );
        }

        let mut mean_document_topic = vec![vec![0.0; k]; d];
        let mut mean_topic_word = vec![vec![0.0; v]; k];
        let mut mean_topic_totals = vec![0.0; k];
        let mut samples = 0;

        for sweep in 0..self.iterations {
            // Delayed global topic totals remain fixed across the E-step.
            let topic_totals_snapshot = topic_totals(&z, k);

            // Word phase: accept document proposals using this word's counts,
            // then generate proposals from the updated word-topic counts.
            let word_outputs: Vec<PhaseOutput> = word_tokens
                .par_iter()
                .enumerate()
                .map(|(wi, postings)| {
                    process_word_row(
                        postings,
                        &z,
                        &doc_proposals,
                        self.mh_steps,
                        self.beta,
                        v,
                        &topic_totals_snapshot,
                        self.seed ^ (sweep as u64).rotate_left(17) ^ wi as u64,
                    )
                })
                .collect();
            for output in word_outputs {
                apply_phase_output(output, &mut z, &mut word_proposals);
            }

            // Document phase: accept word proposals using this document's
            // counts, then refresh document proposals for the next word phase.
            let doc_outputs: Vec<PhaseOutput> = doc_tokens
                .par_iter()
                .enumerate()
                .map(|(di, tokens)| {
                    process_doc_row(
                        tokens,
                        &z,
                        &word_proposals,
                        self.mh_steps,
                        self.alpha,
                        self.beta,
                        v,
                        &topic_totals_snapshot,
                        self.seed ^ (sweep as u64).rotate_left(31) ^ di as u64,
                    )
                })
                .collect();
            for output in doc_outputs {
                apply_phase_output(output, &mut z, &mut doc_proposals);
            }

            if sweep >= self.burn_in && (sweep - self.burn_in) % self.sampling_interval == 0 {
                samples += 1;
                add_document_counts(&doc_tokens, &z, &mut mean_document_topic);
                add_word_counts(&word_tokens, &z, &mut mean_topic_word);
                let totals = topic_totals(&z, k);
                for topic in 0..k {
                    mean_topic_totals[topic] += totals[topic] as f64;
                }
            }
        }

        let mut document_topic = vec![vec![0; k]; d];
        for (di, tokens) in doc_tokens.iter().enumerate() {
            for &token in tokens {
                document_topic[di][z[token]] += 1;
            }
        }
        let mut topic_word = vec![vec![0; v]; k];
        for (word, postings) in word_tokens.iter().enumerate() {
            for &token in postings {
                topic_word[z[token]][word] += 1;
            }
        }
        let topic_totals = topic_totals(&z, k);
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
        let mut assignments = Vec::with_capacity(d);
        for tokens in &doc_tokens {
            assignments.push(tokens.iter().map(|&token| z[token]).collect());
        }
        Ok(WarpLDAResult {
            document_topic,
            topic_word,
            topic_totals,
            assignments,
            mean_document_topic,
            mean_topic_word,
            mean_topic_totals,
            samples,
        })
    }
}

fn fill_row_counts(
    tokens: &[usize], assignments: &[usize], counts: &mut [usize], touched: &mut Vec<usize>,
) {
    for topic in touched.drain(..) {
        counts[topic] = 0;
    }
    for &token in tokens {
        let topic = assignments[token];
        if counts[topic] == 0 {
            touched.push(topic);
        }
        counts[topic] += 1;
    }
}

struct PhaseOutput {
    assignments: Vec<(usize, usize)>,
    proposals: Vec<(usize, Vec<usize>)>,
}

fn apply_phase_output(
    output: PhaseOutput, assignments: &mut [usize], proposals: &mut [Vec<usize>],
) {
    for (token, topic) in output.assignments {
        assignments[token] = topic;
    }
    for (token, draws) in output.proposals {
        proposals[token] = draws;
    }
}

fn process_word_row(
    postings: &[usize], assignments: &[usize], old_proposals: &[Vec<usize>], mh_steps: usize,
    beta: f64, vocabulary: usize, totals: &[usize], seed: u64,
) -> PhaseOutput {
    let mut rng = Pcg32::seed_from_u64(seed);
    let mut topics: Vec<usize> = postings.iter().map(|&token| assignments[token]).collect();
    let mut counts = vec![0usize; totals.len()];
    for &topic in &topics {
        counts[topic] += 1;
    }
    for i in 0..postings.len() {
        for &proposal in &old_proposals[postings[i]] {
            let current = topics[i];
            if accept_document_proposal(
                current, proposal, &counts, totals, beta, vocabulary, &mut rng,
            ) {
                counts[current] -= 1;
                counts[proposal] += 1;
                topics[i] = proposal;
            }
        }
    }
    let mut next = Vec::with_capacity(postings.len());
    for _ in postings {
        let mut draws = Vec::with_capacity(mh_steps);
        for _ in 0..mh_steps {
            draws.push(draw_local_proposal(&topics, &counts, beta, &mut rng));
        }
        next.push(draws);
    }
    PhaseOutput {
        assignments: postings.iter().copied().zip(topics).collect(),
        proposals: postings.iter().copied().zip(next).collect(),
    }
}

fn process_doc_row(
    tokens: &[usize], assignments: &[usize], old_proposals: &[Vec<usize>], mh_steps: usize,
    alpha: f64, beta: f64, vocabulary: usize, totals: &[usize], seed: u64,
) -> PhaseOutput {
    let mut rng = Pcg32::seed_from_u64(seed);
    let mut topics: Vec<usize> = tokens.iter().map(|&token| assignments[token]).collect();
    let mut counts = vec![0usize; totals.len()];
    for &topic in &topics {
        counts[topic] += 1;
    }
    for i in 0..tokens.len() {
        for &proposal in &old_proposals[tokens[i]] {
            let current = topics[i];
            if accept_word_proposal(
                current, proposal, &counts, totals, alpha, beta, vocabulary, &mut rng,
            ) {
                counts[current] -= 1;
                counts[proposal] += 1;
                topics[i] = proposal;
            }
        }
    }
    let mut next = Vec::with_capacity(tokens.len());
    for _ in tokens {
        let mut draws = Vec::with_capacity(mh_steps);
        for _ in 0..mh_steps {
            draws.push(draw_local_proposal(&topics, &counts, alpha, &mut rng));
        }
        next.push(draws);
    }
    PhaseOutput {
        assignments: tokens.iter().copied().zip(topics).collect(),
        proposals: tokens.iter().copied().zip(next).collect(),
    }
}

fn draw_local_proposal<R: RngExt + ?Sized>(
    topics: &[usize], counts: &[usize], prior: f64, rng: &mut R,
) -> usize {
    let total = topics.len() as f64 + counts.len() as f64 * prior;
    if rng.random::<f64>() * total < topics.len() as f64 {
        topics[rng.random_range(0..topics.len())]
    } else {
        rng.random_range(0..counts.len())
    }
}

fn topic_totals(assignments: &[usize], topics: usize) -> Vec<usize> {
    let mut totals = vec![0; topics];
    for &topic in assignments {
        totals[topic] += 1;
    }
    totals
}

fn draw_from_counts_plus_prior<R: RngExt + ?Sized>(
    tokens: &[usize], assignments: &[usize], counts: &[usize], prior: f64, rng: &mut R,
) -> usize {
    let count_total = tokens.len();
    let total = count_total as f64 + counts.len() as f64 * prior;
    if rng.random::<f64>() * total < count_total as f64 {
        assignments[tokens[rng.random_range(0..count_total)]]
    } else {
        rng.random_range(0..counts.len())
    }
}

fn draw_doc_proposals<R: RngExt + ?Sized>(
    tokens: &[usize], assignments: &[usize], counts: &[usize], alpha: f64,
    proposals: &mut [Vec<usize>], rng: &mut R,
) {
    for &token in tokens {
        for proposal in &mut proposals[token] {
            *proposal = draw_from_counts_plus_prior(tokens, assignments, counts, alpha, rng);
        }
    }
}

fn draw_word_proposals<R: RngExt + ?Sized>(
    postings: &[usize], assignments: &[usize], counts: &[usize], beta: f64,
    proposals: &mut [Vec<usize>], rng: &mut R,
) {
    for &token in postings {
        for proposal in &mut proposals[token] {
            *proposal = draw_from_counts_plus_prior(postings, assignments, counts, beta, rng);
        }
    }
}

fn accept_document_proposal<R: RngExt + ?Sized>(
    current: usize, proposal: usize, word_counts: &[usize], topic_totals: &[usize], beta: f64,
    vocabulary: usize, rng: &mut R,
) -> bool {
    let ratio = (word_counts[proposal] as f64 + beta) / (word_counts[current] as f64 + beta)
        * (topic_totals[current] as f64 + vocabulary as f64 * beta)
        / (topic_totals[proposal] as f64 + vocabulary as f64 * beta);
    rng.random::<f64>() < ratio.min(1.0)
}

fn accept_word_proposal<R: RngExt + ?Sized>(
    current: usize, proposal: usize, document_counts: &[usize], topic_totals: &[usize], alpha: f64,
    beta: f64, vocabulary: usize, rng: &mut R,
) -> bool {
    let ratio = (document_counts[proposal] as f64 + alpha)
        / (document_counts[current] as f64 + alpha)
        * (topic_totals[current] as f64 + vocabulary as f64 * beta)
        / (topic_totals[proposal] as f64 + vocabulary as f64 * beta);
    rng.random::<f64>() < ratio.min(1.0)
}

fn add_document_counts(tokens_by_doc: &[Vec<usize>], z: &[usize], output: &mut [Vec<f64>]) {
    for (di, tokens) in tokens_by_doc.iter().enumerate() {
        for &token in tokens {
            output[di][z[token]] += 1.0;
        }
    }
}

fn add_word_counts(tokens_by_word: &[Vec<usize>], z: &[usize], output: &mut [Vec<f64>]) {
    for (word, tokens) in tokens_by_word.iter().enumerate() {
        for &token in tokens {
            output[z[token]][word] += 1.0;
        }
    }
}
