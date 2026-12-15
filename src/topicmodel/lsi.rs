use crate::math::truncated_svd;
use crate::topicmodel::TopicCorpus;

/// Term weighting used to construct the document-term matrix for LSI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LsiWeighting {
    /// Use the frequencies as supplied by the corpus.
    Raw,
    /// Use term frequency multiplied by smoothed inverse document frequency.
    #[default]
    TfIdf,
}

/// Classic latent semantic indexing using randomized truncated SVD.
#[derive(Clone, Debug)]
pub struct Lsi {
    pub dimensions: usize,
    pub power_iterations: usize,
    pub oversampling: usize,
    pub seed: u64,
    pub weighting: LsiWeighting,
    /// L2-normalize each weighted document row before computing the SVD.
    pub normalize_documents: bool,
}

#[derive(Clone, Debug)]
pub struct LsiResult {
    /// Document coordinates, equal to the left singular vectors times singular values.
    pub document_embeddings: Vec<Vec<f64>>,
    /// Term coordinates, one right singular vector per row.
    pub term_components: Vec<Vec<f64>>,
    pub singular_values: Vec<f64>,
    /// Fraction of input matrix squared Frobenius norm represented by each component.
    pub explained_variance: Vec<f64>,
}

impl Lsi {
    pub fn new(dimensions: usize, seed: u64) -> Self {
        Self {
            dimensions,
            power_iterations: 2,
            oversampling: 10,
            seed,
            weighting: LsiWeighting::TfIdf,
            normalize_documents: false,
        }
    }

    pub fn fit(&self, corpus: &TopicCorpus) -> Result<LsiResult, String> {
        let (d, v) = (corpus.len(), corpus.vocabulary_size());
        if self.dimensions == 0 || self.dimensions > d.min(v) {
            return Err(
                "LSI dimensions must be positive and no larger than min(documents, vocabulary)"
                    .into(),
            );
        }
        if d == 0 || v == 0 {
            return Err("LSI requires a non-empty document-term matrix".into());
        }
        let matrix = weighted_documents(corpus, self.weighting, self.normalize_documents);
        let input_norm_squared: f64 =
            matrix.iter().flat_map(|row| row.iter()).map(|&(_, x)| x * x).sum();
        if !input_norm_squared.is_finite() || input_norm_squared == 0.0 {
            return Err("LSI input matrix must have positive finite norm".into());
        }
        let svd = truncated_svd(
            &matrix,
            v,
            self.dimensions,
            self.oversampling,
            self.power_iterations,
            self.seed,
        )?;
        let explained_variance: Vec<f64> = svd
            .singular_values
            .iter()
            .map(|&value| value * value / input_norm_squared)
            .collect();
        Ok(LsiResult {
            document_embeddings: svd.document_embeddings,
            term_components: svd.term_components,
            singular_values: svd.singular_values,
            explained_variance,
        })
    }
}

fn weighted_documents(
    corpus: &TopicCorpus, weighting: LsiWeighting, normalize_documents: bool,
) -> Vec<Vec<(usize, f64)>> {
    let d = corpus.len();
    let mut document_frequency = vec![0usize; corpus.vocabulary_size()];
    for doc in corpus.documents() {
        for &(word, _) in doc {
            document_frequency[word] += 1;
        }
    }
    corpus
        .documents()
        .iter()
        .map(|doc| {
            let mut row: Vec<(usize, f64)> = doc
                .iter()
                .map(|&(word, count)| {
                    let value = count as f64;
                    let weighted = match weighting {
                        LsiWeighting::Raw => value,
                        LsiWeighting::TfIdf => {
                            value
                                * (((1 + d) as f64 / (1 + document_frequency[word]) as f64).ln()
                                    + 1.0)
                        }
                    };
                    (word, weighted)
                })
                .collect();
            if normalize_documents {
                let norm = row.iter().map(|&(_, value)| value * value).sum::<f64>().sqrt();
                if norm > 0.0 {
                    for (_, value) in &mut row {
                        *value /= norm;
                    }
                }
            }
            row
        })
        .collect()
}
