use ndarray::Array2;

use crate::math::truncated_svd;
use crate::topicmodel::TopicCorpus;

/// Standalone non-negative double singular value decomposition.
#[derive(Clone, Debug)]
pub struct Nndsvd {
    pub components: usize,
    pub seed: u64,
    /// Lower bound used when normalizing singular vectors.
    pub epsilon: f64,
}

/// Non-negative low-rank factors returned by [`Nndsvd::fit_corpus`].
#[derive(Clone, Debug)]
pub struct NndsvdResult {
    /// Shape `(documents, components)`.
    pub basis: Array2<f64>,
    /// Shape `(components, terms)`.
    pub coefficients: Array2<f64>,
}

impl Nndsvd {
    pub fn new(components: usize, seed: u64) -> Self { Self { components, seed, epsilon: 1e-10 } }

    /// Factor a sparse count-valued document-term corpus without densifying it.
    pub fn fit_corpus(&self, corpus: &TopicCorpus) -> Result<NndsvdResult, String> {
        if corpus.is_empty() || corpus.vocabulary_size() == 0 {
            return Err("NNDSVD requires a non-empty input matrix".into());
        }
        if self.components == 0 || self.components > corpus.len().min(corpus.vocabulary_size()) {
            return Err(
                "NNDSVD components must be positive and no larger than min(rows, columns)".into()
            );
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err("NNDSVD epsilon must be positive and finite".into());
        }
        let rows: Vec<Vec<(usize, f64)>> = corpus
            .documents()
            .iter()
            .map(|doc| doc.iter().map(|&(term, count)| (term, count as f64)).collect())
            .collect();
        let (basis, coefficients) =
            factorization(&rows, corpus.vocabulary_size(), self.components, self.seed, self.epsilon)?;
        Ok(NndsvdResult { basis, coefficients })
    }
}

/// Decompose a sparse non-negative integer matrix into non-negative factors.
///
/// Computes a truncated SVD and splits each singular triplet into non-negative
/// left and right factors, keeping the sign split that best approximates the
/// component.
pub(crate) fn factorization(
    data: &[Vec<(usize, f64)>], columns: usize, components: usize, seed: u64, eps: f64,
) -> Result<(Array2<f64>, Array2<f64>), String> {
    let mut entries = Vec::new();
    for row in data {
        let mut normalized = Vec::with_capacity(row.len());
        for &(word, count) in row {
            if count.fract() != 0.0 || count < 0.0 || count > usize::MAX as f64 {
                return Err("NNDSVD requires non-negative integer input".into());
            }
            if count > 0.0 {
                normalized.push((word, count as usize));
            }
        }
        entries.push(normalized);
    }
    if components > data.len().min(columns) {
        return Err("NNDSVD components must not exceed min(rows, columns)".into());
    }
    let sparse: Vec<Vec<(usize, f64)>> = entries
        .iter()
        .map(|row| row.iter().map(|&(word, count)| (word, count as f64)).collect())
        .collect();
    let svd = truncated_svd(&sparse, columns, components, 10, 2, seed)?;
    let (rows, _) = (data.len(), columns);
    let mut basis = Array2::zeros((rows, components));
    let mut coefficients = Array2::zeros((components, columns));
    for component in 0..components {
        let sigma = svd.singular_values[component];
        let mut left = svd
            .document_embeddings
            .iter()
            .map(|r| r[component] / sigma.max(eps))
            .collect::<Vec<_>>();
        let mut right = svd.term_components[component].clone();
        if component == 0 {
            for x in &mut left {
                *x = x.abs();
            }
            for x in &mut right {
                *x = x.abs();
            }
            let left_norm = left.iter().map(|x| x * x).sum::<f64>().sqrt().max(eps);
            let right_norm = right.iter().map(|x| x * x).sum::<f64>().sqrt().max(eps);
            for (i, x) in left.iter().enumerate() {
                basis[[i, component]] = x * (sigma * left_norm / right_norm).sqrt() / left_norm;
            }
            for (j, x) in right.iter().enumerate() {
                coefficients[[component, j]] =
                    x * (sigma * right_norm / left_norm).sqrt() / right_norm;
            }
            continue;
        }
        let mut left_pos = left.iter().map(|x| x.max(0.0)).collect::<Vec<_>>();
        let mut left_neg = left.iter().map(|x| (-x).max(0.0)).collect::<Vec<_>>();
        let mut right_pos = right.iter().map(|x| x.max(0.0)).collect::<Vec<_>>();
        let mut right_neg = right.iter().map(|x| (-x).max(0.0)).collect::<Vec<_>>();
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (ln, rn, l, r) =
            if norm(&left_pos) * norm(&right_pos) >= norm(&left_neg) * norm(&right_neg) {
                (norm(&left_pos), norm(&right_pos), &mut left_pos, &mut right_pos)
            } else {
                (norm(&left_neg), norm(&right_neg), &mut left_neg, &mut right_neg)
            };
        let scale = (sigma * ln * rn).sqrt();
        for (i, x) in l.iter().enumerate() {
            basis[[i, component]] = x * scale / ln.max(eps);
        }
        for (j, x) in r.iter().enumerate() {
            coefficients[[component, j]] = x * scale / rn.max(eps);
        }
    }
    Ok((basis, coefficients))
}
