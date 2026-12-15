use ndarray::{Array2, ArrayView2};
use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::matrixfactorization::nndsvd::factorization;
use crate::topicmodel::TopicCorpus;

/// Multiplicative-update objective used by non-negative matrix factorization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NnmfVariant {
    /// Generalized Kullback-Leibler divergence.
    #[default]
    KullbackLeibler,
    /// Squared Frobenius reconstruction error.
    Frobenius,
}

/// Initialization strategy for NNMF factors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NnmfInitialization {
    #[default]
    Random,
    /// Non-negative Double Singular Value Decomposition initialization.
    Nndsvd,
}

/// Non-negative matrix factorization using multiplicative updates.
#[derive(Clone, Debug)]
pub struct Nnmf {
    pub components: usize,
    pub iterations: usize,
    pub seed: u64,
    pub variant: NnmfVariant,
    pub initialization: NnmfInitialization,
    /// Lower bound used to avoid zero denominators and reconstruction estimates.
    pub epsilon: f64,
}

/// Factors `data ~= basis * coefficients` produced by [`Nnmf::fit`].
#[derive(Clone, Debug)]
pub struct NnmfResult {
    /// Shape `(rows, components)`.
    pub basis: Array2<f64>,
    /// Shape `(components, columns)`.
    pub coefficients: Array2<f64>,
}

impl Nnmf {
    pub fn new(components: usize, seed: u64) -> Self {
        Self {
            components,
            iterations: 200,
            seed,
            variant: NnmfVariant::KullbackLeibler,
            initialization: NnmfInitialization::Random,
            epsilon: 1e-10,
        }
    }

    /// Factor a non-empty, finite, non-negative matrix.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<NnmfResult, String> {
        let (rows, columns) = data.dim();
        if rows == 0 || columns == 0 {
            return Err("NNMF requires a non-empty input matrix".into());
        }
        if self.components == 0 {
            return Err("NNMF components must be positive".into());
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err("NNMF epsilon must be positive and finite".into());
        }
        if data.iter().any(|&value| !value.is_finite() || value < 0.0) {
            return Err("NNMF input must contain only finite, non-negative values".into());
        }

        let sparse_rows: Vec<Vec<(usize, f64)>> = (0..rows)
            .map(|i| {
                data.row(i)
                    .indexed_iter()
                    .filter_map(|(j, &x)| (x != 0.0).then_some((j, x)))
                    .collect()
            })
            .collect();
        self.fit_rows(&sparse_rows, columns)
    }

    /// Factor a sparse count-valued document-term corpus without densifying the input.
    pub fn fit_corpus(&self, corpus: &TopicCorpus) -> Result<NnmfResult, String> {
        if corpus.is_empty() || corpus.vocabulary_size() == 0 {
            return Err("NNMF requires a non-empty input matrix".into());
        }
        let rows: Vec<Vec<(usize, f64)>> = corpus
            .documents()
            .iter()
            .map(|doc| doc.iter().map(|&(j, count)| (j, count as f64)).collect())
            .collect();
        self.fit_rows(&rows, corpus.vocabulary_size())
    }

    fn fit_rows(&self, data: &[Vec<(usize, f64)>], columns: usize) -> Result<NnmfResult, String> {
        let rows = data.len();
        if rows == 0 || columns == 0 || self.components == 0 {
            return Err("NNMF requires non-empty dimensions and positive components".into());
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err("NNMF epsilon must be positive and finite".into());
        }
        let k = self.components;
        let mut rng = Pcg32::seed_from_u64(self.seed);
        let (mut basis, mut coefficients) = match self.initialization {
            NnmfInitialization::Random => (
                Array2::from_shape_fn((rows, k), |_| rng.random::<f64>() + 0.1),
                Array2::from_shape_fn((k, columns), |_| rng.random::<f64>() + 0.1),
            ),
            NnmfInitialization::Nndsvd => {
                factorization(data, columns, k, self.seed, self.epsilon)?
            }
        };

        for _ in 0..self.iterations {
            match self.variant {
                NnmfVariant::KullbackLeibler => {
                    update_kl(data, &mut basis, &coefficients, self.epsilon);
                    update_kl_coefficients(data, columns, &basis, &mut coefficients, self.epsilon);
                }
                NnmfVariant::Frobenius => {
                    update_frobenius(data, columns, &mut basis, &coefficients, self.epsilon);
                    update_frobenius_coefficients(
                        data,
                        columns,
                        &basis,
                        &mut coefficients,
                        self.epsilon,
                    );
                }
            }
        }

        Ok(NnmfResult { basis, coefficients })
    }
}

fn update_kl(
    data: &[Vec<(usize, f64)>], basis: &mut Array2<f64>, coefficients: &Array2<f64>, eps: f64,
) {
    let rows = data.len();
    let k = basis.ncols();
    let previous = basis.clone();
    for i in 0..rows {
        for component in 0..k {
            let mut numerator = 0.0;
            for &(j, value) in &data[i] {
                let estimate = reconstruction_entry(&previous, coefficients, i, j, eps);
                numerator += coefficients[[component, j]] * value / estimate;
            }
            let denominator = coefficients.row(component).sum();
            basis[[i, component]] *= numerator / denominator.max(eps);
        }
    }
}

fn update_kl_coefficients(
    data: &[Vec<(usize, f64)>], columns: usize, basis: &Array2<f64>,
    coefficients: &mut Array2<f64>, eps: f64,
) {
    let rows = data.len();
    let k = coefficients.nrows();
    let previous = coefficients.clone();
    let mut numerator = Array2::<f64>::zeros((k, columns));
    for i in 0..rows {
        for &(j, value) in &data[i] {
            let estimate = reconstruction_entry(basis, &previous, i, j, eps);
            for component in 0..k {
                numerator[[component, j]] += basis[[i, component]] * value / estimate;
            }
        }
    }
    for component in 0..k {
        for j in 0..columns {
            let mut denominator = 0.0;
            for i in 0..rows {
                denominator += basis[[i, component]];
            }
            coefficients[[component, j]] *= numerator[[component, j]] / denominator.max(eps);
        }
    }
}

fn update_frobenius(
    data: &[Vec<(usize, f64)>], columns: usize, basis: &mut Array2<f64>,
    coefficients: &Array2<f64>, eps: f64,
) {
    let rows = data.len();
    let k = basis.ncols();
    let previous = basis.clone();
    for i in 0..rows {
        for component in 0..k {
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for &(j, value) in &data[i] {
                numerator += value * coefficients[[component, j]];
            }
            for j in 0..columns {
                denominator += reconstruction_entry(&previous, coefficients, i, j, eps)
                    * coefficients[[component, j]];
            }
            basis[[i, component]] *= numerator / denominator.max(eps);
        }
    }
}

fn update_frobenius_coefficients(
    data: &[Vec<(usize, f64)>], columns: usize, basis: &Array2<f64>,
    coefficients: &mut Array2<f64>, eps: f64,
) {
    let rows = data.len();
    let k = coefficients.nrows();
    let previous = coefficients.clone();
    let mut numerator = Array2::<f64>::zeros((k, columns));
    for (i, row) in data.iter().enumerate() {
        for &(j, value) in row {
            for component in 0..k {
                numerator[[component, j]] += basis[[i, component]] * value;
            }
        }
    }
    for component in 0..k {
        for j in 0..columns {
            let mut denominator = 0.0;
            for i in 0..rows {
                denominator +=
                    basis[[i, component]] * reconstruction_entry(basis, &previous, i, j, eps);
            }
            coefficients[[component, j]] *= numerator[[component, j]] / denominator.max(eps);
        }
    }
}

fn reconstruction_entry(
    basis: &Array2<f64>, coefficients: &Array2<f64>, i: usize, j: usize, eps: f64,
) -> f64 {
    basis
        .row(i)
        .iter()
        .zip(coefficients.column(j))
        .map(|(&left, &right)| left * right)
        .sum::<f64>()
        .max(eps)
}
