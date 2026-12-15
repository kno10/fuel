//! Randomized truncated SVD for sparse row-major matrices.
//!
//! Each row of the matrix is a list of `(column_index, value)` pairs with
//! unique indices. Used by LSI and NNDSVD.

use ndarray::Array2;
use ndarray_linalg::SVD;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use rand_pcg::Pcg32;

/// Result of [`truncated_svd`].
#[derive(Clone, Debug)]
pub struct TruncatedSvd {
    /// Document embeddings, left singular vectors times singular values.
    /// Shape `(rows, dimensions)`.
    pub document_embeddings: Vec<Vec<f64>>,
    /// Right singular vectors, one row per component. Shape `(dimensions, columns)`.
    pub term_components: Vec<Vec<f64>>,
    /// Singular values, in descending order.
    pub singular_values: Vec<f64>,
}

/// Compute the leading `dimensions` singular triples of a sparse matrix.
///
/// Uses randomized range finding with `power_iterations` power iterations and
/// `oversampling` extra components, followed by a dense SVD of the small
/// projected matrix.
pub fn truncated_svd(
    matrix: &[Vec<(usize, f64)>], columns: usize, dimensions: usize, oversampling: usize,
    power_iterations: usize, seed: u64,
) -> Result<TruncatedSvd, String> {
    let rows = matrix.len();
    if rows == 0 || columns == 0 {
        return Err("truncated SVD requires a non-empty matrix".into());
    }
    if dimensions == 0 || dimensions > rows.min(columns) {
        return Err("dimensions must be positive and no larger than min(rows, columns)".into());
    }
    let input_norm_squared: f64 = matrix.iter().flat_map(|row| row.iter()).map(|&(_, x)| x * x).sum();
    if !input_norm_squared.is_finite() || input_norm_squared == 0.0 {
        return Err("truncated SVD input matrix must have positive finite norm".into());
    }
    let width = dimensions.saturating_add(oversampling).min(rows.min(columns));
    let mut rng = Pcg32::seed_from_u64(seed);
    let mut omega = vec![vec![0.0; width]; columns];
    for row in &mut omega {
        for x in row {
            *x = StandardNormal.sample(&mut rng);
        }
    }
    let mut q = multiply_documents(matrix, &omega, rows, width);
    orthonormalize(&mut q);
    for _ in 0..power_iterations {
        let mut z = multiply_transpose(matrix, &q, columns, width);
        orthonormalize(&mut z);
        q = multiply_documents(matrix, &z, rows, width);
        orthonormalize(&mut q);
    }
    let mut b = vec![vec![0.0; columns]; width];
    for (di, row) in matrix.iter().enumerate() {
        for &(word, value) in row {
            for component in 0..width {
                b[component][word] += q[di][component] * value;
            }
        }
    }
    let flat: Vec<f64> = b.into_iter().flatten().collect();
    let small = Array2::from_shape_vec((width, columns), flat).map_err(|error| error.to_string())?;
    let (u, singular, vt) = small.svd(true, true).map_err(|error| format!("truncated SVD failed: {error}"))?;
    let u = u.ok_or_else(|| "truncated SVD did not return left singular vectors".to_owned())?;
    let vt = vt.ok_or_else(|| "truncated SVD did not return right singular vectors".to_owned())?;
    let rank = dimensions.min(singular.len());
    let mut document_embeddings = vec![vec![0.0; rank]; rows];
    let mut term_components = vec![vec![0.0; columns]; rank];
    let mut singular_values = Vec::with_capacity(rank);
    for component in 0..rank {
        let value = singular[component];
        singular_values.push(value);
        for di in 0..rows {
            document_embeddings[di][component] =
                (0..width).map(|j| q[di][j] * u[[j, component]]).sum::<f64>() * value;
        }
        for word in 0..columns {
            term_components[component][word] = vt[[component, word]];
        }
    }
    Ok(TruncatedSvd { document_embeddings, term_components, singular_values })
}

fn multiply_documents(
    matrix: &[Vec<(usize, f64)>], right: &[Vec<f64>], rows: usize, columns: usize,
) -> Vec<Vec<f64>> {
    let mut output = vec![vec![0.0; columns]; rows];
    for (row, entries) in matrix.iter().enumerate() {
        for &(word, value) in entries {
            for j in 0..columns {
                output[row][j] += value * right[word][j];
            }
        }
    }
    output
}

fn multiply_transpose(
    matrix: &[Vec<(usize, f64)>], right: &[Vec<f64>], rows: usize, columns: usize,
) -> Vec<Vec<f64>> {
    let mut output = vec![vec![0.0; columns]; rows];
    for (di, entries) in matrix.iter().enumerate() {
        for &(word, value) in entries {
            for j in 0..columns {
                output[word][j] += value * right[di][j];
            }
        }
    }
    output
}

fn orthonormalize(matrix: &mut [Vec<f64>]) {
    if matrix.is_empty() {
        return;
    }
    let columns = matrix[0].len();
    for column in 0..columns {
        for prior in 0..column {
            let projection: f64 = matrix.iter().map(|row| row[column] * row[prior]).sum();
            for row in matrix.iter_mut() {
                row[column] -= projection * row[prior];
            }
        }
        let norm = matrix.iter().map(|row| row[column] * row[column]).sum::<f64>().sqrt();
        if norm > f64::EPSILON {
            for row in matrix.iter_mut() {
                row[column] /= norm;
            }
        }
    }
}
