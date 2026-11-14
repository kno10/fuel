use std::collections::BTreeMap;

use num_traits::PrimInt;

pub(super) fn validate_data_labels<L: PrimInt>(
    data: &[Vec<f64>], labels: &[L],
) -> Result<(), String> {
    if data.is_empty() {
        return Err("density-based validation requires non-empty data".into());
    }
    if data.len() != labels.len() {
        return Err("dataset size differs from label size".into());
    }
    let dims = data[0].len();
    if dims == 0 || data.iter().any(|point| point.len() != dims) {
        return Err("data must have a consistent, non-zero number of dimensions".into());
    }
    if data.iter().flatten().any(|value| !value.is_finite()) {
        return Err("data must contain only finite values".into());
    }
    Ok(())
}

pub(super) fn groups<L: PrimInt>(
    labels: &[L], noise_label: Option<L>,
) -> Vec<(L, Vec<usize>)> {
    let mut grouped = BTreeMap::<L, Vec<usize>>::new();
    for (i, &label) in labels.iter().enumerate() {
        if noise_label != Some(label) {
            grouped.entry(label).or_default().push(i);
        }
    }
    grouped.into_iter().collect()
}

#[inline]
pub(super) fn euclidean(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}

pub(super) fn distance_matrix(data: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = data.len();
    let mut distances = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = euclidean(&data[i], &data[j]);
            distances[i][j] = d;
            distances[j][i] = d;
        }
    }
    distances
}

pub(super) fn nearest_neighbors(distances: &[Vec<f64>], k: usize) -> Vec<Vec<usize>> {
    (0..distances.len())
        .map(|i| {
            let mut indices: Vec<usize> = (0..distances.len()).filter(|&j| j != i).collect();
            indices.sort_unstable_by(|&a, &b| {
                distances[i][a].total_cmp(&distances[i][b]).then_with(|| a.cmp(&b))
            });
            indices.truncate(k.min(indices.len()));
            indices
        })
        .collect()
}

