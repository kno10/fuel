use num_traits::PrimInt;

use super::common::{distance_matrix, groups, nearest_neighbors, validate_data_labels};

/// CVDD (cluster validity based on density-involved distance).
/// Larger values are preferred. This uses the original DISCO implementation's
/// neighborhood-density and compactness definitions, with a shortest-path
/// closure for connectivity distances.
pub fn cvdd<L: PrimInt>(
    data: &[Vec<f64>], labels: &[L], n_neighbors: usize,
) -> Result<f64, String> {
    validate_data_labels(data, labels)?;
    if n_neighbors == 0 || n_neighbors >= data.len() {
        return Err("CVDD n_neighbors must be in 1..data.len()".into());
    }
    let clusters = groups(labels, None);
    if clusters.len() < 2 {
        return Ok(0.0);
    }
    let n = data.len();
    let distance = distance_matrix(data);
    let neighbors = nearest_neighbors(&distance, n_neighbors);
    let density: Vec<f64> = (0..n)
        .map(|i| neighbors[i].iter().map(|&j| distance[i][j]).sum::<f64>() / n_neighbors as f64)
        .collect();
    let max_density = density.iter().copied().fold(0.0, f64::max);
    if max_density == 0.0 {
        return Ok(0.0);
    }

    let mut connectivity = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let relative = if density[j] == 0.0 {
                if density[i] == 0.0 { 0.0 } else { f64::INFINITY }
            } else {
                density[i] / density[j]
            };
            let reciprocal = if density[i] == 0.0 {
                if density[j] == 0.0 { 0.0 } else { f64::INFINITY }
            } else {
                density[j] / density[i]
            };
            let relative_factor = 1.0 - (-(relative + reciprocal - 2.0).abs()).exp();
            let directly_reachable = distance[i][j] + (density[i] + density[j]) * relative_factor;
            connectivity[i][j] = directly_reachable;
        }
    }
    // Shortest-path connectivity closure (Floyd-Warshall).
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                let through = connectivity[i][k] + connectivity[k][j];
                if through < connectivity[i][j] {
                    connectivity[i][j] = through;
                }
            }
        }
    }
    let normalized: Vec<f64> = density.iter().map(|d| d / max_density).collect();
    let involved: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| connectivity[i][j] * (normalized[i] * normalized[j]).sqrt())
                .collect()
        })
        .collect();

    let mut total_separation = 0.0;
    let mut total_compactness = 0.0;
    for (_, members) in clusters {
        let mut separation = f64::INFINITY;
        for &i in &members {
            for j in 0..n {
                if !members.contains(&j) {
                    separation = separation.min(involved[i][j]);
                }
            }
        }
        if separation.is_finite() {
            total_separation += separation;
        }

        let mut path_coefficients = Vec::with_capacity(members.len());
        for &i in &members {
            let row: Vec<f64> = members.iter().map(|&j| distance[i][j]).collect();
            let mean = row.iter().sum::<f64>() / row.len() as f64;
            if mean == 0.0 {
                path_coefficients.push(0.0);
                continue;
            }
            let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / row.len() as f64;
            path_coefficients.push(variance.sqrt() / mean);
        }
        let mean = path_coefficients.iter().sum::<f64>() / path_coefficients.len() as f64;
        let variance = path_coefficients.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
            / path_coefficients.len() as f64;
        total_compactness += (variance.sqrt() / path_coefficients.len() as f64) * mean;
    }
    Ok(if total_compactness == 0.0 { 0.0 } else { total_separation / total_compactness })
}

