use num_traits::PrimInt;

use super::common::{distance_matrix, groups, nearest_neighbors, validate_data_labels};

/// CVNN (cluster validity index based on nearest neighbors).
///
/// This ports the DISCO implementation: compactness is the sum of within-
/// cluster mean pairwise distances; separation is the maximum within-cluster
/// kNN-distance average. Smaller values are preferred.
pub fn cvnn<L: PrimInt>(
    data: &[Vec<f64>], labels: &[L], k: usize, noise_label: Option<L>,
) -> Result<f64, String> {
    validate_data_labels(data, labels)?;
    if k == 0 || k >= data.len() {
        return Err("CVNN k must be in 1..data.len()".into());
    }
    let clusters = groups(labels, noise_label);
    if clusters.is_empty() {
        return Ok(0.0);
    }
    let distances = distance_matrix(data);
    let neighbors = nearest_neighbors(&distances, k);
    let mut compactness = 0.0;
    let mut separation = 0.0_f64;
    for (_, members) in clusters {
        if members.is_empty() {
            continue;
        }
        if members.len() > 1 {
            let mut pair_sum = 0.0;
            let mut pairs = 0usize;
            for (i, &a) in members.iter().enumerate() {
                for &b in members.iter().skip(i + 1) {
                    pair_sum += distances[a][b];
                    pairs += 1;
                }
            }
            compactness += pair_sum / pairs as f64;
        }

        let member_set: std::collections::BTreeSet<usize> = members.iter().copied().collect();
        let within_knn_distance: f64 = members
            .iter()
            .map(|&point| {
                neighbors[point]
                    .iter()
                    .filter(|&&neighbor| member_set.contains(&neighbor))
                    .map(|&neighbor| distances[point][neighbor])
                    .sum::<f64>()
            })
            .sum::<f64>()
            / (members.len() * k) as f64;
        separation = separation.max(within_knn_distance);
    }
    Ok(compactness + separation)
}

