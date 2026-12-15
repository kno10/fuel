use std::collections::BTreeMap;

use num_traits::PrimInt;

use crate::cluster::coresg::CoreSG;
use crate::cluster::hdbscan::{HdbscanHierarchy, boruvka_searchers_hdbscan};
use crate::{DistanceData, Float, KnnSearch, PrioritySearcherFactory, VectorData};

/// Per-point DISCO scores and their mean. Higher values indicate better
/// cluster assignments; scores lie in `[-1, 1]`.
#[derive(Debug, Clone)]
pub struct DiscoStats<F: Float> {
    pub mean: F,
    pub values: Vec<F>,
}

/// Compute DISCO from a kNN searcher and vector data.
///
/// The searcher builds the mutual-reachability hierarchy used by DISCO. Pass
/// `Some(label)` to identify noise points, or `None` when every label denotes
/// a cluster. `min_points` follows DBSCAN/HDBSCAN convention and must be at
/// least two.
pub fn disco<'a, S, D, F, L>(
    tree: &'a S, data: &'a D, labels: &[L], min_points: usize, noise_label: Option<L>,
) -> Result<DiscoStats<F>, String>
where
    F: Float + 'a,
    L: PrimInt,
    D: DistanceData<F> + VectorData<F> + Sync + ?Sized + 'a,
    S: PrioritySearcherFactory<F, D::Query<'a>> + KnnSearch<F, D::Query<'a>>,
{
    validate_input(data.len(), labels, min_points)?;
    let hierarchy = boruvka_searchers_hdbscan(tree, data, min_points)?;
    disco_from_hierarchy(&hierarchy, labels, noise_label)
}

/// Compute DISCO by reusing a CoreSG graph's stored hierarchy and core
/// distances. The graph's configured `max_points` value is used as
/// `min_points`.
pub fn disco_from_coresg<F, L>(
    graph: &CoreSG<F>, labels: &[L], noise_label: Option<L>,
) -> Result<DiscoStats<F>, String>
where
    F: Float,
    L: PrimInt,
{
    validate_input(graph.core_distances.len(), labels, graph.max_points)?;
    let hierarchy = graph.hdbscan_hierarchy()?;
    disco_from_hierarchy(&hierarchy, labels, noise_label)
}

fn validate_input<L: PrimInt>(n: usize, labels: &[L], min_points: usize) -> Result<(), String> {
    if n == 0 {
        return Err("DISCO cannot score an empty dataset".into());
    }
    if labels.len() != n {
        return Err("dataset size differs from label size".into());
    }
    if min_points < 2 {
        return Err("DISCO min_points must be at least 2".into());
    }
    if min_points > n {
        return Err("DISCO min_points cannot exceed the number of points".into());
    }
    Ok(())
}

fn disco_from_hierarchy<F, L>(
    hierarchy: &HdbscanHierarchy<F>, labels: &[L], noise_label: Option<L>,
) -> Result<DiscoStats<F>, String>
where
    F: Float,
    L: PrimInt,
{
    let n = hierarchy.core_distances.len();
    if n == 0 {
        return Err("DISCO cannot score an empty hierarchy".into());
    }
    if labels.len() != n {
        return Err("hierarchy size differs from label size".into());
    }
    if hierarchy.merges.len() != n.saturating_sub(1) {
        return Err("DISCO requires a complete HDBSCAN merge hierarchy".into());
    }

    let is_noise = |label: L| noise_label == Some(label);
    let mut cluster_ids = BTreeMap::<L, usize>::new();
    let mut point_cluster = vec![None; n];
    let mut noise_points = Vec::new();
    for (point, &label) in labels.iter().enumerate() {
        if is_noise(label) {
            noise_points.push(point);
        } else {
            let next = cluster_ids.len();
            let cluster = *cluster_ids.entry(label).or_insert(next);
            point_cluster[point] = Some(cluster);
        }
    }

    let cluster_count = cluster_ids.len();
    if cluster_count == 0 {
        let values = vec![-F::one(); n];
        return Ok(DiscoStats { mean: -F::one(), values });
    }

    // These cases are defined as zero by the DISCO reference and do not need
    // any merge-tree aggregation.
    let non_noise_count = n - noise_points.len();
    if (cluster_count == 1 && noise_points.is_empty())
        || (cluster_count == non_noise_count && noise_points.is_empty())
    {
        return Ok(DiscoStats { mean: F::zero(), values: vec![F::zero(); n] });
    }

    let node_count = n
        .checked_mul(2)
        .and_then(|v| v.checked_sub(1))
        .ok_or_else(|| "DISCO hierarchy size overflow".to_string())?;
    let cells = cluster_count
        .checked_mul(node_count)
        .ok_or_else(|| "DISCO cluster-by-hierarchy size overflow".to_string())?;
    let mut counts = vec![0usize; cells];
    let mut noise_counts = vec![0usize; node_count];
    let mut cluster_sizes = vec![0usize; cluster_count];
    let mut max_core = vec![F::zero(); cluster_count];

    for point in 0..n {
        if let Some(cluster) = point_cluster[point] {
            counts[cluster * node_count + point] = 1;
            cluster_sizes[cluster] += 1;
            max_core[cluster] = max_core[cluster].max(hierarchy.core_distances[point]);
        } else {
            noise_counts[point] = 1;
        }
    }

    for (step, merge) in hierarchy.merges.iter().enumerate() {
        crate::poll_interrupted()?;
        let parent = n + step;
        if merge.idx1 >= parent || merge.idx2 >= parent {
            return Err("DISCO merge history is not in topological order".into());
        }
        for cluster in 0..cluster_count {
            let offset = cluster * node_count;
            counts[offset + parent] = counts[offset + merge.idx1] + counts[offset + merge.idx2];
        }
        noise_counts[parent] = noise_counts[merge.idx1] + noise_counts[merge.idx2];
    }

    let mut sums = vec![F::zero(); cells];
    let mut min_cluster_distance = vec![F::infinity(); cells];
    let mut min_noise_distance = vec![F::infinity(); node_count];
    for step in (0..hierarchy.merges.len()).rev() {
        crate::poll_interrupted()?;
        let parent = n + step;
        let left = hierarchy.merges.idx1[step];
        let right = hierarchy.merges.idx2[step];
        let weight = hierarchy.merges.distance[step];
        for cluster in 0..cluster_count {
            let offset = cluster * node_count;
            let left_count = counts[offset + left];
            let right_count = counts[offset + right];
            sums[offset + left] =
                sums[offset + parent] + weight * F::from_usize(right_count).unwrap_or(F::zero());
            sums[offset + right] =
                sums[offset + parent] + weight * F::from_usize(left_count).unwrap_or(F::zero());
            if right_count > 0 {
                min_cluster_distance[offset + left] =
                    min_cluster_distance[offset + parent].min(weight);
            } else {
                min_cluster_distance[offset + left] = min_cluster_distance[offset + parent];
            }
            if left_count > 0 {
                min_cluster_distance[offset + right] =
                    min_cluster_distance[offset + parent].min(weight);
            } else {
                min_cluster_distance[offset + right] = min_cluster_distance[offset + parent];
            }
        }

        min_noise_distance[left] = if noise_counts[right] > 0 {
            min_noise_distance[parent].min(weight)
        } else {
            min_noise_distance[parent]
        };
        min_noise_distance[right] = if noise_counts[left] > 0 {
            min_noise_distance[parent].min(weight)
        } else {
            min_noise_distance[parent]
        };
    }

    let mut values = vec![F::zero(); n];
    if cluster_count == 1 && !noise_points.is_empty() {
        let cluster = 0;
        if cluster_sizes[cluster] > 1 {
            for point in 0..n {
                if point_cluster[point].is_some() {
                    let a = sums[cluster * node_count + point]
                        / F::from_usize(cluster_sizes[cluster] - 1).unwrap_or(F::one());
                    values[point] = silhouette_component(a, min_noise_distance[point]);
                }
            }
        }
    } else if cluster_count >= 2 && non_noise_count > 1 && cluster_count != non_noise_count {
        for point in 0..n {
            let Some(own) = point_cluster[point] else { continue };
            if cluster_sizes[own] <= 1 {
                continue;
            }
            let a = sums[own * node_count + point]
                / F::from_usize(cluster_sizes[own] - 1).unwrap_or(F::one());
            let mut b = F::infinity();
            for other in 0..cluster_count {
                if other != own {
                    let mean = sums[other * node_count + point]
                        / F::from_usize(cluster_sizes[other]).unwrap_or(F::one());
                    b = b.min(mean);
                }
            }
            values[point] = silhouette_component(a, b);
        }
    }

    for &point in &noise_points {
        let core = hierarchy.core_distances[point];
        let mut sparse = F::infinity();
        let mut far = F::infinity();
        for cluster in 0..cluster_count {
            sparse = sparse.min(relative_gap(core, max_core[cluster]));
            far = far.min(relative_gap(
                min_cluster_distance[cluster * node_count + point],
                max_core[cluster],
            ));
        }
        values[point] = sparse.min(far);
    }

    let mean = values.iter().copied().sum::<F>() / F::from_usize(n).unwrap_or(F::one());
    Ok(DiscoStats { mean, values })
}

fn silhouette_component<F: Float>(a: F, b: F) -> F {
    let denominator = a.max(b);
    if !b.is_finite() || denominator == F::zero() { F::zero() } else { (b - a) / denominator }
}

fn relative_gap<F: Float>(a: F, b: F) -> F {
    let denominator = a.max(b);
    if denominator == F::zero() || !denominator.is_finite() {
        F::zero()
    } else {
        (a - b) / denominator
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::{disco, disco_from_coresg};
    use crate::TableWithDistance;
    use crate::cluster::coresg::coresg;
    use crate::distance::Euclidean;
    use crate::search::vptree::VPTree;

    fn sample() -> Vec<Vec<f64>> { vec![vec![0.0], vec![1.0], vec![10.0], vec![11.0]] }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }

    #[test]
    fn disco_matches_simple_two_cluster_reference() {
        let points = sample();
        let data = TableWithDistance::with_distance(&points, Euclidean);
        let mut rng = StdRng::seed_from_u64(7);
        let tree = VPTree::<f64>::new(&data, 2, &mut rng);
        let result = disco(&tree, &data, &[0_i32, 0, 1, 1], 2, None).unwrap();
        for score in result.values {
            close(score, 8.0 / 9.0);
        }
        close(result.mean, 8.0 / 9.0);
    }

    #[test]
    fn disco_handles_noise_and_unsigned_labels() {
        let points = sample();
        let data = TableWithDistance::with_distance(&points, Euclidean);
        let mut rng = StdRng::seed_from_u64(7);
        let tree = VPTree::<f64>::new(&data, 2, &mut rng);
        let mixed = disco(&tree, &data, &[0_i32, 0, -1, -1], 2, Some(-1)).unwrap();
        close(mixed.values[0], 8.0 / 9.0);
        close(mixed.values[1], 8.0 / 9.0);
        close(mixed.values[2], 0.0);
        close(mixed.values[3], 0.0);
        close(mixed.mean, 4.0 / 9.0);

        let unsigned = disco(&tree, &data, &[4_usize, 4, 9, 9], 2, None).unwrap();
        close(unsigned.mean, 8.0 / 9.0);
    }

    #[test]
    fn disco_degenerate_labelings_follow_reference() {
        let points = sample();
        let data = TableWithDistance::with_distance(&points, Euclidean);
        let mut rng = StdRng::seed_from_u64(7);
        let tree = VPTree::<f64>::new(&data, 2, &mut rng);
        let all_noise = disco(&tree, &data, &[-1_i32; 4], 2, Some(-1)).unwrap();
        assert!(all_noise.values.iter().all(|&v| v == -1.0));
        let one_cluster = disco(&tree, &data, &[3_i32; 4], 2, Some(-1)).unwrap();
        assert!(one_cluster.values.iter().all(|&v| v == 0.0));
        let singletons = disco(&tree, &data, &[0_i32, 1, 2, 3], 2, None).unwrap();
        assert!(singletons.values.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn searcher_and_coresg_paths_agree() {
        let points = sample();
        let data = TableWithDistance::with_distance(&points, Euclidean);
        let mut rng = StdRng::seed_from_u64(7);
        let tree = VPTree::<f64>::new(&data, 2, &mut rng);
        let graph = coresg(&tree, &data, 2).unwrap();
        let labels = [0_i32, 0, 1, 1];
        let expected = disco(&tree, &data, &labels, 2, None).unwrap();
        let actual = disco_from_coresg(&graph, &labels, None).unwrap();
        close(actual.mean, expected.mean);
        for (a, b) in actual.values.iter().zip(expected.values) {
            close(*a, b);
        }
    }

    #[test]
    fn invalid_inputs_are_reported() {
        let points = sample();
        let data = TableWithDistance::with_distance(&points, Euclidean);
        let mut rng = StdRng::seed_from_u64(7);
        let tree = VPTree::<f64>::new(&data, 2, &mut rng);
        assert!(disco(&tree, &data, &[0_i32], 2, None).is_err());
        assert!(disco(&tree, &data, &[0_i32; 4], 1, None).is_err());
        assert!(disco(&tree, &data, &[0_i32; 4], 5, None).is_err());
    }
}
