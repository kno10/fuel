use std::collections::BTreeMap;

use num_traits::PrimInt;

use crate::cluster::coresg::CoreSG;
use crate::cluster::hdbscan::{HdbscanHierarchy, boruvka_searchers_hdbscan};
use crate::{DistanceData, Float, KnnSearch, PrioritySearcherFactory, VectorData};

/// Dunn index using density-connectivity distances. Larger scores are better.
/// The `-1` DBSCAN noise label, if present, is treated as an ordinary cluster
/// as in the DISCO reference implementation.
pub fn dc_dunn<'a, S, D, F, L>(
    tree: &'a S, data: &'a D, labels: &[L], min_points: usize,
) -> Result<F, String>
where
    F: Float + 'a,
    L: PrimInt,
    D: DistanceData<F> + VectorData<F> + Sync + ?Sized + 'a,
    S: PrioritySearcherFactory<F, D::Query<'a>> + KnnSearch<F, D::Query<'a>>,
{
    if data.len() != labels.len() {
        return Err("dataset size differs from label size".into());
    }
    let hierarchy = boruvka_searchers_hdbscan(tree, data, min_points)?;
    dc_dunn_from_hierarchy(&hierarchy, labels)
}

/// Compute DC-Dunn from a CoreSG graph using its configured `max_points`.
pub fn dc_dunn_from_coresg<F: Float, L: PrimInt>(
    graph: &CoreSG<F>, labels: &[L],
) -> Result<F, String> {
    if labels.len() != graph.core_distances.len() {
        return Err("CORE-SG graph size differs from label size".into());
    }
    let hierarchy = graph.hdbscan_hierarchy()?;
    dc_dunn_from_hierarchy(&hierarchy, labels)
}

fn dc_dunn_from_hierarchy<F: Float, L: PrimInt>(
    hierarchy: &HdbscanHierarchy<F>, labels: &[L],
) -> Result<F, String> {
    let n = hierarchy.core_distances.len();
    if n == 0 {
        return Err("DC-Dunn cannot score an empty dataset".into());
    }
    if labels.len() != n || hierarchy.merges.len() != n.saturating_sub(1) {
        return Err("DC-Dunn requires labels matching a complete hierarchy".into());
    }
    let mut ids = BTreeMap::<L, usize>::new();
    let mut point_cluster = Vec::with_capacity(n);
    for &label in labels {
        let next = ids.len();
        point_cluster.push(*ids.entry(label).or_insert(next));
    }
    if ids.len() < 2 {
        return Ok(F::zero());
    }
    let k = ids.len();
    let nodes = 2 * n - 1;
    let mut counts = vec![0usize; k * nodes];
    for (point, &cluster) in point_cluster.iter().enumerate() {
        counts[cluster * nodes + point] = 1;
    }

    let mut max_intra = vec![F::zero(); k];
    let mut min_inter = F::infinity();
    for (step, merge) in hierarchy.merges.iter().enumerate() {
        let parent = n + step;
        if merge.idx1 >= parent || merge.idx2 >= parent {
            return Err("DC-Dunn merge history is not topologically ordered".into());
        }
        let mut left_size = 0usize;
        let mut right_size = 0usize;
        let mut same_cluster_pairs = 0usize;
        for cluster in 0..k {
            let offset = cluster * nodes;
            let left = counts[offset + merge.idx1];
            let right = counts[offset + merge.idx2];
            counts[offset + parent] = left + right;
            left_size += left;
            right_size += right;
            same_cluster_pairs += left * right;
            if left > 0 && right > 0 {
                max_intra[cluster] = max_intra[cluster].max(merge.distance);
            }
        }
        if left_size * right_size > same_cluster_pairs {
            min_inter = min_inter.min(merge.distance);
        }
    }
    let max_intra = max_intra.into_iter().fold(F::zero(), F::max);
    if !min_inter.is_finite() {
        return Ok(F::zero());
    }
    if max_intra == F::zero() {
        return Ok(if min_inter > F::zero() { F::infinity() } else { F::zero() });
    }
    Ok(min_inter / max_intra)
}

