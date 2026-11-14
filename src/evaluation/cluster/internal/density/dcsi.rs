use num_traits::PrimInt;

use super::common::{distance_matrix, groups, validate_data_labels};

/// DCSI: density cluster separability based on cluster core points and MST
/// connectedness. Higher values are preferred.
pub fn dcsi<L: PrimInt>(
    data: &[Vec<f64>], labels: &[L], min_points: usize, noise_label: Option<L>,
) -> Result<f64, String> {
    validate_data_labels(data, labels)?;
    if min_points == 0 {
        return Err("DCSI min_points must be positive".into());
    }
    let clusters = groups(labels, noise_label);
    if clusters.len() < 2 {
        return Ok(0.0);
    }
    let mut distances = distance_matrix(data);
    for row in &mut distances {
        for distance in row {
            *distance *= *distance;
        }
    }
    let mut core_clusters: Vec<(Vec<usize>, f64)> = Vec::new();
    for (_, members) in clusters {
        if members.len() < 2 {
            continue;
        }
        let mut kth_distances = Vec::with_capacity(members.len());
        for &point in &members {
            let mut row: Vec<f64> = members.iter().map(|&other| distances[point][other]).collect();
            row.sort_by(f64::total_cmp);
            row.dedup_by(|a, b| a.total_cmp(b).is_eq());
            let rank = min_points.saturating_mul(2);
            kth_distances.push(row[rank.min(row.len() - 1)]);
        }
        kth_distances.sort_by(f64::total_cmp);
        let epsilon = if kth_distances.len() % 2 == 0 {
            let m = kth_distances.len() / 2;
            (kth_distances[m - 1] + kth_distances[m]) / 2.0
        } else {
            kth_distances[kth_distances.len() / 2]
        };
        let core_points: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&point| {
                members
                    .iter()
                    .filter(|&&other| other != point && distances[point][other] <= epsilon)
                    .count()
                    >= min_points
            })
            .collect();
        if core_points.len() < 2 {
            continue;
        }
        let connectedness = mst_max_edge(&core_points, &distances);
        core_clusters.push((core_points, connectedness));
    }
    if core_clusters.len() < 2 {
        return Ok(0.0);
    }

    let mut total = 0.0;
    let mut pair_count = 0usize;
    for i in 0..core_clusters.len() {
        for j in (i + 1)..core_clusters.len() {
            let mut separation = f64::INFINITY;
            for &a in &core_clusters[i].0 {
                for &b in &core_clusters[j].0 {
                    separation = separation.min(distances[a][b]);
                }
            }
            let connectedness = core_clusters[i].1.max(core_clusters[j].1);
            let score = if separation + connectedness == 0.0 {
                0.0
            } else {
                separation / (separation + connectedness)
            };
            total += score;
            pair_count += 1;
        }
    }
    Ok(total / pair_count as f64)
}

fn mst_max_edge(points: &[usize], distances: &[Vec<f64>]) -> f64 {
    let n = points.len();
    let mut in_tree = vec![false; n];
    let mut best = vec![f64::INFINITY; n];
    best[0] = 0.0;
    let mut max_edge = 0.0_f64;
    for _ in 0..n {
        let next = (0..n)
            .filter(|&i| !in_tree[i])
            .min_by(|&a, &b| best[a].total_cmp(&best[b]))
            .expect("an unvisited core point remains");
        in_tree[next] = true;
        max_edge = max_edge.max(best[next]);
        for j in 0..n {
            if !in_tree[j] {
                best[j] = best[j].min(distances[points[next]][points[j]]);
            }
        }
    }
    max_edge
}

