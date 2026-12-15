use num_traits::PrimInt;

use super::common::{distance_matrix, groups, validate_data_labels};

/// LCCV: local-core cluster validity. Higher values are preferred.
/// This follows the DISCO implementation's NaN-neighborhood and local-core
/// representative construction, using directed shortest paths for its graph
/// distances.
pub fn lccv<L: PrimInt>(
    data: &[Vec<f64>], labels: &[L], noise_label: Option<L>,
) -> Result<f64, String> {
    validate_data_labels(data, labels)?;
    let n = data.len();
    if n < 2 {
        return Ok(0.0);
    }
    let distance = distance_matrix(data);
    let order: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            let mut row: Vec<usize> = (0..n).filter(|&j| j != i).collect();
            row.sort_unstable_by(|&a, &b| {
                distance[i][a].total_cmp(&distance[i][b]).then(a.cmp(&b))
            });
            row
        })
        .collect();

    let mut local_neighbors = vec![Vec::new(); n];
    let mut reverse_counts = vec![0usize; n];
    let mut previous_zero_count = n + 1;
    for radius in 0..n - 1 {
        for i in 0..n {
            let neighbor = order[i][radius];
            local_neighbors[i].push(neighbor);
            reverse_counts[neighbor] += 1;
        }
        let zero_count = reverse_counts.iter().filter(|&&count| count == 0).count();
        if zero_count == 0 || zero_count == previous_zero_count {
            break;
        }
        previous_zero_count = zero_count;
    }

    let density: Vec<f64> = (0..n)
        .map(|i| {
            let sum = local_neighbors[i].iter().map(|&j| distance[i][j]).sum::<f64>();
            if sum == 0.0 { f64::INFINITY } else { local_neighbors[i].len() as f64 / sum }
        })
        .collect();

    let mut representative = vec![None; n];
    for i in 0..n {
        let mut max_density = 0.0;
        let mut max_index = 0usize;
        for &j in &local_neighbors[i] {
            if density[j] > max_density {
                max_density = density[j];
                max_index = j;
            }
        }
        for &p in &local_neighbors[i] {
            match representative[p] {
                None => representative[p] = Some(max_index),
                Some(old) if old != max_index && distance[p][max_index] < distance[p][old] => {
                    representative[p] = Some(max_index);
                }
                _ => {}
            }
            for z in 0..n {
                if representative[z] == Some(p) {
                    representative[z] = Some(max_index);
                }
            }
        }
    }
    let local_cores: Vec<usize> = (0..n).filter(|&i| representative[i] == Some(i)).collect();
    if local_cores.is_empty() {
        return Ok(0.0);
    }
    let mut represented_count = vec![0usize; n];
    for i in 0..n {
        if let Some(rep) = representative[i] {
            represented_count[rep] += 1;
        }
    }

    let mut graph = vec![vec![f64::INFINITY; n]; n];
    for (i, neighbors) in local_neighbors.iter().enumerate() {
        for &j in neighbors {
            graph[i][j] = distance[i][j];
        }
    }
    for k in 0..n {
        for i in 0..n {
            if !graph[i][k].is_finite() {
                continue;
            }
            for j in 0..n {
                let via = graph[i][k] + graph[k][j];
                if via < graph[i][j] {
                    graph[i][j] = via;
                }
            }
        }
    }
    let mut finite: Vec<f64> = graph.iter().flatten().copied().filter(|v| v.is_finite()).collect();
    finite.sort_by(f64::total_cmp);
    let cap = if finite.len() >= 2 { finite[finite.len() - 2] } else { 0.0 };
    for value in graph.iter_mut().flatten() {
        if !value.is_finite() {
            *value = cap;
        }
    }

    let mut core_groups = groups(labels, None);
    // Keep the noise label in the target set, but it contributes only as a
    // possible comparison group, matching the reference behavior.
    let mut local_cores_by_label = Vec::with_capacity(core_groups.len());
    for (label, _) in core_groups.drain(..) {
        let members: Vec<usize> =
            local_cores.iter().copied().filter(|&point| labels[point] == label).collect();
        local_cores_by_label.push((label, members));
    }

    let mut weighted_sum = 0.0;
    for &point in &local_cores {
        let label = labels[point];
        if noise_label == Some(label) {
            continue;
        }
        let own_cores = local_cores_by_label
            .iter()
            .find(|(other, _)| *other == label)
            .map(|(_, members)| members.as_slice())
            .unwrap_or(&[]);
        if own_cores.len() < 2 {
            continue;
        }
        let a = own_cores
            .iter()
            .filter(|&&other| other != point)
            .map(|&other| graph[point][other])
            .sum::<f64>()
            / (own_cores.len() - 1) as f64;
        let b = local_cores_by_label
            .iter()
            .filter(|(other_label, cores)| *other_label != label && !cores.is_empty())
            .map(|(_, cores)| {
                cores.iter().map(|&other| graph[point][other]).sum::<f64>() / cores.len() as f64
            })
            .fold(f64::INFINITY, f64::min);
        let denom = a.max(b);
        if b.is_finite() && denom > 0.0 {
            weighted_sum += ((b - a) / denom) * represented_count[point] as f64;
        }
    }
    Ok(weighted_sum / n as f64)
}
