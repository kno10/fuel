use num_traits::PrimInt;

use super::common::{euclidean, groups, validate_data_labels};

/// S_Dbw density-based cluster validity index (Halkidi variant). Lower values
/// are preferred. Noise points identified by `noise_label` are filtered.
pub fn s_dbw<L: PrimInt>(
    data: &[Vec<f64>], labels: &[L], noise_label: Option<L>,
) -> Result<f64, String> {
    validate_data_labels(data, labels)?;
    let groups = groups(labels, noise_label);
    if groups.len() < 2 {
        return Err("S_Dbw requires at least two non-noise clusters".into());
    }
    let dims = data[0].len();
    let n = data.len();
    let global_std = (0..dims)
        .map(|d| {
            let mean = data.iter().map(|point| point[d]).sum::<f64>() / n as f64;
            (data.iter().map(|point| (point[d] - mean).powi(2)).sum::<f64>() / n as f64).sqrt()
        })
        .collect::<Vec<_>>();
    let global_norm = norm(&global_std);

    let mut centers = Vec::with_capacity(groups.len());
    let mut scat_sum = 0.0;
    let mut cluster_norms = Vec::with_capacity(groups.len());
    for (_, members) in &groups {
        let mut mean = vec![0.0; dims];
        for &i in members {
            for d in 0..dims {
                mean[d] += data[i][d];
            }
        }
        for value in &mut mean {
            *value /= members.len() as f64;
        }
        let std = (0..dims)
            .map(|d| {
                (members.iter().map(|&i| (data[i][d] - mean[d]).powi(2)).sum::<f64>()
                    / members.len() as f64)
                    .sqrt()
            })
            .collect::<Vec<_>>();
        let std_norm = norm(&std);
        cluster_norms.push(std_norm);
        scat_sum += std_norm;
        centers.push(
            *members
                .iter()
                .min_by(|&&a, &&b| {
                    euclidean(&data[a], &mean).total_cmp(&euclidean(&data[b], &mean))
                })
                .expect("cluster is nonempty"),
        );
    }
    let scatter =
        if global_norm == 0.0 { 0.0 } else { scat_sum / (global_norm * groups.len() as f64) };

    let radius = (cluster_norms.iter().sum::<f64>().sqrt()) / groups.len() as f64;
    let density = groups
        .iter()
        .enumerate()
        .map(|(c, (_, members))| {
            members.iter().filter(|&&i| euclidean(&data[i], &data[centers[c]]) <= radius).count()
        })
        .collect::<Vec<_>>();
    let mut density_between = 0.0;
    for i in 0..groups.len() {
        for j in 0..groups.len() {
            if i == j {
                continue;
            }
            let midpoint: Vec<f64> = data[centers[i]]
                .iter()
                .zip(&data[centers[j]])
                .map(|(a, b)| (a + b) / 2.0)
                .collect();
            let count = groups[i]
                .1
                .iter()
                .chain(&groups[j].1)
                .filter(|&&point| euclidean(&data[point], &midpoint) <= radius)
                .count();
            let denom = density[i].max(density[j]);
            if denom > 0 {
                density_between += count as f64 / denom as f64;
            }
        }
    }
    density_between /= (groups.len() * (groups.len() - 1)) as f64;
    Ok(scatter + density_between)
}

fn norm(vector: &[f64]) -> f64 { vector.iter().map(|x| x * x).sum::<f64>().sqrt() }
