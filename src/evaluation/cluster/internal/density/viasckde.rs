use num_traits::PrimInt;

use super::common::{euclidean, groups, validate_data_labels};

/// VIASCKDE: an internal validation index based on kernel density estimation.
/// Higher scores are preferred. Supported kernels are `gaussian`, `tophat`,
/// `epanechnikov`, `exponential`, `linear`, and `cosine`.
pub fn viasckde<L: PrimInt>(
    data: &[Vec<f64>], labels: &[L], kernel: &str, bandwidth: f64,
) -> Result<f64, String> {
    validate_data_labels(data, labels)?;
    if !bandwidth.is_finite() || bandwidth <= 0.0 {
        return Err("VIASCKDE bandwidth must be finite and positive".into());
    }
    let groups = groups(labels, None);
    if groups.len() < 2 {
        return Ok(0.0);
    }
    let kernel = kernel.to_ascii_lowercase();
    if !matches!(
        kernel.as_str(),
        "gaussian" | "tophat" | "epanechnikov" | "exponential" | "linear" | "cosine"
    ) {
        return Err("unknown VIASCKDE kernel".into());
    }

    let density: Vec<f64> = data
        .iter()
        .map(|point| {
            data.iter()
                .map(|other| {
                    let r = euclidean(point, other) / bandwidth;
                    match kernel.as_str() {
                        "gaussian" => (-0.5 * r * r).exp(),
                        "tophat" => {
                            if r <= 1.0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        "epanechnikov" => (1.0 - r * r).max(0.0),
                        "exponential" => (-r).exp(),
                        "linear" => (1.0 - r).max(0.0),
                        "cosine" if r <= 1.0 => (std::f64::consts::FRAC_PI_2 * r).cos(),
                        "cosine" => 0.0,
                        _ => unreachable!(),
                    }
                })
                .sum::<f64>()
        })
        .collect();

    let mut weighted_score = 0.0;
    let mut total_points = 0usize;
    for (_, members) in groups {
        let min_density = members.iter().map(|&i| density[i]).fold(f64::INFINITY, f64::min);
        let max_density = members.iter().map(|&i| density[i]).fold(f64::NEG_INFINITY, f64::max);
        let density_span = max_density - min_density;
        let mut cluster_score = 0.0;
        for &point in &members {
            let nearest_within = members
                .iter()
                .copied()
                .filter(|&other| other != point)
                .map(|other| euclidean(&data[point], &data[other]))
                .fold(f64::INFINITY, f64::min);
            let nearest_other = data
                .iter()
                .enumerate()
                .filter(|(other, _)| labels[*other] != labels[point])
                .map(|(_, other)| euclidean(&data[point], other))
                .fold(f64::INFINITY, f64::min);
            let separation = if !nearest_within.is_finite() || !nearest_other.is_finite() {
                0.0
            } else {
                let denom = nearest_within.max(nearest_other);
                if denom == 0.0 { 0.0 } else { (nearest_other - nearest_within) / denom }
            };
            let density_weight = if density_span > 0.0 {
                (density[point] - min_density) / density_span
            } else {
                0.0
            };
            cluster_score += separation * density_weight;
        }
        weighted_score += cluster_score;
        total_points += members.len();
    }
    Ok(if total_points == 0 { 0.0 } else { weighted_score / total_points as f64 })
}
