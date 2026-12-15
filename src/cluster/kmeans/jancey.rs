use std::iter::Sum;
use std::ops::{AddAssign, MulAssign, SubAssign};

use crate::cluster::kmeans::init::Initialization;
use crate::cluster::kmeans::util::{Centers, KMeansResult};
use crate::{Float, VectorData as Dataset, math};

/// Jancey k-means with a decaying reflection factor.
pub fn jancey<N, I, A>(
    data: &A, k: usize, init: &mut I, max_iter: usize, tol: N, alpha: N, decay: N,
) -> Result<KMeansResult<N>, String>
where
    N: Float + AddAssign + SubAssign + MulAssign + Sum + Copy + std::fmt::Display,
    I: Initialization<N>,
    A: Dataset<N>,
{
    let (n, d) = (data.nrows(), data.ncols());
    if k == 0 || n < k {
        return Err("k must be positive and no greater than the number of points".into());
    }
    if alpha < N::one() {
        return Err("Jancey alpha must be at least 1".into());
    }
    if decay < N::zero() || decay > N::one() {
        return Err("Jancey decay must be in [0, 1]".into());
    }

    let mut centers = Centers::<N>::new(k, d);
    init.init(data, &mut centers, k);
    let mut labels = vec![usize::MAX; n];
    let mut point = vec![N::zero(); d];
    let mut sizes = vec![0usize; k];
    let mut current_alpha = alpha;
    let mut iterations = 0;

    for iter in 0..max_iter {
        iterations = iter + 1;
        let mut sums = Centers::<N>::new(k, d);
        sizes.fill(0);
        let mut labels_changed = false;

        for (i, label) in labels.iter_mut().enumerate() {
            data.load_into(i, &mut point, d);
            let mut nearest = 0;
            let mut best = math::sqdist(centers.center(0), &point, d);
            for j in 1..k {
                let distance = math::sqdist(centers.center(j), &point, d);
                if distance < best {
                    nearest = j;
                    best = distance;
                }
            }
            labels_changed |= *label != nearest;
            *label = nearest;
            sizes[nearest] += 1;
            for (sum, &value) in sums.center_mut(nearest).iter_mut().zip(&point) {
                *sum += value;
            }
        }

        // Once assignments stabilize, take the exact mean update to avoid
        // continuing to reflect around the same partition's centroids.
        let step_alpha = if labels_changed { current_alpha } else { N::one() };
        let mut max_shift_sq = N::zero();
        for cluster in 0..k {
            if sizes[cluster] == 0 {
                continue;
            }
            let inv_size = N::from(sizes[cluster]).unwrap().recip();
            let mut cluster_shift_sq = N::zero();
            for (center, &sum) in centers.center_mut(cluster).iter_mut().zip(sums.center(cluster)) {
                let mean = sum * inv_size;
                let delta = mean - *center;
                *center += step_alpha * delta;
                cluster_shift_sq += (step_alpha * delta) * (step_alpha * delta);
            }
            max_shift_sq = max_shift_sq.max(cluster_shift_sq);
        }

        crate::check_interrupted()?;
        if !labels_changed || (tol > N::zero() && max_shift_sq.sqrt() <= tol) {
            break;
        }
        current_alpha = N::one() + (current_alpha - N::one()) * decay;
    }

    // Reassign to the returned centers and report their exact inertia.
    let mut inertia = N::zero();
    for (i, label) in labels.iter_mut().enumerate() {
        data.load_into(i, &mut point, d);
        let mut nearest = 0;
        let mut best = math::sqdist(centers.center(0), &point, d);
        for j in 1..k {
            let distance = math::sqdist(centers.center(j), &point, d);
            if distance < best {
                nearest = j;
                best = distance;
            }
        }
        *label = nearest;
        inertia += best;
    }
    Ok(KMeansResult::with_inertia(centers.into_ndarray(), labels, iterations, inertia))
}
