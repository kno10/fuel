use std::iter::Sum;
use std::ops::{AddAssign, MulAssign, SubAssign};

use rand::Rng;

use crate::cluster::kmeans::init::Initialization;
use crate::cluster::kmeans::util::{Centers, KMeansResult};
use crate::{Float, VectorData as Dataset, math};

/// Mini-batch k-means with online mean updates and final full-data labels.
pub fn minibatch<N, I, A, R>(
    data: &A, k: usize, init: &mut I, max_iter: usize, batch_size: usize, rng: &mut R,
) -> Result<KMeansResult<N>, String>
where
    N: Float + AddAssign + SubAssign + MulAssign + Sum + Copy + std::fmt::Display,
    I: Initialization<N>,
    A: Dataset<N>,
    R: Rng,
{
    let (n, d) = (data.nrows(), data.ncols());
    if k == 0 || n < k {
        return Err("k must be positive and no greater than the number of points".into());
    }
    let batch_size = batch_size.max(1).min(n);
    let mut centers = Centers::<N>::new(k, d);
    init.init(data, &mut centers, k);
    let mut counts = vec![0usize; k];
    let mut point = vec![N::zero(); d];
    let mut assignments = vec![0; n];
    for _ in 0..max_iter {
        for i in rand::seq::index::sample(rng, n, batch_size).iter() {
            data.load_into(i, &mut point, d);
            let mut best = 0;
            let mut distance = math::sqdist(centers.center(0), &point, d);
            for j in 1..k {
                let candidate = math::sqdist(centers.center(j), &point, d);
                if candidate < distance {
                    (best, distance) = (j, candidate);
                }
            }
            counts[best] += 1;
            let rate = N::from(counts[best]).unwrap().recip();
            for (c, &x) in centers.center_mut(best).iter_mut().zip(&point) {
                *c += (x - *c) * rate;
            }
        }
        crate::check_interrupted()?;
    }
    let mut inertia = N::zero();
    for (i, assignment) in assignments.iter_mut().enumerate() {
        data.load_into(i, &mut point, d);
        let mut best = 0;
        let mut distance = math::sqdist(centers.center(0), &point, d);
        for j in 1..k {
            let candidate = math::sqdist(centers.center(j), &point, d);
            if candidate < distance {
                (best, distance) = (j, candidate);
            }
        }
        *assignment = best;
        inertia += distance;
    }
    Ok(KMeansResult::with_inertia(centers.into_ndarray(), assignments, max_iter, inertia))
}
