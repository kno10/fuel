use std::iter::Sum;
use std::ops::*;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use crate::cluster::kmeans::init::*;
use crate::cluster::kmeans::util::*;
use crate::{Float, VectorData as Dataset, math};

/// Stochastic k-medians update step.
///
/// This is a direct port of the algorithm used in the `kGmedian` R package
/// implementation.  It traverses the dataset once, updating each centre with an
/// adaptive learning rate that depends on the current cluster size and the
/// distance between the point and its assigned centre.
///
/// `centers_rm` and `centers_av` are mutated in place and persist across outer
/// epochs, as does `nc` (the per-cluster size accumulator), so the stochastic
/// learning-rate schedule keeps decaying instead of restarting every pass.
///
/// NOTE: the original R implementation uses a MacQueen-style initialization
/// (random sampling of initial centres).
#[inline(always)]
fn sto_kmed<N, A>(
    data: &A,
    data_tot: &A,
    k: usize,
    centers_rm: &mut Centers<N>,
    centers_av: &mut Centers<N>,
    nc: &mut [N],
    gamma: N,
    alpha: N,
    order: &[usize],
) -> (Vec<usize>, Vec<N>, Vec<usize>)
where
    N: Float + AddAssign + SubAssign + MulAssign + Sum + Copy,
    A: Dataset<N>,
{
    let ntot = data_tot.nrows();
    let d = data.ncols();

    // `nc` is carried across outer epochs; final assignment uses the total dataset
    let mut assign = vec![0_usize; ntot];

    let mut scratch = vec![N::zero(); d];
    let mut delta = vec![N::zero(); d];

    // Single pass over the data to update centres stochastically.
    for &i in order {
        data.load_into(i, &mut scratch, d);

        // assign to nearest centre (Euclidean distance)
        let mut bestsq = math::sqdist(centers_rm.center(0), &scratch, d);
        let mut best_j = 0;
        for j in 1..k {
            let tmp = math::sqdist(centers_rm.center(j), &scratch, d);
            if tmp < bestsq {
                bestsq = tmp;
                best_j = j;
            }
        }

        // update the chosen cluster centre
        if bestsq > N::zero() {
            // Guard against extreme gradient spikes: with a point landing almost
            // exactly on the centre, the raw denominator collapses and the
            // learning rate explodes.
            let bestsq = bestsq + N::cast(1e-12);
            // weight is gamma / (nc^alpha * sqrt(dist))
            let denom = nc[best_j].powf(alpha) * bestsq.sqrt();
            let poids = gamma / denom;
            // delta = (x - centre) * poids
            delta.copy_from_slice(&scratch);
            math::sub_assign(&mut delta, centers_rm.center(best_j), d);
            math::mul_assign(&mut delta, poids, d);
            math::add_assign(centers_rm.center_mut(best_j), &delta, d);
        }

        // update cluster size and running average of centres
        nc[best_j] += N::one();
        let inv_nc = N::one() / nc[best_j];
        delta.copy_from_slice(centers_rm.center(best_j));
        math::sub_assign(&mut delta, centers_av.center(best_j), d);
        math::mul_assign(&mut delta, inv_nc, d);
        math::add_assign(centers_av.center_mut(best_j), &delta, d);
    }

    // Compute final assignments and within-cluster sums of distances.
    let mut wss = vec![N::zero(); k];
    let mut sizes = vec![0_usize; k];
    for (i, assign_i) in assign.iter_mut().enumerate() {
        data_tot.load_into(i, &mut scratch, d);
        let mut bestsq = math::sqdist(centers_av.center(0), &scratch, d);
        let mut best_j = 0;
        for j in 1..k {
            let tmp = math::sqdist(centers_av.center(j), &scratch, d);
            if tmp < bestsq {
                bestsq = tmp;
                best_j = j;
            }
        }
        *assign_i = best_j;
        sizes[best_j] += 1;
        wss[best_j] += bestsq.sqrt();
    }

    (assign, wss, sizes)
}

/// Internal implementation of kGmedian with math backend dispatch.
#[inline(always)]
pub fn kgmedians<N, I, A>(
    data: &A,
    k: usize,
    init: &mut I,
    maxiter: usize,
    tol: N,
    gamma: N,
    alpha: N,
    seed: u64,
) -> Result<KMeansResult<N>, String>
where
    N: Float + AddAssign + SubAssign + MulAssign + Sum + Copy + std::fmt::Display,
    I: Initialization<N>,
    A: Dataset<N>,
{
    let maxiter = if maxiter == 0 { 1 } else { maxiter };

    let n = data.nrows();
    let d = data.ncols();

    let mut centers_rm = Centers::<N>::new(k, d);
    init.init::<A>(data, &mut centers_rm, k);
    let mut centers_av = centers_rm.clone();

    let mut nc = vec![N::one(); k];
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..n).collect();

    let mut iter = 0_usize;
    let mut assign_best = Vec::new();
    let mut loss = N::infinity();

    while iter < maxiter {
        iter += 1;

        // Different data permutation each epoch: stochastic updates get a
        // fresh stochastic ordering rather than the same one every pass.
        order.shuffle(&mut rng);

        let old_av = centers_av.clone();
        let old_norm = old_av.frobenius_norm();

        let (assign, wss, _sizes) = sto_kmed::<N, A>(
            data,
            data,
            k,
            &mut centers_rm,
            &mut centers_av,
            &mut nc,
            gamma,
            alpha,
            &order,
        );
        let next_loss = wss.iter().cloned().sum::<N>();
        let rel_loss = if loss.is_finite() {
            let denom = if loss > N::one() { loss } else { N::one() };
            (loss - next_loss).abs() / denom
        } else {
            N::infinity()
        };
        let mut rel = N::infinity();
        if tol > N::zero() {
            let diff = old_av.diff_frobenius_norm(&centers_av);
            rel = if old_norm == N::zero() { diff } else { diff / old_norm };
        }

        assign_best = assign;
        loss = next_loss;

        if tol > N::zero() && (rel <= tol || rel_loss <= tol) {
            break;
        }
    }

    Ok(KMeansResult::with_inertia(centers_av.into_ndarray(), assign_best, iter, loss))
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand_pcg::Pcg32;

    use super::*;
    use crate::NdArrayDataset;
    use crate::cluster::kmeans::util::gen_test_data;

    #[test]
    fn test_kgmedians_runs() {
        let mat = gen_test_data((100, 2), Box::new(Pcg32::seed_from_u64(42)));
        let dataset = NdArrayDataset::new(&mat);
        let mut init = RandomSample::new(Box::new(Pcg32::seed_from_u64(42)));
        let res =
            kgmedians(&dataset, 5, &mut init, 100, 0.0, 1.0, 0.75, 42).unwrap();
        let (cent, assign, _niter, loss) =
            (res.centers, res.assignments, res.iterations, res.inertia.unwrap_or_default());

        // verify loss is consistent with computed Euclidean loss
        let mut scratch = vec![0.0_f64; dataset.ncols()];
        let mut manual_loss = 0.0_f64;
        for (i, &idx) in assign.iter().enumerate().take(dataset.nrows()) {
            dataset.load_into(i, &mut scratch, dataset.ncols());
            let row = cent.row(idx);
            manual_loss += math::sqdist(&scratch, row.as_slice().unwrap(), dataset.ncols()).sqrt();
        }
        assert!((manual_loss - loss).abs() < 1e-12);
    }

    #[test]
    fn test_kgmedians_seed_reproducibility() {
        let mat = gen_test_data((100, 2), Box::new(Pcg32::seed_from_u64(42)));
        let dataset = NdArrayDataset::new(&mat);

        let mut init_a = RandomSample::new(Box::new(Pcg32::seed_from_u64(42)));
        let mut init_b = RandomSample::new(Box::new(Pcg32::seed_from_u64(42)));
        let res_a = kgmedians(&dataset, 5, &mut init_a, 25, 0.0, 1.0, 0.75, 7).unwrap();
        let res_b = kgmedians(&dataset, 5, &mut init_b, 25, 0.0, 1.0, 0.75, 7).unwrap();

        // identical seed -> identical result
        assert_eq!(res_a.iterations, res_b.iterations);
        assert!((res_a.inertia.unwrap() - res_b.inertia.unwrap()).abs() < 1e-12);
        for i in 0..res_a.centers.nrows() {
            for j in 0..res_a.centers.ncols() {
                assert!((res_a.centers[[i, j]] - res_b.centers[[i, j]]).abs() < 1e-12);
            }
        }
        assert_eq!(res_a.assignments, res_b.assignments);
    }
}
