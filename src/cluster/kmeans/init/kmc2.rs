use std::ops::{AddAssign, MulAssign, SubAssign};

use rand::{Rng, RngExt};

use crate::cluster::kmeans::util::Centers;
use crate::{Float, VectorData as Dataset, math};

/// Assumption-free k-MC2 initialization with a distance-regularized proposal.
pub struct AssumptionFreeKMC2<R> {
    chain_length: usize,
    rng: R,
}

impl<R> AssumptionFreeKMC2<R> {
    pub fn new(chain_length: usize, rng: R) -> Self {
        Self { chain_length: chain_length.max(1), rng }
    }
}

impl<N, R> super::Initialization<N> for AssumptionFreeKMC2<R>
where
    N: Float + Copy + AddAssign + SubAssign + MulAssign,
    R: Rng,
{
    fn uses_distances(&self) -> bool { false }

    fn init<A>(&mut self, data: &A, cent: &mut Centers<N>, k: usize)
    where
        A: Dataset<N>,
    {
        let (n, d) = (data.nrows(), data.ncols());
        if n == 0 || k == 0 {
            return;
        }
        let mut point = vec![N::zero(); d];
        let first = self.rng.random_range(0..n);
        data.load_into(first, cent.center_mut(0), d);

        // q(x) = 1/2 * D(x,c1)^2/Phi + 1/(2n), or uniform if Phi=0.
        let mut weights = vec![N::zero(); n];
        let mut phi = N::zero();
        for i in 0..n {
            data.load_into(i, &mut point, d);
            weights[i] = math::sqdist(cent.center(0), &point, d);
            phi += weights[i];
        }
        if phi == N::zero() {
            weights.fill(N::one());
        } else {
            let half = N::from(0.5).unwrap();
            let uniform = N::from(n).unwrap().recip() * half;
            for weight in &mut weights {
                *weight = (*weight / phi) * half + uniform;
            }
        }
        let total_q: N = weights.iter().copied().sum();
        let mut cumulative = Vec::with_capacity(n);
        let mut sum = N::zero();
        for &weight in &weights {
            sum += weight / total_q;
            cumulative.push(sum);
        }
        *cumulative.last_mut().unwrap() = N::one();

        let sample_q = |rng: &mut R, cdf: &[N]| -> usize {
            let draw = N::from(rng.random::<f64>()).unwrap();
            cdf.partition_point(|&bound| bound <= draw).min(cdf.len() - 1)
        };
        for j in 1..k {
            let mut state = sample_q(&mut self.rng, &cumulative);
            for _ in 1..self.chain_length {
                let candidate = sample_q(&mut self.rng, &cumulative);
                data.load_into(state, &mut point, d);
                let mut old_dist = math::sqdist(cent.center(0), &point, d);
                for c in 1..j {
                    old_dist = old_dist.min(math::sqdist(cent.center(c), &point, d));
                }
                data.load_into(candidate, &mut point, d);
                let mut new_dist = math::sqdist(cent.center(0), &point, d);
                for c in 1..j {
                    new_dist = new_dist.min(math::sqdist(cent.center(c), &point, d));
                }
                let accept = if new_dist == N::zero() {
                    false
                } else if old_dist == N::zero() {
                    true
                } else {
                    let ratio = (new_dist / old_dist) * (weights[state] / weights[candidate]);
                    N::from(self.rng.random::<f64>()).unwrap() < N::one().min(ratio)
                };
                if accept {
                    state = candidate;
                }
            }
            data.load_into(state, cent.center_mut(j), d);
        }
    }

    fn init_with_distances<A, F>(
        &mut self, data: &A, cent: &mut Centers<N>, k: usize, _callback: Option<F>,
    ) where
        A: Dataset<N>,
        F: FnMut(usize, usize, N),
    {
        self.init(data, cent, k);
    }
}
