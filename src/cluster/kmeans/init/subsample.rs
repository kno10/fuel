use std::marker::PhantomData;
use std::ops::{AddAssign, MulAssign, SubAssign};

use rand::Rng;
use rand::seq::index;

use crate::cluster::kmeans::util::Centers;
use crate::{Float, NdArrayDataset, VectorData as Dataset};

/// Run another initializer on a uniformly sampled subset of the input.
pub struct Subsample<N, I, R> {
    pub initializer: I,
    sample_size: usize,
    rng: R,
    marker: PhantomData<N>,
}

impl<N, I, R> Subsample<N, I, R> {
    pub fn new(initializer: I, sample_size: usize, rng: R) -> Self {
        Self { initializer, sample_size, rng, marker: PhantomData }
    }
}

impl<N, I, R> super::Initialization<N> for Subsample<N, I, R>
where
    N: Float + Copy + AddAssign + SubAssign + MulAssign + Default,
    I: super::Initialization<N>,
    R: Rng,
{
    fn uses_distances(&self) -> bool { false }

    fn init<A>(&mut self, data: &A, cent: &mut Centers<N>, k: usize)
    where
        A: Dataset<N>,
    {
        let n = data.nrows();
        let size = self.sample_size.max(k).min(n);
        let indices = index::sample(&mut self.rng, n, size).into_vec();
        let mut values = Vec::with_capacity(size * data.ncols());
        let mut point = vec![N::zero(); data.ncols()];
        for &i in &indices {
            data.load_into(i, &mut point, data.ncols());
            values.extend_from_slice(&point);
        }
        let array = ndarray::Array2::from_shape_vec((size, data.ncols()), values).unwrap();
        let sample = NdArrayDataset::new(&array);
        self.initializer.init(&sample, cent, k);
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
