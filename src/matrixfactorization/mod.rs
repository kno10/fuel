//! Matrix factorization algorithms.

pub mod nndsvd;
pub mod nnmf;

pub use crate::matrixfactorization::nndsvd::{Nndsvd, NndsvdResult};
pub use crate::matrixfactorization::nnmf::{Nnmf, NnmfInitialization, NnmfResult, NnmfVariant};
