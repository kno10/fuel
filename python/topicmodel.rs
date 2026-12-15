use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};

use crate::matrixfactorization::{Nndsvd, Nnmf, NnmfInitialization, NnmfVariant};
use crate::topicmodel::{
    ADLDA, AliasLDA, CategoricalSampler, CollapsedGibbs, Cvb, Cvb0, DigammaApproximation, FPlusLDA,
    FastLDA, Gibbs, LightLDA, Lsi, LsiWeighting, MeanFieldVariationalBayes,
    MetropolisHastingsSampler, OnlineVb, Plsi, Scvb0, SparseLDA, TopicCorpus, WalkerAliasSampler,
    WarpLDA,
};

#[pyclass(get_all, set_all)]
pub struct TopicModelParams {
    pub topics: usize,
    pub iterations: usize,
    pub alpha: f64,
    pub beta: f64,
    pub seed: Option<u64>,
    pub batch_size: usize,
    pub local_iterations: usize,
    pub local_tolerance: f64,
    pub tau0: f64,
    pub kappa: f64,
    pub burn_in: usize,
    pub sampling_interval: usize,
    pub fast_digamma: Option<bool>,
    pub sampler: String,
    pub mh_steps: usize,
    pub workers: usize,
    pub proposal_refresh_interval: usize,
    pub scvb0_burn_in: usize,
    pub lsi_power_iterations: usize,
    pub lsi_oversampling: usize,
    pub lsi_tfidf: bool,
    pub lsi_l2_normalize: bool,
}

#[pymethods]
impl TopicModelParams {
    #[new]
    #[pyo3(signature=(topics, iterations=100, alpha=0.1, beta=0.01, seed=None, batch_size=64, local_iterations=50, tau0=64.0, kappa=0.7, burn_in=None, sampling_interval=1, fast_digamma=None, sampler="categorical", mh_steps=2, workers=0, proposal_refresh_interval=1, scvb0_burn_in=1, lsi_power_iterations=2, lsi_oversampling=10, lsi_tfidf=true, local_tolerance=1e-3, lsi_l2_normalize=false))]
    fn new(
        topics: usize, iterations: usize, alpha: f64, beta: f64, seed: Option<u64>,
        batch_size: usize, local_iterations: usize, tau0: f64, kappa: f64, burn_in: Option<usize>,
        sampling_interval: usize, fast_digamma: Option<bool>, sampler: &str, mh_steps: usize,
        workers: usize, proposal_refresh_interval: usize, scvb0_burn_in: usize,
        lsi_power_iterations: usize, lsi_oversampling: usize, lsi_tfidf: bool,
        local_tolerance: f64, lsi_l2_normalize: bool,
    ) -> Self {
        Self {
            topics,
            iterations,
            alpha,
            beta,
            seed,
            batch_size,
            local_iterations,
            local_tolerance,
            tau0,
            kappa,
            burn_in: burn_in.unwrap_or(iterations / 2),
            sampling_interval,
            fast_digamma,
            sampler: sampler.to_owned(),
            mh_steps,
            workers,
            proposal_refresh_interval,
            scvb0_burn_in,
            lsi_power_iterations,
            lsi_oversampling,
            lsi_tfidf,
            lsi_l2_normalize,
        }
    }
}

fn as_usize_vec(arr: Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(a) = arr.extract::<PyReadonlyArray1<i32>>() {
        return a
            .as_slice()?
            .iter()
            .map(|&x| {
                usize::try_from(x)
                    .map_err(|_| PyValueError::new_err("word IDs and counts must be non-negative"))
            })
            .collect();
    }
    if let Ok(a) = arr.extract::<PyReadonlyArray1<i64>>() {
        return a
            .as_slice()?
            .iter()
            .map(|&x| {
                usize::try_from(x)
                    .map_err(|_| PyValueError::new_err("word IDs and counts must be non-negative"))
            })
            .collect();
    }
    Err(PyValueError::new_err("expected contiguous int32 or int64 numpy arrays"))
}

fn list_corpus(data: Bound<'_, PyAny>, vocabulary_size: usize) -> PyResult<TopicCorpus> {
    let mut docs = Vec::new();
    for item in data.try_iter()? {
        docs.push(as_usize_vec(item?)?);
    }
    TopicCorpus::from_documents(&docs, vocabulary_size).map_err(PyValueError::new_err)
}

fn csr_corpus(py: Python<'_>, data: Bound<'_, PyAny>) -> PyResult<TopicCorpus> {
    let format: String = data.getattr("format")?.extract()?;
    if format != "csr" {
        return Err(PyValueError::new_err("data must be scipy.sparse.csr_matrix"));
    }
    let (_rows, cols): (usize, usize) = data.getattr("shape")?.extract()?;
    let indptr = as_usize_vec(data.getattr("indptr")?)?;
    let indices = as_usize_vec(data.getattr("indices")?)?;
    let counts = as_usize_vec(data.getattr("data")?)?;
    let _ = py;
    TopicCorpus::from_csr(indptr, indices, counts, cols).map_err(PyValueError::new_err)
}

fn result_tuple<'py>(
    py: Python<'py>, doc: Vec<Vec<f64>>, word: Vec<Vec<f64>>, totals: Vec<f64>,
) -> PyResult<Py<PyAny>> {
    let d = doc.len();
    let k = totals.len();
    let v = word.first().map_or(0, Vec::len);
    let doc = ndarray::Array2::from_shape_vec((d, k), doc.into_iter().flatten().collect())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let word = ndarray::Array2::from_shape_vec((k, v), word.into_iter().flatten().collect())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let result = (
        PyArray2::from_owned_array(py, doc),
        PyArray2::from_owned_array(py, word),
        PyArray1::from_vec(py, totals),
    )
        .into_pyobject(py)?;
    Ok(result.into())
}

macro_rules! wrappers {
    ($input:ident, $gibbs:ident, $cvb:ident, $plain_gibbs:ident, $plain_cvb:ident, $vb:ident, $online:ident, $warp:ident, $sparse:ident, $alias:ident, $light:ident, $ad:ident, $fast:ident, $fplus:ident, $scvb:ident, $plsi:ident, $csr:expr) => {
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $gibbs<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model =
                CollapsedGibbs::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.burn_in = params.burn_in;
            model.sampling_interval = params.sampling_interval;
            let res = py
                .detach(|| match params.sampler.as_str() {
                    "categorical" | "regular" => {
                        model.fit_with_sampler(&corpus, &mut CategoricalSampler::default())
                    }
                    "walker" | "alias" => {
                        model.fit_with_sampler(&corpus, &mut WalkerAliasSampler::default())
                    }
                    "metropolis_hastings" | "mh" => model.fit_with_sampler(
                        &corpus,
                        &mut MetropolisHastingsSampler::new(params.mh_steps),
                    ),
                    other => Err(format!("unknown Gibbs sampler: {other}")),
                })
                .map_err(PyValueError::new_err)?;
            result_tuple(py, res.mean_document_topic, res.mean_topic_word, res.mean_topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $cvb<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model = Cvb0::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.document_topic, res.topic_word, res.topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $plain_gibbs<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model = Gibbs::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.burn_in = params.burn_in;
            model.sampling_interval = params.sampling_interval;
            let res = py
                .detach(|| match params.sampler.as_str() {
                    "categorical" | "regular" => {
                        model.fit_with_sampler(&corpus, &mut CategoricalSampler::default())
                    }
                    "walker" | "alias" => {
                        model.fit_with_sampler(&corpus, &mut WalkerAliasSampler::default())
                    }
                    "metropolis_hastings" | "mh" => model.fit_with_sampler(
                        &corpus,
                        &mut MetropolisHastingsSampler::new(params.mh_steps),
                    ),
                    other => Err(format!("unknown Gibbs sampler: {other}")),
                })
                .map_err(PyValueError::new_err)?;
            result_tuple(py, res.mean_document_topic, res.mean_topic_word, res.mean_topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $plain_cvb<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model = Cvb::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.document_topic, res.topic_word, res.topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $vb<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model = MeanFieldVariationalBayes::new(params.topics, params.iterations);
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.seed = params.seed.unwrap_or(0);
            model.digamma = match params.fast_digamma {
                Some(false) => DigammaApproximation::Accurate,
                Some(true) | None => DigammaApproximation::Fast,
            };
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.document_topic, res.topic_word, res.topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $online<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model = OnlineVb::new(
                params.topics,
                params.iterations,
                params.batch_size,
                params.seed.unwrap_or(0),
            );
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.local_iterations = params.local_iterations;
            model.local_tolerance = params.local_tolerance;
            model.digamma = match params.fast_digamma {
                Some(true) | None => DigammaApproximation::Fast,
                Some(false) => DigammaApproximation::Accurate,
            };
            model.tau0 = params.tau0;
            model.kappa = params.kappa;
            let res = crate::py_interruptible(py, || model.fit(&corpus))?;
            result_tuple(py, res.document_topic, res.topic_word, res.topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $warp<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model =
                WarpLDA::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.burn_in = params.burn_in;
            model.sampling_interval = params.sampling_interval;
            model.mh_steps = params.mh_steps;
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.mean_document_topic, res.mean_topic_word, res.mean_topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $sparse<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model =
                SparseLDA::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.burn_in = params.burn_in;
            model.sampling_interval = params.sampling_interval;
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.mean_document_topic, res.mean_topic_word, res.mean_topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $alias<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model =
                AliasLDA::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.burn_in = params.burn_in;
            model.sampling_interval = params.sampling_interval;
            model.mh_steps = params.mh_steps;
            model.proposal_refresh_interval = params.proposal_refresh_interval;
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.mean_document_topic, res.mean_topic_word, res.mean_topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $light<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model =
                LightLDA::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.burn_in = params.burn_in;
            model.sampling_interval = params.sampling_interval;
            model.mh_steps = params.mh_steps;
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.mean_document_topic, res.mean_topic_word, res.mean_topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $ad<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model = ADLDA::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.burn_in = params.burn_in;
            model.sampling_interval = params.sampling_interval;
            model.workers = params.workers;
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.mean_document_topic, res.mean_topic_word, res.mean_topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $fast<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model =
                FastLDA::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.burn_in = params.burn_in;
            model.sampling_interval = params.sampling_interval;
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.mean_document_topic, res.mean_topic_word, res.mean_topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $fplus<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model =
                FPlusLDA::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.burn_in = params.burn_in;
            model.sampling_interval = params.sampling_interval;
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.mean_document_topic, res.mean_topic_word, res.mean_topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $scvb<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let mut model = Scvb0::new(
                params.topics,
                params.iterations,
                params.batch_size,
                params.seed.unwrap_or(0),
            );
            model.alpha = params.alpha;
            model.beta = params.beta;
            model.burn_in = params.scvb0_burn_in;
            model.tau0 = params.tau0;
            model.kappa = params.kappa;
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.document_topic, res.topic_word, res.topic_totals)
        }
        #[pyfunction]
        #[pyo3(signature=(data, vocabulary_size, params))]
        fn $plsi<'py>(
            py: Python<'py>, data: Bound<'py, PyAny>, vocabulary_size: usize,
            params: &TopicModelParams,
        ) -> PyResult<Py<PyAny>> {
            let corpus =
                if $csr { csr_corpus(py, data)? } else { list_corpus(data, vocabulary_size)? };
            let model = Plsi::new(params.topics, params.iterations, params.seed.unwrap_or(0));
            let res = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
            result_tuple(py, res.document_topic, res.topic_word, res.topic_totals)
        }
    };
}

wrappers!(
    list_input,
    collapsed_gibbs,
    cvb0,
    gibbs,
    cvb,
    mean_field_variational_bayes,
    online_vb,
    warp_lda,
    sparse_lda,
    alias_lda,
    light_lda,
    ad_lda,
    fast_lda,
    f_plus_lda,
    scvb0,
    plsi,
    false
);
wrappers!(
    csr_input,
    collapsed_gibbs_csr,
    cvb0_csr,
    gibbs_csr,
    cvb_csr,
    mean_field_variational_bayes_csr,
    online_vb_csr,
    warp_lda_csr,
    sparse_lda_csr,
    alias_lda_csr,
    light_lda_csr,
    ad_lda_csr,
    fast_lda_csr,
    f_plus_lda_csr,
    scvb0_csr,
    plsi_csr,
    true
);

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<TopicModelParams>()?;
    m.add_wrapped(wrap_pyfunction!(collapsed_gibbs))?;
    m.add_wrapped(wrap_pyfunction!(cvb0))?;
    m.add_wrapped(wrap_pyfunction!(collapsed_gibbs_csr))?;
    m.add_wrapped(wrap_pyfunction!(cvb0_csr))?;
    m.add_wrapped(wrap_pyfunction!(gibbs))?;
    m.add_wrapped(wrap_pyfunction!(gibbs_csr))?;
    m.add_wrapped(wrap_pyfunction!(cvb))?;
    m.add_wrapped(wrap_pyfunction!(cvb_csr))?;
    m.add_wrapped(wrap_pyfunction!(mean_field_variational_bayes))?;
    m.add_wrapped(wrap_pyfunction!(mean_field_variational_bayes_csr))?;
    m.add_wrapped(wrap_pyfunction!(online_vb))?;
    m.add_wrapped(wrap_pyfunction!(online_vb_csr))?;
    m.add_wrapped(wrap_pyfunction!(warp_lda))?;
    m.add_wrapped(wrap_pyfunction!(warp_lda_csr))?;
    m.add_wrapped(wrap_pyfunction!(sparse_lda))?;
    m.add_wrapped(wrap_pyfunction!(sparse_lda_csr))?;
    m.add_wrapped(wrap_pyfunction!(alias_lda))?;
    m.add_wrapped(wrap_pyfunction!(alias_lda_csr))?;
    m.add_wrapped(wrap_pyfunction!(light_lda))?;
    m.add_wrapped(wrap_pyfunction!(light_lda_csr))?;
    m.add_wrapped(wrap_pyfunction!(ad_lda))?;
    m.add_wrapped(wrap_pyfunction!(ad_lda_csr))?;
    m.add_wrapped(wrap_pyfunction!(fast_lda))?;
    m.add_wrapped(wrap_pyfunction!(fast_lda_csr))?;
    m.add_wrapped(wrap_pyfunction!(f_plus_lda))?;
    m.add_wrapped(wrap_pyfunction!(f_plus_lda_csr))?;
    m.add_wrapped(wrap_pyfunction!(scvb0))?;
    m.add_wrapped(wrap_pyfunction!(scvb0_csr))?;
    m.add_wrapped(wrap_pyfunction!(plsi))?;
    m.add_wrapped(wrap_pyfunction!(plsi_csr))?;
    m.add_wrapped(wrap_pyfunction!(lsi_csr))?;
    m.add_wrapped(wrap_pyfunction!(nnmf_csr))?;
    m.add_wrapped(wrap_pyfunction!(nndsvd_csr))?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature=(data, params))]
fn lsi_csr<'py>(
    py: Python<'py>, data: Bound<'py, PyAny>, params: &TopicModelParams,
) -> PyResult<Py<PyAny>> {
    let corpus = csr_corpus(py, data)?;
    let mut model = Lsi::new(params.topics, params.seed.unwrap_or(0));
    model.power_iterations = params.lsi_power_iterations;
    model.oversampling = params.lsi_oversampling;
    model.weighting = if params.lsi_tfidf { LsiWeighting::TfIdf } else { LsiWeighting::Raw };
    model.normalize_documents = params.lsi_l2_normalize;
    let result = py.detach(|| model.fit(&corpus)).map_err(PyValueError::new_err)?;
    result_tuple(py, result.document_embeddings, result.term_components, result.singular_values)
}

#[pyfunction]
#[pyo3(signature=(data, params, variant="kl", initialization="random"))]
fn nnmf_csr<'py>(
    py: Python<'py>, data: Bound<'py, PyAny>, params: &TopicModelParams, variant: &str,
    initialization: &str,
) -> PyResult<Py<PyAny>> {
    let corpus = csr_corpus(py, data)?;
    let mut model = Nnmf::new(params.topics, params.seed.unwrap_or(0));
    model.iterations = params.iterations;
    model.variant = match variant {
        "kl" | "kullback_leibler" => NnmfVariant::KullbackLeibler,
        "frobenius" => NnmfVariant::Frobenius,
        _ => return Err(PyValueError::new_err("variant must be 'kl' or 'frobenius'")),
    };
    model.initialization = match initialization {
        "random" => NnmfInitialization::Random,
        "nndsvd" => NnmfInitialization::Nndsvd,
        _ => return Err(PyValueError::new_err("initialization must be 'random' or 'nndsvd'")),
    };
    let result = py.detach(|| model.fit_corpus(&corpus)).map_err(PyValueError::new_err)?;
    let factors = (
        PyArray2::from_owned_array(py, result.basis),
        PyArray2::from_owned_array(py, result.coefficients),
    )
        .into_pyobject(py)?;
    Ok(factors.into())
}

#[pyfunction]
#[pyo3(signature=(data, params))]
fn nndsvd_csr<'py>(
    py: Python<'py>, data: Bound<'py, PyAny>, params: &TopicModelParams,
) -> PyResult<Py<PyAny>> {
    let corpus = csr_corpus(py, data)?;
    let model = Nndsvd::new(params.topics, params.seed.unwrap_or(0));
    let result = py.detach(|| model.fit_corpus(&corpus)).map_err(PyValueError::new_err)?;
    let factors = (
        PyArray2::from_owned_array(py, result.basis),
        PyArray2::from_owned_array(py, result.coefficients),
    )
        .into_pyobject(py)?;
    Ok(factors.into())
}
