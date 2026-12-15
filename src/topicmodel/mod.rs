//! Topic models for integer token corpora and count-valued sparse documents.
pub mod adlda;
pub mod aliaslda;
pub mod collapsedgibbs;
mod corpus;
pub mod cvb;
pub mod cvb0;
pub mod fastlda;
pub mod fpluslda;
pub mod gibbs;
pub mod lightlda;
pub mod lsi;
pub mod mean_field_variational_bayes;
pub mod online_vb;
pub mod plsi;
pub mod sampling;
pub mod scvb0;
pub mod sparselda;
pub mod warplda;
mod util;

pub use adlda::{ADLDA, ADLDAResult};
pub use aliaslda::{AliasLDA, AliasLDAResult};
pub use collapsedgibbs::{CollapsedGibbs, GibbsResult};
pub use corpus::{CsrCorpus, Document, TopicCorpus};
pub use cvb::{Cvb, CvbResult};
pub use cvb0::{Cvb0, Cvb0Result};
pub use fastlda::{FastLDA, FastLDAResult};
pub use fpluslda::{FPlusLDA, FPlusLDAResult};
pub use gibbs::{Gibbs, GibbsResult as UncollapsedGibbsResult};
pub use lightlda::{LightLDA, LightLDAResult};
pub use lsi::{Lsi, LsiResult, LsiWeighting};
pub use mean_field_variational_bayes::{
    DigammaApproximation, MeanFieldVariationalBayes, MeanFieldVariationalBayesResult,
};
pub use online_vb::{OnlineVb, OnlineVbResult};
pub use plsi::{Plsi, PlsiResult};
pub use sampling::{
    CategoricalSampler, MetropolisHastingsSampler, TopicSampler, WalkerAliasSampler,
};
pub use scvb0::{Scvb0, Scvb0Result};
pub use sparselda::{SparseLDA, SparseLDAResult};
pub use warplda::{WarpLDA, WarpLDAResult};

#[cfg(test)]
mod tests {
    use super::{
        ADLDA, AliasLDA, CategoricalSampler, CollapsedGibbs, Cvb, Cvb0, DigammaApproximation,
        FPlusLDA, FastLDA, Gibbs, LightLDA, Lsi, LsiWeighting, MeanFieldVariationalBayes,
        MetropolisHastingsSampler, OnlineVb, Plsi, Scvb0, SparseLDA, TopicCorpus,
        WalkerAliasSampler, WarpLDA,
    };

    fn corpus() -> TopicCorpus {
        TopicCorpus::from_documents(&[vec![0, 0, 1, 1, 1], vec![2, 2, 1]], 3).unwrap()
    }

    fn assert_count_conservation(counts: &[Vec<usize>], expected: usize) {
        assert_eq!(counts.iter().flatten().sum::<usize>(), expected);
    }

    fn assert_mass_conservation(counts: &[Vec<f64>], expected: f64) {
        let actual: f64 = counts.iter().flatten().sum();
        assert!((actual - expected).abs() < 1e-8, "{actual} != {expected}");
    }

    fn assert_assignments_match_counts(
        corpus: &TopicCorpus, assignments: &[Vec<usize>], document_topic: &[Vec<usize>],
        topic_word: &[Vec<usize>], topic_totals: &[usize],
    ) {
        let k = topic_totals.len();
        let v = corpus.vocabulary_size();
        let mut expected_doc = vec![vec![0; k]; corpus.len()];
        let mut expected_word = vec![vec![0; v]; k];
        for (di, doc) in corpus.documents().iter().enumerate() {
            let words = doc.iter().flat_map(|&(word, count)| std::iter::repeat_n(word, count));
            let token_count: usize = doc.iter().map(|&(_, count)| count).sum();
            assert_eq!(assignments[di].len(), token_count);
            for (word, &topic) in words.zip(&assignments[di]) {
                expected_doc[di][topic] += 1;
                expected_word[topic][word] += 1;
            }
        }
        assert_eq!(document_topic, expected_doc);
        assert_eq!(topic_word, expected_word);
        assert_eq!(
            topic_totals,
            expected_word.iter().map(|row| row.iter().sum::<usize>()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn collapsed_gibbs_assignments_match_sufficient_statistics() {
        let data = corpus();
        let result = CollapsedGibbs::new(2, 12, 41).fit(&data).unwrap();
        assert_eq!(result.assignments.iter().map(Vec::len).sum::<usize>(), 8);
        assert_eq!(result.samples, 6);
        assert_count_conservation(&result.document_topic, 8);
        assert_count_conservation(&result.topic_word, 8);
        assert_eq!(result.topic_totals.iter().sum::<usize>(), 8);
        let mut reconstructed_topic_word = vec![vec![0; 3]; 2];
        for doc in 0..data.len() {
            let token_words: Vec<usize> = data.documents()[doc]
                .iter()
                .flat_map(|&(word, count)| std::iter::repeat_n(word, count))
                .collect();
            let mut reconstructed_doc = vec![0; 2];
            let mut reconstructed_word = vec![vec![0; 3]; 2];
            for (&word, &topic) in token_words.iter().zip(&result.assignments[doc]) {
                reconstructed_doc[topic] += 1;
                reconstructed_word[topic][word] += 1;
            }
            assert_eq!(result.document_topic[doc], reconstructed_doc);
            for topic in 0..2 {
                for word in 0..3 {
                    reconstructed_topic_word[topic][word] += reconstructed_word[topic][word];
                }
            }
        }
        assert_eq!(result.topic_word, reconstructed_topic_word);
        assert_mass_conservation(&result.mean_document_topic, 8.0);
        assert_mass_conservation(&result.mean_topic_word, 8.0);
        assert_assignments_match_counts(
            &data,
            &result.assignments,
            &result.document_topic,
            &result.topic_word,
            &result.topic_totals,
        );
        let mut walker = WalkerAliasSampler::default();
        let sampled = CollapsedGibbs::new(2, 8, 41).fit_with_sampler(&data, &mut walker).unwrap();
        assert_count_conservation(&sampled.topic_word, 8);
        let mut mh = MetropolisHastingsSampler::new(3);
        let sampled = CollapsedGibbs::new(2, 8, 41).fit_with_sampler(&data, &mut mh).unwrap();
        assert_count_conservation(&sampled.topic_word, 8);
        let mut regular = CategoricalSampler::default();
        let sampled = CollapsedGibbs::new(2, 8, 41).fit_with_sampler(&data, &mut regular).unwrap();
        assert_count_conservation(&sampled.topic_word, 8);
    }

    #[test]
    fn uncollapsed_gibbs_keeps_counts_and_parameter_distributions_normalized() {
        let data = corpus();
        let result = Gibbs::new(2, 8, 7).fit(&data).unwrap();
        assert_count_conservation(&result.document_topic, 8);
        assert_count_conservation(&result.topic_word, 8);
        assert_eq!(result.samples, 4);
        assert_mass_conservation(&result.mean_document_topic, 8.0);
        assert_mass_conservation(&result.mean_topic_word, 8.0);
        assert_assignments_match_counts(
            &data,
            &result.assignments,
            &result.document_topic,
            &result.topic_word,
            &result.topic_totals,
        );
        for row in result.theta.iter().chain(&result.phi) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        }
        assert!(result.theta.iter().zip(&result.document_topic).any(|(theta, counts)| {
            let total = counts.iter().sum::<usize>() as f64 + 2.0 * 0.1;
            theta
                .iter()
                .zip(counts)
                .any(|(sample, count)| (sample - (*count as f64 + 0.1) / total).abs() > 1e-6)
        }));
    }

    #[test]
    fn warp_lda_delayed_updates_preserve_assignments_and_sufficient_statistics() {
        let data = corpus();
        let mut model = WarpLDA::new(2, 8, 29);
        model.burn_in = 3;
        model.sampling_interval = 2;
        model.mh_steps = 2;
        let result = model.fit(&data).unwrap();
        assert_eq!(result.samples, 3);
        assert_eq!(result.assignments.iter().map(Vec::len).sum::<usize>(), 8);
        assert_count_conservation(&result.document_topic, 8);
        assert_count_conservation(&result.topic_word, 8);
        assert_eq!(result.topic_totals.iter().sum::<usize>(), 8);
        assert_mass_conservation(&result.mean_document_topic, 8.0);
        assert_mass_conservation(&result.mean_topic_word, 8.0);
        assert_assignments_match_counts(
            &data,
            &result.assignments,
            &result.document_topic,
            &result.topic_word,
            &result.topic_totals,
        );
    }

    #[test]
    fn sparse_lda_bucket_sampling_preserves_assignments_and_counts() {
        let data = corpus();
        let mut model = SparseLDA::new(2, 12, 73);
        model.burn_in = 4;
        model.sampling_interval = 2;
        let result = model.fit(&data).unwrap();
        assert_eq!(result.samples, 4);
        assert_eq!(result.assignments.iter().map(Vec::len).sum::<usize>(), 8);
        assert_count_conservation(&result.document_topic, 8);
        assert_count_conservation(&result.topic_word, 8);
        assert_eq!(result.topic_totals.iter().sum::<usize>(), 8);
        assert_mass_conservation(&result.mean_document_topic, 8.0);
        assert_mass_conservation(&result.mean_topic_word, 8.0);
        assert_assignments_match_counts(
            &data,
            &result.assignments,
            &result.document_topic,
            &result.topic_word,
            &result.topic_totals,
        );
    }

    #[test]
    fn alias_lda_cached_proposals_preserve_token_and_count_consistency() {
        let data = corpus();
        let mut model = AliasLDA::new(2, 10, 91);
        model.burn_in = 3;
        model.sampling_interval = 2;
        model.mh_steps = 2;
        model.proposal_refresh_interval = 2;
        let result = model.fit(&data).unwrap();
        assert_eq!(result.samples, 4);
        assert_eq!(result.assignments.iter().map(Vec::len).sum::<usize>(), 8);
        assert_count_conservation(&result.document_topic, 8);
        assert_count_conservation(&result.topic_word, 8);
        assert_eq!(result.topic_totals.iter().sum::<usize>(), 8);
        assert_mass_conservation(&result.mean_document_topic, 8.0);
        assert_mass_conservation(&result.mean_topic_word, 8.0);
        assert_assignments_match_counts(
            &data,
            &result.assignments,
            &result.document_topic,
            &result.topic_word,
            &result.topic_totals,
        );
    }

    #[test]
    fn light_lda_alternating_proposals_preserve_token_and_count_consistency() {
        let data = corpus();
        let mut model = LightLDA::new(2, 10, 92);
        model.burn_in = 3;
        model.sampling_interval = 2;
        model.mh_steps = 2;
        let result = model.fit(&data).unwrap();
        assert_eq!(result.samples, 4);
        assert_eq!(result.assignments.iter().map(Vec::len).sum::<usize>(), 8);
        assert_count_conservation(&result.document_topic, 8);
        assert_count_conservation(&result.topic_word, 8);
        assert_eq!(result.topic_totals.iter().sum::<usize>(), 8);
        assert_mass_conservation(&result.mean_document_topic, 8.0);
        assert_mass_conservation(&result.mean_topic_word, 8.0);
    }

    #[test]
    fn ad_lda_parallel_shards_reduce_to_consistent_global_counts() {
        let data = corpus();
        let mut model = ADLDA::new(2, 8, 93);
        model.workers = 2;
        model.burn_in = 2;
        model.sampling_interval = 2;
        let result = model.fit(&data).unwrap();
        assert_eq!(result.samples, 3);
        assert_eq!(result.assignments.iter().map(Vec::len).sum::<usize>(), 8);
        assert_count_conservation(&result.document_topic, 8);
        assert_count_conservation(&result.topic_word, 8);
        assert_eq!(result.topic_totals.iter().sum::<usize>(), 8);
        assert_mass_conservation(&result.mean_document_topic, 8.0);
        assert_mass_conservation(&result.mean_topic_word, 8.0);
        assert_eq!(
            result.topic_totals,
            result.topic_word.iter().map(|row| row.iter().sum::<usize>()).collect::<Vec<_>>()
        );
        assert_assignments_match_counts(
            &data,
            &result.assignments,
            &result.document_topic,
            &result.topic_word,
            &result.topic_totals,
        );
    }

    #[test]
    fn fast_and_fplus_gibbs_keep_assignments_consistent_with_counts() {
        let data = corpus();
        let mut fast = FastLDA::new(3, 10, 102);
        fast.burn_in = 3;
        fast.sampling_interval = 2;
        let result = fast.fit(&data).unwrap();
        assert_assignments_match_counts(
            &data,
            &result.assignments,
            &result.document_topic,
            &result.topic_word,
            &result.topic_totals,
        );
        assert_eq!(result.samples, 4);

        let mut fplus = FPlusLDA::new(3, 10, 103);
        fplus.burn_in = 3;
        fplus.sampling_interval = 2;
        let result = fplus.fit(&data).unwrap();
        assert_assignments_match_counts(
            &data,
            &result.assignments,
            &result.document_topic,
            &result.topic_word,
            &result.topic_totals,
        );
        assert_eq!(result.samples, 4);
    }

    #[test]
    fn scvb0_stochastic_statistics_and_responsibilities_are_well_formed() {
        let data = corpus();
        let mut model = Scvb0::new(3, 4, 1, 104);
        model.burn_in = 1;
        let result = model.fit(&data).unwrap();
        assert!(result.updates > 0);
        assert_mass_conservation(&result.document_topic, 8.0);
        let min_topic_total = result.topic_totals.iter().copied().fold(f64::INFINITY, f64::min);
        let max_topic_total = result.topic_totals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(max_topic_total - min_topic_total > 1e-8);
        for row in result.assignments.iter().flatten() {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        }
        for row in &result.topic_word {
            assert!(row.iter().all(|x| x.is_finite() && *x >= 0.0));
        }
    }

    #[test]
    fn plsi_em_returns_normalized_mixtures_and_finite_likelihood() {
        let result = Plsi::new(3, 30, 105).fit(&corpus()).unwrap();
        assert!(result.log_likelihood.is_finite());
        for row in result.document_topic.iter().chain(&result.topic_word) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        }
        for row in result.assignments.iter().flatten() {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        }
        assert!((result.topic_totals.iter().sum::<f64>() - 8.0).abs() < 1e-8);
    }

    #[test]
    fn lsi_truncated_svd_recovers_the_leading_singular_directions() {
        let corpus =
            TopicCorpus::from_csr(vec![0, 1, 2, 3], vec![0, 1, 2], vec![1, 2, 3], 3).unwrap();
        let mut model = Lsi::new(2, 106);
        model.weighting = LsiWeighting::Raw;
        model.oversampling = 1;
        model.power_iterations = 3;
        let result = model.fit(&corpus).unwrap();
        assert_eq!(result.document_embeddings.len(), 3);
        assert_eq!(result.term_components.len(), 2);
        assert!((result.singular_values[0] - 3.0).abs() < 1e-8);
        assert!((result.singular_values[1] - 2.0).abs() < 1e-8);
        assert!(result.singular_values[0] >= result.singular_values[1]);
        for row in &result.term_components {
            assert!((row.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-8);
        }
    }

    #[test]
    fn variational_methods_preserve_token_mass_and_normalize_assignments() {
        let data = corpus();
        let cvb = Cvb::new(2, 15, 15).fit(&data).unwrap();
        let cvb0 = Cvb0::new(2, 15, 15).fit(&data).unwrap();
        let vb = MeanFieldVariationalBayes::new(2, 15).fit(&data).unwrap();
        let mut fast_vb = MeanFieldVariationalBayes::new(2, 15);
        fast_vb.digamma = DigammaApproximation::Fast;
        let fast_vb = fast_vb.fit(&data).unwrap();
        let online = OnlineVb::new(2, 2, 1, 15).fit(&data).unwrap();
        assert_mass_conservation(&cvb.document_topic, 8.0);
        assert_mass_conservation(&cvb.topic_word, 8.0);
        assert_mass_conservation(&cvb0.document_topic, 8.0);
        assert_mass_conservation(&cvb0.topic_word, 8.0);
        assert_mass_conservation(&vb.document_topic, 8.0);
        assert_mass_conservation(&fast_vb.document_topic, 8.0);
        assert_mass_conservation(&online.document_topic, 8.0);
        assert!((online.topic_totals[0] - online.topic_totals[1]).abs() > 1e-8);
        for totals in [&cvb.topic_totals, &cvb0.topic_totals, &vb.topic_totals] {
            assert!(totals[0].is_finite() && totals[1].is_finite());
            assert!((totals[0] - totals[1]).abs() > 1e-8);
        }
        for row in cvb
            .assignments
            .iter()
            .chain(&cvb0.assignments)
            .chain(&vb.assignments)
            .chain(&fast_vb.assignments)
            .chain(&online.assignments)
            .flatten()
        {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        }
    }
}
