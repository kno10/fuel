use rand::RngExt;

/// A reusable topic-weight sampler. `prepare` receives the unnormalized
/// conditional weights for one token; `sample` draws or takes a transition
/// from the prepared distribution.
pub trait TopicSampler {
    fn prepare(&mut self, weights: &[f64]) -> Result<(), String>;

    fn sample<R: RngExt + ?Sized>(&mut self, current: usize, rng: &mut R) -> usize;
}

/// Exact categorical sampling by cumulative weights.
#[derive(Clone, Debug, Default)]
pub struct CategoricalSampler {
    weights: Vec<f64>,
    total: f64,
}

impl TopicSampler for CategoricalSampler {
    fn prepare(&mut self, weights: &[f64]) -> Result<(), String> {
        validate_weights(weights)?;
        self.weights.clear();
        self.weights.extend_from_slice(weights);
        self.total = weights.iter().sum();
        Ok(())
    }

    fn sample<R: RngExt + ?Sized>(&mut self, _current: usize, rng: &mut R) -> usize {
        let mut draw = rng.random::<f64>() * self.total;
        for (topic, &weight) in self.weights.iter().enumerate() {
            draw -= weight;
            if draw < 0.0 {
                return topic;
            }
        }
        self.weights.len() - 1
    }
}

/// Walker's alias method. Preparing a distribution costs O(K); each draw
/// then costs O(1), which is useful when sampling repeatedly from unchanged
/// weights. Gibbs topic conditionals usually change after every token.
#[derive(Clone, Debug, Default)]
pub struct WalkerAliasSampler {
    probability: Vec<f64>,
    alias: Vec<usize>,
}

impl TopicSampler for WalkerAliasSampler {
    fn prepare(&mut self, weights: &[f64]) -> Result<(), String> {
        validate_weights(weights)?;
        let n = weights.len();
        let total: f64 = weights.iter().sum();
        self.probability.resize(n, 0.0);
        self.alias.resize(n, 0);
        let mut scaled: Vec<f64> = weights.iter().map(|w| w * n as f64 / total).collect();
        let mut small = Vec::new();
        let mut large = Vec::new();
        for (i, &weight) in scaled.iter().enumerate() {
            if weight < 1.0 {
                small.push(i);
            } else {
                large.push(i);
            }
        }
        while !small.is_empty() && !large.is_empty() {
            let s = small.pop().expect("small is non-empty");
            let l = large.pop().expect("large is non-empty");
            self.probability[s] = scaled[s];
            self.alias[s] = l;
            scaled[l] = scaled[l] + scaled[s] - 1.0;
            if scaled[l] < 1.0 {
                small.push(l);
            } else {
                large.push(l);
            }
        }
        for i in small.into_iter().chain(large) {
            self.probability[i] = 1.0;
            self.alias[i] = i;
        }
        Ok(())
    }

    fn sample<R: RngExt + ?Sized>(&mut self, _current: usize, rng: &mut R) -> usize {
        let column = rng.random_range(0..self.probability.len());
        if rng.random::<f64>() < self.probability[column] { column } else { self.alias[column] }
    }
}

/// Metropolis-Hastings transition with a uniform, symmetric topic proposal.
/// A single transition is not an independent categorical draw; repeated Gibbs
/// updates preserve the desired conditional as the stationary distribution.
#[derive(Clone, Debug)]
pub struct MetropolisHastingsSampler {
    pub steps: usize,
    weights: Vec<f64>,
}

impl MetropolisHastingsSampler {
    pub fn new(steps: usize) -> Self { Self { steps, weights: Vec::new() } }
}

impl TopicSampler for MetropolisHastingsSampler {
    fn prepare(&mut self, weights: &[f64]) -> Result<(), String> {
        validate_weights(weights)?;
        self.weights.clear();
        self.weights.extend_from_slice(weights);
        Ok(())
    }

    fn sample<R: RngExt + ?Sized>(&mut self, current: usize, rng: &mut R) -> usize {
        let mut topic = current;
        for _ in 0..self.steps {
            let proposal = rng.random_range(0..self.weights.len());
            let accept = if self.weights[topic] == 0.0 {
                self.weights[proposal] > 0.0
            } else {
                rng.random::<f64>() < (self.weights[proposal] / self.weights[topic]).min(1.0)
            };
            if accept {
                topic = proposal;
            }
        }
        topic
    }
}

fn validate_weights(weights: &[f64]) -> Result<(), String> {
    if weights.is_empty() || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err("topic weights must be a non-empty vector of finite non-negative values".into());
    }
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err("topic weights must have positive total mass".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand_pcg::Pcg32;

    use super::{CategoricalSampler, MetropolisHastingsSampler, TopicSampler, WalkerAliasSampler};

    fn frequencies<S: TopicSampler>(mut sampler: S) -> Vec<f64> {
        let weights = [1.0, 3.0, 6.0];
        sampler.prepare(&weights).unwrap();
        let mut rng = Pcg32::seed_from_u64(53);
        let mut counts = [0usize; 3];
        let mut current = 0;
        for _ in 0..50_000 {
            current = sampler.sample(current, &mut rng);
            counts[current] += 1;
        }
        counts.map(|count| count as f64 / 50_000.0).to_vec()
    }

    fn assert_matches_target(frequencies: &[f64]) {
        for (&actual, expected) in frequencies.iter().zip([0.1, 0.3, 0.6]) {
            assert!((actual - expected).abs() < 0.015, "{actual} differs from {expected}");
        }
    }

    #[test]
    fn categorical_and_walker_sampling_follow_the_requested_weights() {
        assert_matches_target(&frequencies(CategoricalSampler::default()));
        assert_matches_target(&frequencies(WalkerAliasSampler::default()));
    }

    #[test]
    fn metropolis_hastings_chain_has_the_requested_stationary_distribution() {
        assert_matches_target(&frequencies(MetropolisHastingsSampler::new(1)));
    }
}
