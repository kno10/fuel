/// Fast digamma approximation for positive arguments.
///
/// Uses the recurrence `psi(x + 1) = psi(x) + 1/x` until `x >= 6`, followed
/// by the asymptotic expansion from Bernardo's Algorithm AS 103. This is the
/// approximation used by scikit-learn's online LDA implementation.
pub(crate) fn digamma_fast(mut x: f64) -> f64 {
    const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

    if x <= 1e-6 {
        return -EULER_MASCHERONI - 1.0 / x;
    }

    let mut result = 0.0;
    while x < 6.0 {
        result -= 1.0 / x;
        x += 1.0;
    }

    let mut inverse = 1.0 / x;
    result += x.ln() - 0.5 * inverse;
    inverse *= inverse;
    result - inverse * (1.0 / 12.0 - inverse * (1.0 / 120.0 - inverse / 252.0))
}
