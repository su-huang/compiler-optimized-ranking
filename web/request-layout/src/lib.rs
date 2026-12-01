//! Relative batch-duration bar geometry only; never model inference or telemetry.
//! Scalar f64 ABI keeps the browser integration dependency-free and inspectable.

/// Clamp a measured duration to a shared scale and return an SVG bar width.
/// Invalid/missing scales and durations produce an empty bar, not invented data.
#[no_mangle]
pub extern "C" fn bar_width(duration: f64, maximum: f64, available: f64) -> f64 {
    if !duration.is_finite()
        || !maximum.is_finite()
        || !available.is_finite()
        || duration < 0.0
        || maximum <= 0.0
        || available <= 0.0
    {
        return 0.0;
    }
    (duration / maximum).min(1.0) * available
}

#[cfg(test)]
mod tests {
    use super::bar_width;

    #[test]
    fn relative_scale() {
        assert_eq!(bar_width(5.0, 10.0, 620.0), 310.0);
        assert_eq!(bar_width(0.0, 10.0, 620.0), 0.0);
        assert_eq!(bar_width(10.0, 10.0, 620.0), 620.0);
    }

    #[test]
    fn clamps_overflow() {
        assert_eq!(bar_width(100.0, 10.0, 620.0), 620.0);
        assert_eq!(bar_width(f64::MAX, f64::MIN_POSITIVE, 620.0), 620.0);
    }

    #[test]
    fn rejects_invalid_values() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            assert_eq!(bar_width(invalid, 10.0, 620.0), 0.0);
            assert_eq!(bar_width(1.0, invalid, 620.0), 0.0);
            assert_eq!(bar_width(1.0, 10.0, invalid), 0.0);
        }
        assert_eq!(bar_width(1.0, 0.0, 620.0), 0.0);
        assert_eq!(bar_width(1.0, 10.0, 0.0), 0.0);
    }
}
