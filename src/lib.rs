//! Pure-Rust CPU gradient-boosted decision trees (`hyperbox`).
//!
//! Core leaf-wise and oblivious vector-leaf engine (scalar L2/Pseudo-Huber, asymmetric ordinal,
//! softmax, HL-Gauss, and GPD tail extrapolation, with optional linear leaves) is exported at the
//! crate root. The earlier soft-split oblivious tree prototype lives in [`soft`].

pub mod auto;
mod engine;
pub mod elo;
pub mod entity;
pub mod smooth;
pub mod soft;

pub use engine::*;

/// Current serialized artifact format version for `AutoModel`, `Model`, `TailExtrapolatedModel`, and `Binner`.
pub const ARTIFACT_FORMAT_VERSION: u32 = 2;

#[cfg(feature = "serde")]
pub(crate) fn default_format_version() -> u32 {
    ARTIFACT_FORMAT_VERSION
}

/// Validation and serialization errors returned by `hyperbox` training and inference APIs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VgbtError {
    EmptyInput(&'static str),
    DimensionMismatch { context: &'static str, expected: usize, got: usize },
    InvalidInput(String),
    FeatureLimitExceeded { got: usize, max: usize },
}

/// Alias for [`VgbtError`] under the crate's public name.
pub type HyperboxError = VgbtError;

impl std::fmt::Display for VgbtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VgbtError::EmptyInput(ctx) => write!(f, "empty input: {ctx}"),
            VgbtError::DimensionMismatch { context, expected, got } => {
                write!(f, "dimension mismatch in {context}: expected {expected}, got {got}")
            }
            VgbtError::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            VgbtError::FeatureLimitExceeded { got, max } => {
                write!(f, "feature count {got} exceeds maximum supported ({max})")
            }
        }
    }
}

impl std::error::Error for VgbtError {}

#[cfg(feature = "serde")]
pub(crate) mod serde_util {
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

    pub mod format_version {
        use super::*;

        pub fn serialize<S: Serializer>(val: &u32, s: S) -> Result<S::Ok, S::Error> {
            s.serialize_u32(*val)
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
            let v = u32::deserialize(d)?;
            if v == 0 || v > crate::ARTIFACT_FORMAT_VERSION {
                return Err(de::Error::custom(format!(
                    "unsupported hyperbox artifact format_version {v} (supported: 1..={})",
                    crate::ARTIFACT_FORMAT_VERSION
                )));
            }
            Ok(v)
        }
    }

    pub mod f64_nonfinite {
        use super::*;

        pub fn serialize<S: Serializer>(val: &f64, s: S) -> Result<S::Ok, S::Error> {
            if !s.is_human_readable() || val.is_finite() {
                s.serialize_f64(*val)
            } else if val.is_nan() {
                s.serialize_str("NaN")
            } else if val.is_sign_positive() {
                s.serialize_str("Infinity")
            } else {
                s.serialize_str("-Infinity")
            }
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
            if !d.is_human_readable() {
                return f64::deserialize(d);
            }
            struct V;
            impl<'de> de::Visitor<'de> for V {
                type Value = f64;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("a finite f64 or \"Infinity\"/\"-Infinity\"/\"NaN\"")
                }
                fn visit_f64<E: de::Error>(self, v: f64) -> Result<f64, E> {
                    Ok(v)
                }
                fn visit_i64<E: de::Error>(self, v: i64) -> Result<f64, E> {
                    Ok(v as f64)
                }
                fn visit_u64<E: de::Error>(self, v: u64) -> Result<f64, E> {
                    Ok(v as f64)
                }
                fn visit_unit<E: de::Error>(self) -> Result<f64, E> {
                    Ok(f64::NAN)
                }
                fn visit_none<E: de::Error>(self) -> Result<f64, E> {
                    Ok(f64::NAN)
                }
                fn visit_str<E: de::Error>(self, v: &str) -> Result<f64, E> {
                    match v {
                        "Infinity" | "inf" | "+inf" => Ok(f64::INFINITY),
                        "-Infinity" | "-inf" => Ok(f64::NEG_INFINITY),
                        "NaN" | "nan" => Ok(f64::NAN),
                        _ => Err(E::custom(format!("unexpected float token: {v}"))),
                    }
                }
            }
            d.deserialize_any(V)
        }
    }

    pub mod vec_f64_nonfinite {
        use super::*;

        #[derive(Serialize, Deserialize)]
        #[serde(transparent)]
        struct Item(#[serde(with = "f64_nonfinite")] f64);

        pub fn serialize<S: Serializer>(vals: &[f64], s: S) -> Result<S::Ok, S::Error> {
            use serde::ser::SerializeSeq;
            let mut seq = s.serialize_seq(Some(vals.len()))?;
            for &v in vals {
                seq.serialize_element(&Item(v))?;
            }
            seq.end()
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
            let items: Vec<Item> = Vec::deserialize(d)?;
            Ok(items.into_iter().map(|i| i.0).collect())
        }
    }

    pub mod bin_mid_norm {
        use super::*;

        pub fn serialize<S: Serializer>(vals: &[[f32; 256]], s: S) -> Result<S::Ok, S::Error> {
            use serde::ser::SerializeSeq;
            let mut seq = s.serialize_seq(Some(vals.len()))?;
            for arr in vals {
                seq.serialize_element(arr.as_slice())?;
            }
            seq.end()
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[f32; 256]>, D::Error> {
            let rows: Vec<Vec<f32>> = Vec::deserialize(d)?;
            let mut out = Vec::with_capacity(rows.len());
            for row in rows {
                let arr: [f32; 256] = row
                    .try_into()
                    .map_err(|v: Vec<f32>| de::Error::invalid_length(v.len(), &"256 bin_mid_norm entries"))?;
                out.push(arr);
            }
            Ok(out)
        }
    }
}

/// Solves the symmetric positive definite system a x = b in place by Cholesky; None if a pivot fails.
pub fn cholesky_solve(a: &mut [f64], b: &mut [f64], p: usize) -> Option<()> {
    for c in 0..p {
        let mut s = a[c * p + c];
        for t in 0..c {
            s -= a[c * p + t] * a[c * p + t];
        }
        if s <= 1e-12 {
            return None;
        }
        let d = s.sqrt();
        a[c * p + c] = d;
        for r in c + 1..p {
            let mut s = a[r * p + c];
            for t in 0..c {
                s -= a[r * p + t] * a[c * p + t];
            }
            a[r * p + c] = s / d;
        }
    }
    for r in 0..p {
        let mut s = b[r];
        for t in 0..r {
            s -= a[r * p + t] * b[t];
        }
        b[r] = s / a[r * p + r];
    }
    for r in (0..p).rev() {
        let mut s = b[r];
        for t in r + 1..p {
            s -= a[t * p + r] * b[t];
        }
        b[r] = s / a[r * p + r];
    }
    Some(())
}
