//! Scalar fields that witnesses can be computed over.
//!
//! Every graph, node, and callback type is generic over a [`WitnessField`]. Each field has a
//! feature: BN254 (`bn254`, enabled by default) and BLS12-381 (`bls12-381`). At least one must be
//! enabled. Features are additive, so one build can use both fields.

use ark_ff::{BigInt, PrimeField};
use ruint::aliases::U256;

mod sealed {
    pub trait Sealed {}
}

/// Graph header field identifiers. They are part of the graph file format: never reuse one.
const BN254_ID: u8 = 0;
const BLS12_381_ID: u8 = 1;

/// Circom's prime names. Graph headers are mapped to them whether or not the field is compiled in.
pub(crate) const BN254_PRIME_NAME: &str = "bn128";
const BLS12_381_PRIME_NAME: &str = "bls12381";

/// A prime field supported by Circom and by this crate.
///
/// Field elements cross the public API as canonical [`U256`] values, so only fields whose
/// elements fit into four 64-bit limbs are supported. The trait is sealed: graph files record the
/// field they were built for, and that identifier must stay stable.
pub trait WitnessField: PrimeField<BigInt = BigInt<4>> + Into<U256> + sealed::Sealed {
    /// The field modulus.
    const M: U256 = U256::from_limbs(Self::MODULUS.0);
    /// Bit length of [`WitnessField::M`]. Circom masks bitwise operations and shifts to it.
    const FIELD_BITS: usize = Self::MODULUS_BIT_SIZE as usize;
    /// Circom's name for this prime (`circom --prime <name>`).
    const PRIME_NAME: &'static str;
    /// Human-readable field name for error messages.
    const DISPLAY_NAME: &'static str;
    /// Identifier stored in the last byte of the graph header.
    #[doc(hidden)]
    const FIELD_ID: u8;

    /// Converts a canonical value (below [`WitnessField::M`]) into the field without a range check.
    fn from_canonical(value: U256) -> Self;

    /// Converts any `U256` into the field, reducing it modulo [`WitnessField::M`] like Circom does
    /// for witness inputs.
    #[inline]
    fn from_u256_reduced(value: U256) -> Self {
        Self::from_canonical(if value < Self::M {
            value
        } else {
            value % Self::M
        })
    }

    /// Returns the canonical representative of this element.
    fn to_u256(self) -> U256 {
        self.into()
    }
}

#[cfg(feature = "bn254")]
impl sealed::Sealed for ark_bn254::Fr {}

#[cfg(feature = "bn254")]
impl WitnessField for ark_bn254::Fr {
    const PRIME_NAME: &'static str = BN254_PRIME_NAME;
    const DISPLAY_NAME: &'static str = "BN254";
    const FIELD_ID: u8 = BN254_ID;

    #[inline]
    fn from_canonical(value: U256) -> Self {
        Self::new(value.into())
    }
}

#[cfg(feature = "bls12-381")]
impl sealed::Sealed for ark_bls12_381::Fr {}

#[cfg(feature = "bls12-381")]
impl WitnessField for ark_bls12_381::Fr {
    const PRIME_NAME: &'static str = BLS12_381_PRIME_NAME;
    const DISPLAY_NAME: &'static str = "BLS12-381";
    const FIELD_ID: u8 = BLS12_381_ID;

    #[inline]
    fn from_canonical(value: U256) -> Self {
        Self::new(value.into())
    }
}

/// The field for tests that are not about one particular field: BN254 when it is compiled in.
#[cfg(all(test, feature = "bn254"))]
pub(crate) type TestField = ark_bn254::Fr;
#[cfg(all(test, not(feature = "bn254")))]
pub(crate) type TestField = ark_bls12_381::Fr;

/// Circom's prime name for a graph header field id, whether or not this build supports it.
pub(crate) fn prime_name(id: u8) -> Option<&'static str> {
    match id {
        BN254_ID => Some(BN254_PRIME_NAME),
        BLS12_381_ID => Some(BLS12_381_PRIME_NAME),
        _ => None,
    }
}

/// Human-readable name for a graph header field id.
pub(crate) fn field_name(id: u8) -> String {
    match id {
        BN254_ID => "BN254".to_owned(),
        BLS12_381_ID => "BLS12-381".to_owned(),
        other => format!("unknown field (id {other})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_field<F: WitnessField>() {
        let modulus: U256 = F::MODULUS.into();
        assert_eq!(modulus, F::M);
        assert_eq!(F::M.bit_len(), F::FIELD_BITS);
        assert_eq!((-F::ONE).to_u256(), F::M - U256::ONE);
        assert_eq!(F::from_canonical(U256::from(7_u64)), F::from(7_u64));
        assert_eq!(
            F::from_u256_reduced(F::M + U256::from(5_u64)),
            F::from(5_u64)
        );
        assert_eq!(F::from_u256_reduced(F::M), F::ZERO);
        assert_eq!(
            F::from_u256_reduced(U256::MAX),
            F::from_canonical(U256::MAX % F::M)
        );
        assert_eq!(field_name(F::FIELD_ID), F::DISPLAY_NAME);
        assert_eq!(prime_name(F::FIELD_ID), Some(F::PRIME_NAME));
    }

    #[cfg(feature = "bn254")]
    #[test]
    fn bn254_field_conversions_and_metadata() {
        check_field::<ark_bn254::Fr>();
    }

    #[cfg(feature = "bls12-381")]
    #[test]
    fn bls12_381_field_conversions_and_metadata() {
        check_field::<ark_bls12_381::Fr>();
    }
}
