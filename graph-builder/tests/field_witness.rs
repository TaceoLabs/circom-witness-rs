// SPDX-License-Identifier: GPL-3.0-only

//! Compares Rust and Circom WASM witnesses, for each supported field, on operations whose results
//! depend on the field's bit width (shifts, bitwise ops, signed comparisons, full-width bit
//! decomposition).

mod common;

use std::fs;

use circom_witness_graph_builder::{
    generate_witness_graph_from_file_with_options, CircomPrime, GraphBuildOptions,
};
use circom_witness_rs::{calculate_witness, init_graph_for, WitnessField};
use common::{circom_inputs, wasm_witnesses_for_prime, TempDir};
use ruint::aliases::U256;

/// `n` must be the bit length of the prime; the test appends the main component with the right
/// value.
const FIELD_OPS_CIRCUIT: &str = r#"pragma circom 2.0.0;

template FieldOps(n) {
    signal input a;
    signal input b;
    signal input s;
    signal output out[11];
    signal output bits[n];

    var lc = 0;
    var e = 1;
    for (var i = 0; i < n; i++) {
        bits[i] <-- (a >> i) & 1;
        bits[i] * (bits[i] - 1) === 0;
        lc += bits[i] * e;
        e = e + e;
    }
    lc === a;

    out[0] <-- a << s;
    out[1] <-- a >> s;
    out[2] <-- a & b;
    out[3] <-- a | b;
    out[4] <-- a ^ b;
    out[5] <-- ~a;
    out[6] <-- a < b;
    out[7] <-- a > b;
    out[8] <-- a \ (b + 2);
    out[9] <-- a % (b + 2);
    out[10] <-- a / b;
}
"#;

#[cfg(feature = "bn254")]
#[test]
fn bn254_field_width_sensitive_operations_match_wasm() {
    field_width_sensitive_operations_match_wasm::<circom_witness_rs::fields::Bn254>();
}

#[cfg(feature = "bls12-381")]
#[test]
fn bls12_381_field_width_sensitive_operations_match_wasm() {
    field_width_sensitive_operations_match_wasm::<circom_witness_rs::fields::Bls12_381>();
}

fn field_width_sensitive_operations_match_wasm<F: WitnessField>() {
    let prime: CircomPrime = F::PRIME_NAME.parse().unwrap();
    let temp = TempDir::new("field_ops");
    let circuit = temp.path().join("field_ops.circom");
    fs::write(
        &circuit,
        format!(
            "{FIELD_OPS_CIRCUIT}\ncomponent main = FieldOps({});\n",
            F::FIELD_BITS
        ),
    )
    .unwrap();

    let minus = |value: u64| F::M - U256::from(value);
    let half = F::M >> 1;
    let top_bit = U256::ONE << (F::FIELD_BITS - 1);
    let cases = [
        (
            "small values",
            U256::from(12345_u64),
            U256::from(678_u64),
            U256::from(3_u64),
        ),
        ("negative shift", minus(1), U256::from(2_u64), minus(1)),
        (
            "shift at last bit",
            minus(5),
            half,
            U256::from(F::FIELD_BITS - 1),
        ),
        (
            "shift at field width",
            top_bit + U256::from(7_u64),
            minus(1),
            U256::from(F::FIELD_BITS),
        ),
        (
            "signed comparison boundary",
            half + U256::ONE,
            half,
            minus(3),
        ),
        (
            "small value shifted to last bit",
            U256::from(7_u64),
            U256::from(9_u64),
            U256::from(F::FIELD_BITS - 1),
        ),
    ];
    let inputs = cases
        .iter()
        .map(|(_, a, b, s)| {
            serde_json::json!({ "a": a.to_string(), "b": b.to_string(), "s": s.to_string() })
                .to_string()
        })
        .collect::<Vec<_>>();
    let input_refs = inputs.iter().map(String::as_str).collect::<Vec<_>>();
    let wasm = wasm_witnesses_for_prime(F::PRIME_NAME, &circuit, "field_ops", &input_refs, &[]);
    let options = GraphBuildOptions {
        prime,
        ..GraphBuildOptions::default()
    };
    let graph_bytes =
        generate_witness_graph_from_file_with_options(&circuit, &[], options).unwrap();
    let graph = init_graph_for::<F>(&graph_bytes).unwrap();
    assert_eq!(wasm.len(), cases.len());
    for (((name, ..), input), wasm_witness) in cases.iter().zip(&inputs).zip(&wasm) {
        let rust_witness = calculate_witness(circom_inputs(input), &graph, None)
            .unwrap_or_else(|error| panic!("{}: {name}: {error:?}", F::PRIME_NAME));
        assert_eq!(
            rust_witness.len(),
            wasm_witness.len(),
            "{}: {name}",
            F::PRIME_NAME
        );
        for (index, (rust, wasm)) in rust_witness.iter().zip(wasm_witness).enumerate() {
            assert_eq!(
                rust,
                wasm,
                "{}: {name}: witness element {index}",
                F::PRIME_NAME
            );
        }
    }
}
