#[cfg(not(any(feature = "bn254", feature = "bls12-381")))]
compile_error!(
    "circom-witness-rs needs at least one scalar field: enable the `bn254` and/or `bls12-381` feature"
);

pub mod custom;
mod field;
pub mod graph;
#[cfg(feature = "bn254")]
mod legacy;
pub mod profile;
mod program;
#[doc(hidden)]
pub mod runtime;

use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
};

use eyre::{eyre, Context as _};
use ruint::aliases::U256;
use serde::{Deserialize, Serialize};

pub use crate::field::WitnessField;

/// Scalar field types accepted as the `F` parameter of graphs and callbacks.
pub mod fields {
    /// BN254's scalar field (Circom's `bn128`).
    #[cfg(feature = "bn254")]
    pub type Bn254 = ark_bn254::Fr;
    /// BLS12-381's scalar field (Circom's `bls12381`).
    #[cfg(feature = "bls12-381")]
    pub type Bls12_381 = ark_bls12_381::Fr;
}

/// The BN254 scalar field modulus. Use [`WitnessField::M`] for other fields.
#[cfg(feature = "bn254")]
pub const M: U256 = <ark_bn254::Fr as WitnessField>::M;
use crate::graph::Node;

pub type BlackBoxFunction<F> = Arc<dyn Fn(&[F]) -> F + Send + Sync + 'static>;

/// Format version 4. The last byte names the scalar field the graph was built for, so BN254 graphs
/// keep the header they always had.
const GRAPH_HEADER_PREFIX: &[u8; 7] = b"CWGR\x04PZ";

const fn graph_header<F: WitnessField>() -> [u8; 8] {
    let mut header = *b"CWGR\x04PZ\0";
    header[7] = F::FIELD_ID;
    header
}
const GRAPH_MAGIC: &[u8; 4] = b"CWGR";
#[doc(hidden)]
pub const DEFAULT_GRAPH_COMPRESSION_LEVEL: i32 = 19;

#[doc(hidden)]
pub fn validate_graph_compression_level(compression_level: i32) -> eyre::Result<()> {
    let supported_levels = zstd::compression_level_range();
    if supported_levels.contains(&compression_level) {
        Ok(())
    } else {
        Err(eyre!(
            "zstd compression level {compression_level} is outside the supported range {}..={}",
            supported_levels.start(),
            supported_levels.end(),
        ))
    }
}
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HashSignalInfo {
    pub hash: u64,
    pub signalid: u64,
    pub signalsize: u64,
}

#[derive(Clone)]
pub struct Graph<F: WitnessField> {
    // The program is the executable source of truth. Fused graphs construct the semantically
    // equivalent node view only if the compatibility accessors are actually used.
    compatibility: OnceLock<CompatibilityGraph<F>>,
    pub input_mapping: Vec<HashSignalInfo>,
    program: program::Program<F>,
}

/// Stateful evaluator for repeated witnesses from the same graph.
///
/// Black-box callbacks are resolved when this is constructed, and execution buffers are retained
/// between calls. The witness returned by [`WitnessEvaluator::evaluate`] remains valid only until
/// the next evaluation on this object.
pub struct WitnessEvaluator<'graph, F: WitnessField> {
    graph: &'graph Graph<F>,
    black_boxes: program::BoundBlackBoxes<F>,
    workspace: program::EvaluationWorkspace<F>,
}

#[derive(Debug, Clone)]
struct CompatibilityGraph<F: WitnessField> {
    nodes: Vec<Node<F>>,
    signals: Vec<usize>,
}

impl<F: WitnessField> Graph<F> {
    fn compatibility(&self) -> &CompatibilityGraph<F> {
        self.compatibility.get_or_init(|| {
            let (nodes, signals) = self
                .program
                .to_nodes()
                .expect("a validated witness program must expand into a valid node graph");
            CompatibilityGraph { nodes, signals }
        })
    }

    /// Returns the prepared node DAG. For fused graph files this is a semantically equivalent
    /// expansion and is not guaranteed to use the builder's original node indices.
    pub fn nodes(&self) -> &[Node<F>] {
        &self.compatibility().nodes
    }

    /// Returns witness outputs as indices into [`Graph::nodes`].
    pub fn signals(&self) -> &[usize] {
        &self.compatibility().signals
    }

    /// Evaluates a graph using an already populated positional input buffer.
    pub fn evaluate(
        &self,
        inputs: &[U256],
        bbfs: Option<&HashMap<String, BlackBoxFunction<F>>>,
    ) -> eyre::Result<Vec<U256>> {
        self.program.evaluate(inputs, bbfs)
    }

    /// Prepares a stateful evaluator that reuses allocations and resolves black-box callbacks once.
    pub fn evaluator(
        &self,
        bbfs: Option<&HashMap<String, BlackBoxFunction<F>>>,
    ) -> eyre::Result<WitnessEvaluator<'_, F>> {
        Ok(WitnessEvaluator {
            graph: self,
            black_boxes: self.program.bind_black_boxes(bbfs)?,
            workspace: program::EvaluationWorkspace::default(),
        })
    }

    /// Returns a graph that evaluates selected DAG regions with native Rust callbacks.
    ///
    /// Node IDs in each replacement refer to this graph's [`Graph::nodes`] view. Replacements are
    /// validated as closed subgraphs: every dependency entering a region must be listed as an
    /// input, and every covered value used outside it must be listed as an output.
    pub fn customize(&self, replacements: &[custom::NativeSubgraph<F>]) -> eyre::Result<Self> {
        self.apply_customizations(replacements, &[])
    }

    /// Starts a builder for combining native DAG replacements and dynamic runtime-function
    /// implementations in one customized graph.
    pub fn customizer(&self) -> custom::GraphCustomizer<'_, F> {
        custom::GraphCustomizer::new(self)
    }

    /// Names of dynamic Circom functions embedded in this graph's portable runtime IR.
    ///
    /// These are the names accepted by [`custom::RuntimeFunctionMatcher`].
    pub fn runtime_function_names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.program
            .runtime_functions()
            .iter()
            .map(|function| function.name.as_str())
    }

    pub(crate) fn apply_customizations(
        &self,
        replacements: &[custom::NativeSubgraph<F>],
        runtime_functions: &[custom::NativeRuntimeFunction<F>],
    ) -> eyre::Result<Self> {
        if replacements.is_empty() && runtime_functions.is_empty() {
            return Ok(self.clone());
        }
        if self.program.has_customizations() {
            return Err(eyre!(
                "a customized graph cannot be customized again; register all customizations on the original graph"
            ));
        }
        let mut compatibility = self.compatibility.get().cloned();
        let program = if replacements.is_empty() {
            self.program.clone()
        } else {
            let graph = self.compatibility();
            let resolved = custom::resolve(&graph.nodes, &graph.signals, replacements)?;
            compatibility = Some(graph.clone());
            program::compile_with_native(
                &graph.nodes,
                &graph.signals,
                &[],
                self.program.runtime_functions().to_vec(),
                &resolved,
            )?
            .prepare_evaluation()?
        }
        .with_native_runtime_functions(runtime_functions.to_vec())?;
        Ok(Self {
            compatibility: compatibility.map_or_else(OnceLock::new, OnceLock::from),
            input_mapping: self.input_mapping.clone(),
            program,
        })
    }

    /// Returns the number of compact runtime instructions after graph preparation and fusion.
    #[doc(hidden)]
    pub fn runtime_instruction_count(&self) -> usize {
        self.program.instruction_count()
    }
}

impl<F: WitnessField> WitnessEvaluator<'_, F> {
    /// Evaluates one witness, reusing buffers retained from previous calls.
    ///
    /// The returned slice is backed by this evaluator and is overwritten by its next evaluation.
    pub fn evaluate(&mut self, inputs: &[U256]) -> eyre::Result<&[U256]> {
        self.graph
            .program
            .evaluate_prepared(inputs, &self.black_boxes, &mut self.workspace)?;
        Ok(self.workspace.outputs())
    }

    pub(crate) fn evaluate_profiled(
        &mut self,
        inputs: &[U256],
        profile: &mut profile::ProfileCollector,
    ) -> eyre::Result<&[U256]> {
        self.graph.program.evaluate_prepared_profiled(
            inputs,
            &self.black_boxes,
            &mut self.workspace,
            profile,
        )?;
        Ok(self.workspace.outputs())
    }
}

#[doc(hidden)]
pub fn serialize_graph<F: WitnessField>(
    nodes: Vec<Node<F>>,
    signals: Vec<usize>,
    input_mapping: Vec<HashSignalInfo>,
) -> eyre::Result<Vec<u8>> {
    serialize_graph_with_runtime(nodes, signals, input_mapping, Vec::new())
}

#[doc(hidden)]
pub fn serialize_graph_with_runtime<F: WitnessField>(
    nodes: Vec<Node<F>>,
    signals: Vec<usize>,
    input_mapping: Vec<HashSignalInfo>,
    runtime_functions: Vec<runtime::RuntimeFunction>,
) -> eyre::Result<Vec<u8>> {
    serialize_graph_with_runtime_and_compression(
        nodes,
        signals,
        input_mapping,
        runtime_functions,
        DEFAULT_GRAPH_COMPRESSION_LEVEL,
    )
}

#[doc(hidden)]
pub fn serialize_graph_with_runtime_and_compression<F: WitnessField>(
    nodes: Vec<Node<F>>,
    signals: Vec<usize>,
    input_mapping: Vec<HashSignalInfo>,
    runtime_functions: Vec<runtime::RuntimeFunction>,
    compression_level: i32,
) -> eyre::Result<Vec<u8>> {
    validate_graph_compression_level(compression_level)?;
    // Graph generation pays for all generic fusion and scheduling once. The artifact contains the
    // exact executable layout so applications only decompress, deserialize, and validate it.
    let program = program::compile_for_serialization(&nodes, &signals, runtime_functions)?
        .prepare_evaluation()?;
    let (prepared, runtime_functions) = program.into_prepared()?;
    let postcard = postcard::to_stdvec(&(&prepared, &input_mapping, &runtime_functions))?;
    let compressed = zstd::bulk::compress(&postcard, compression_level)
        .wrap_err("failed to compress witness graph")?;
    let header = graph_header::<F>();
    let mut encoded = Vec::with_capacity(header.len() + compressed.len());
    encoded.extend_from_slice(&header);
    encoded.extend_from_slice(&compressed);
    Ok(encoded)
}

fn fnv1a(s: &str) -> u64 {
    let mut hash: u64 = 0xCBF29CE484222325;
    for c in s.bytes() {
        hash ^= c as u64;
        hash = hash.wrapping_mul(0x100000001B3);
    }
    hash
}

/// Loads a BN254 graph: either the current graph format or an unversioned v0.3.0-and-earlier graph.
///
/// Use [`init_graph_for`] to load a graph for another field.
#[cfg(feature = "bn254")]
pub fn init_graph(graph_bytes: &[u8]) -> eyre::Result<Graph<fields::Bn254>> {
    init_graph_for(graph_bytes)
}

/// Returns Circom's name for the prime a serialized graph was built for (`"bn128"` or
/// `"bls12381"`), so callers can pick the field to pass to [`init_graph_for`]. Unversioned
/// v0.3.0-and-earlier graphs are always `"bn128"`.
pub fn graph_prime(graph_bytes: &[u8]) -> eyre::Result<&'static str> {
    if !graph_bytes.starts_with(GRAPH_MAGIC) {
        return Ok(field::BN254_PRIME_NAME);
    }
    let field_id = graph_bytes
        .strip_prefix(GRAPH_HEADER_PREFIX.as_slice())
        .and_then(|rest| rest.first())
        .ok_or_else(|| eyre!("unsupported witness graph format"))?;
    field::prime_name(*field_id).ok_or_else(|| {
        eyre!(
            "witness graph was built for {}",
            field::field_name(*field_id)
        )
    })
}

/// Loads a graph built for the field `F`. Unversioned v0.3.0-and-earlier graphs are BN254-only and
/// need the `bn254` feature.
pub fn init_graph_for<F: WitnessField>(graph_bytes: &[u8]) -> eyre::Result<Graph<F>> {
    if !graph_bytes.starts_with(GRAPH_MAGIC) {
        return init_unversioned_graph(graph_bytes);
    }

    if let Some(&field_id) = graph_bytes
        .strip_prefix(GRAPH_HEADER_PREFIX.as_slice())
        .and_then(|rest| rest.first())
    {
        if field_id != F::FIELD_ID {
            return Err(eyre!(
                "witness graph was built for {}, but it is being loaded as {}",
                field::field_name(field_id),
                F::DISPLAY_NAME,
            ));
        }
    }
    let payload = graph_bytes
        .strip_prefix(graph_header::<F>().as_slice())
        .ok_or_else(|| eyre!("unsupported witness graph format"))?;
    let decompressed_size = zstd::zstd_safe::get_frame_content_size(payload)
        .map_err(|error| eyre!("invalid witness graph compression frame: {error:?}"))?
        .ok_or_else(|| eyre!("witness graph compression frame is missing its content size"))?;
    let decompressed_size = usize::try_from(decompressed_size)
        .map_err(|_| eyre!("witness graph is too large for this platform"))?;
    let mut decompressed = Vec::new();
    decompressed
        .try_reserve_exact(decompressed_size)
        .wrap_err("witness graph decompressed size cannot be allocated")?;
    let written = zstd::bulk::Decompressor::new()
        .wrap_err("failed to initialize witness graph decompressor")?
        .decompress_to_buffer(payload, &mut decompressed)
        .wrap_err("failed to decompress witness graph")?;
    if written != decompressed_size || decompressed.len() != decompressed_size {
        return Err(eyre!("witness graph decompressed to an unexpected size"));
    }
    let (prepared, input_mapping, runtime_functions): (
        program::PreparedProgram,
        Vec<HashSignalInfo>,
        Vec<runtime::RuntimeFunction>,
    ) = postcard::from_bytes(&decompressed).wrap_err("failed to decode prepared witness graph")?;
    let program = program::Program::from_prepared(prepared, runtime_functions)?;

    Ok(Graph {
        compatibility: OnceLock::new(),
        input_mapping,
        program,
    })
}

fn unversioned_graph_field_error<F: WitnessField>() -> eyre::Report {
    eyre!(
        "unversioned (v0.3.0-or-earlier) witness graphs are BN254-only, not {}",
        F::DISPLAY_NAME
    )
}

#[cfg(feature = "bn254")]
fn init_unversioned_graph<F: WitnessField>(graph_bytes: &[u8]) -> eyre::Result<Graph<F>> {
    let (nodes, signals, input_mapping) = legacy::decode::<F>(graph_bytes)?;
    let program =
        program::compile_for_serialization(&nodes, &signals, Vec::new())?.prepare_evaluation()?;
    Ok(Graph {
        compatibility: OnceLock::from(CompatibilityGraph { nodes, signals }),
        input_mapping,
        program,
    })
}

/// Without the `bn254` feature no field can load an unversioned graph.
#[cfg(not(feature = "bn254"))]
fn init_unversioned_graph<F: WitnessField>(_graph_bytes: &[u8]) -> eyre::Result<Graph<F>> {
    Err(unversioned_graph_field_error::<F>())
}

/// Calculates the number of needed inputs
pub fn get_inputs_size<F: WitnessField>(graph: &Graph<F>) -> usize {
    graph.program.input_count()
}

/// Allocates inputs vec with position 0 set to 1
pub fn get_inputs_buffer(size: usize) -> Vec<U256> {
    let mut inputs = vec![U256::ZERO; size];
    inputs[0] = U256::from(1);
    inputs
}

/// Calculates the position of the given signal in the inputs buffer
pub fn get_input_mapping<F: WitnessField>(
    input_list: &[String],
    graph: &Graph<F>,
) -> HashMap<String, usize> {
    try_get_input_mapping(input_list, graph).expect("input signal is missing from witness graph")
}

/// Fallible variant of [`get_input_mapping`] for command-line tools and untrusted input objects.
pub fn try_get_input_mapping<F: WitnessField>(
    input_list: &[String],
    graph: &Graph<F>,
) -> eyre::Result<HashMap<String, usize>> {
    let mut input_mapping = HashMap::new();
    for key in input_list {
        let h = fnv1a(key);
        let pos = graph
            .input_mapping
            .iter()
            .position(|x| x.hash == h)
            .ok_or_else(|| eyre!("input signal {key:?} is missing from witness graph"))?;
        let si = (graph.input_mapping[pos].signalid) as usize;
        input_mapping.insert(key.to_string(), si);
    }
    Ok(input_mapping)
}

/// Sets all provided inputs given the mapping and inputs buffer
pub fn populate_inputs(
    input_list: &HashMap<String, Vec<U256>>,
    input_mapping: &HashMap<String, usize>,
    input_buffer: &mut [U256],
) {
    for (key, value) in input_list {
        let start = input_mapping[key];
        let end = start + value.len();
        input_buffer[start..end].copy_from_slice(value);
    }
}

/// Calculate witness based on serialized graph and inputs
pub fn calculate_witness<F: WitnessField>(
    input_list: HashMap<String, Vec<U256>>,
    graph: &Graph<F>,
    bbfs: Option<&HashMap<String, BlackBoxFunction<F>>>,
) -> eyre::Result<Vec<U256>> {
    let mut inputs_buffer = get_inputs_buffer(get_inputs_size(graph));
    let input_names = input_list.keys().cloned().collect::<Vec<_>>();
    let input_mapping = get_input_mapping(&input_names, graph);
    populate_inputs(&input_list, &input_mapping, &mut inputs_buffer);
    graph.evaluate(&inputs_buffer, bbfs)
}

#[cfg(test)]
mod tests {
    use super::*;
    type Fr = crate::field::TestField;
    use crate::graph::Operation;

    fn graph_parts() -> (Vec<Node<Fr>>, Vec<usize>, Vec<HashSignalInfo>) {
        let nodes: Vec<Node<Fr>> = vec![
            Node::Input(0),
            Node::Input(1),
            Node::Op(Operation::Add, 0, 1),
            Node::Op(Operation::Mul, 2, 0),
            Node::BBF("bbf_test_0".to_owned(), vec![3, 1]),
        ];
        let signals = vec![4, 2, 3];
        let input_mapping = vec![HashSignalInfo {
            hash: 42,
            signalid: 1,
            signalsize: 1,
        }];
        (nodes, signals, input_mapping)
    }

    #[test]
    fn graph_header_records_the_field() {
        #[cfg(feature = "bn254")]
        assert_eq!(
            &graph_header::<fields::Bn254>(),
            b"CWGR\x04PZ\0",
            "BN254 header must stay backwards compatible"
        );
        #[cfg(feature = "bls12-381")]
        assert_eq!(&graph_header::<ark_bls12_381::Fr>(), b"CWGR\x04PZ\x01");
    }

    #[test]
    fn graph_for_another_field_is_rejected() {
        let (nodes, signals, input_mapping) = graph_parts();
        let mut encoded = serialize_graph(nodes, signals, input_mapping).unwrap();
        encoded[7] = <Fr as WitnessField>::FIELD_ID ^ 1;
        let error = init_graph_for::<Fr>(&encoded).err().unwrap().to_string();
        assert!(error.contains("witness graph was built for"), "{error}");
    }

    /// Exercises the compiled program (division batches, bit fusion, shifts, comparisons) for a
    /// field and compares it with the reference node evaluator.
    fn compiled_graph_matches_reference<F: WitnessField>() {
        let nodes: Vec<Node<F>> = vec![
            Node::Input(0),
            Node::Input(1),
            Node::Constant(U256::from(F::FIELD_BITS - 1)),
            Node::Op(Operation::Div, 0, 1),
            Node::Op(Operation::Shl, 0, 2),
            Node::Op(Operation::Shr, 0, 2),
            Node::Op(Operation::Band, 0, 1),
            Node::Op(Operation::Bxor, 0, 1),
            Node::Op(Operation::Bnot, 0, 0),
            Node::Op(Operation::Lt, 0, 1),
            Node::Op(Operation::Mul, 3, 7),
        ];
        let signals = (3..nodes.len()).collect::<Vec<_>>();
        let encoded = serialize_graph(nodes.clone(), signals.clone(), Vec::new()).unwrap();
        assert_eq!(encoded[7], F::FIELD_ID);
        let graph = init_graph_for::<F>(&encoded).unwrap();
        for inputs in [
            [U256::from(7_u64), U256::from(3_u64)],
            [F::M - U256::from(5_u64), F::M >> 1],
            [U256::ONE << (F::FIELD_BITS - 1), F::M - U256::ONE],
        ] {
            assert_eq!(
                graph.evaluate(&inputs, None).unwrap(),
                graph::evaluate(&nodes, &inputs, &signals, None).unwrap(),
            );
        }
    }

    /// Circom reduces witness inputs modulo the prime; both evaluators must do the same.
    fn unreduced_inputs_match_reduced_inputs<F: WitnessField>() {
        let nodes: Vec<Node<F>> = vec![
            Node::Input(0),
            Node::Input(1),
            Node::Op(Operation::Mul, 0, 1),
            Node::Op(Operation::Shr, 0, 1),
            Node::Op(Operation::Lt, 0, 1),
        ];
        let signals = vec![2, 3, 4];
        let graph = init_graph_for::<F>(
            &serialize_graph(nodes.clone(), signals.clone(), Vec::new()).unwrap(),
        )
        .unwrap();
        let reduced = [U256::from(9_u64), U256::from(2_u64)];
        let unreduced = [reduced[0] + F::M, reduced[1] + F::M + F::M];
        let expected = graph.evaluate(&reduced, None).unwrap();
        assert_eq!(graph.evaluate(&unreduced, None).unwrap(), expected);
        assert_eq!(
            graph::evaluate(&nodes, &unreduced, &signals, None).unwrap(),
            expected
        );
        assert_eq!(
            graph.evaluate(&[U256::MAX, U256::MAX], None).unwrap(),
            graph
                .evaluate(&[U256::MAX % F::M, U256::MAX % F::M], None)
                .unwrap()
        );

        let error = graph.evaluate(&reduced[..1], None).unwrap_err().to_string();
        assert!(error.contains("input buffer has 1 values"), "{error}");
        let error = graph::evaluate(&nodes, &reduced[..1], &signals, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("input buffer has 1 values"), "{error}");
    }

    #[test]
    fn compiled_bn254_graph_matches_reference() {
        compiled_graph_matches_reference::<Fr>();
        unreduced_inputs_match_reduced_inputs::<Fr>();
    }

    #[cfg(feature = "bls12-381")]
    #[test]
    fn compiled_bls12_381_graph_matches_reference() {
        compiled_graph_matches_reference::<ark_bls12_381::Fr>();
        unreduced_inputs_match_reduced_inputs::<ark_bls12_381::Fr>();
    }

    #[cfg(all(feature = "bn254", feature = "bls12-381"))]
    #[test]
    fn graphs_are_only_loaded_as_their_own_field() {
        type Bn254 = fields::Bn254;
        type Bls = fields::Bls12_381;
        let bn254 = serialize_graph(
            vec![
                Node::<Bn254>::Input(0),
                Node::Input(1),
                Node::Op(Operation::Add, 0, 1),
            ],
            vec![2],
            Vec::new(),
        )
        .unwrap();
        let bls = serialize_graph(
            vec![
                Node::<Bls>::Input(0),
                Node::Input(1),
                Node::Op(Operation::Add, 0, 1),
            ],
            vec![2],
            Vec::new(),
        )
        .unwrap();

        let error = init_graph_for::<Bls>(&bn254).err().unwrap().to_string();
        assert!(
            error.contains("built for BN254") && error.contains("as BLS12-381"),
            "{error}"
        );
        let error = init_graph_for::<Bn254>(&bls).err().unwrap().to_string();
        assert!(
            error.contains("built for BLS12-381") && error.contains("as BN254"),
            "{error}"
        );
        assert!(init_graph_for::<Bls>(&bls).is_ok());
    }

    #[test]
    fn graph_prime_reads_the_header() {
        // Every known field is named, whether or not this build supports it.
        assert_eq!(graph_prime(b"CWGR\x04PZ\0").unwrap(), "bn128");
        assert_eq!(graph_prime(b"CWGR\x04PZ\x01").unwrap(), "bls12381");
        assert!(graph_prime(b"CWGR\x04PZ\xc8").is_err());
        assert!(graph_prime(b"CWGR\x05PZ\0").is_err());
        // Unversioned v0.3 graphs.
        assert_eq!(graph_prime(b"\x07\0").unwrap(), "bn128");

        let (nodes, signals, input_mapping) = graph_parts();
        let encoded = serialize_graph(nodes, signals, input_mapping).unwrap();
        assert_eq!(
            graph_prime(&encoded).unwrap(),
            <Fr as WitnessField>::PRIME_NAME
        );
    }

    #[cfg(feature = "bls12-381")]
    #[test]
    fn unversioned_graphs_are_rejected_for_bls12_381() {
        let error = init_graph_for::<fields::Bls12_381>(b"\x07\0")
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("BN254-only, not BLS12-381"), "{error}");
    }

    #[test]
    fn fused_graph_round_trips_semantically() {
        let (nodes, signals, input_mapping) = graph_parts();
        let encoded =
            serialize_graph(nodes.clone(), signals.clone(), input_mapping.clone()).unwrap();
        assert!(encoded.starts_with(&graph_header::<Fr>()));

        let graph = init_graph_for::<Fr>(&encoded).unwrap();
        assert_eq!(graph.input_mapping, input_mapping);
        assert!(graph.compatibility.get().is_none());

        let mut bbfs = HashMap::<String, BlackBoxFunction<Fr>>::new();
        bbfs.insert(
            "bbf_test".to_owned(),
            Arc::new(|parameters: &[Fr]| parameters.iter().copied().sum()),
        );
        let inputs = [U256::from(3_u64), U256::from(5_u64)];
        assert_eq!(
            graph::evaluate(&nodes, &inputs, &signals, Some(&bbfs)).unwrap(),
            graph.evaluate(&inputs, Some(&bbfs)).unwrap()
        );
        assert!(graph.compatibility.get().is_none());
        assert_eq!(
            graph::evaluate(graph.nodes(), &inputs, graph.signals(), Some(&bbfs)).unwrap(),
            graph.evaluate(&inputs, Some(&bbfs)).unwrap()
        );
        assert!(graph.compatibility.get().is_some());

        let expected = graph.evaluate(&inputs, Some(&bbfs)).unwrap();
        let error = graph.evaluator(None).err().unwrap();
        assert!(error
            .to_string()
            .contains("no black box functions provided"));
        let mut evaluator = graph.evaluator(Some(&bbfs)).unwrap();
        drop(bbfs);

        let first = evaluator.evaluate(&inputs).unwrap();
        assert_eq!(first, expected);
        let output_allocation = first.as_ptr();
        let second = evaluator.evaluate(&inputs).unwrap();
        assert_eq!(second, expected);
        assert_eq!(second.as_ptr(), output_allocation);
    }

    #[test]
    fn graph_compression_level_is_selected_at_serialization_time() {
        let nodes: Vec<Node<Fr>> = vec![
            Node::Input(0),
            Node::Input(1),
            Node::Op(Operation::Add, 0, 1),
        ];
        let default = serialize_graph(nodes.clone(), vec![2], Vec::new()).unwrap();
        let explicit_default = serialize_graph_with_runtime_and_compression(
            nodes.clone(),
            vec![2],
            Vec::new(),
            Vec::new(),
            DEFAULT_GRAPH_COMPRESSION_LEVEL,
        )
        .unwrap();
        assert_eq!(default, explicit_default);

        let fast = serialize_graph_with_runtime_and_compression(
            nodes,
            vec![2],
            Vec::new(),
            Vec::new(),
            -5,
        )
        .unwrap();
        assert_eq!(
            init_graph_for::<Fr>(&fast)
                .unwrap()
                .evaluate(&[U256::from(2_u64), U256::from(3_u64)], None)
                .unwrap(),
            vec![U256::from(5_u64)]
        );

        let unsupported = zstd::compression_level_range()
            .end()
            .checked_add(1)
            .unwrap();
        assert!(serialize_graph_with_runtime_and_compression(
            vec![Node::<Fr>::Input(0)],
            vec![0],
            Vec::new(),
            Vec::new(),
            unsupported,
        )
        .is_err());
    }

    #[test]
    fn fused_graph_batches_independent_divisions() {
        let nodes: Vec<Node<Fr>> = vec![
            Node::Input(0),
            Node::Input(1),
            Node::Input(2),
            Node::Op(Operation::Add, 0, 1),
            Node::Op(Operation::Sub, 1, 2),
            Node::Op(Operation::Div, 0, 3),
            Node::Op(Operation::Div, 2, 4),
            Node::Op(Operation::Add, 5, 6),
            Node::Op(Operation::Div, 7, 1),
        ];
        let outputs = vec![5, 6, 7, 8];
        let inputs = [U256::from(6_u64), U256::from(5_u64), U256::from(2_u64)];
        let expected = graph::evaluate(&nodes, &inputs, &outputs, None).unwrap();
        let encoded = serialize_graph(nodes, outputs, Vec::new()).unwrap();
        let graph = init_graph_for::<Fr>(&encoded).unwrap();
        assert_eq!(graph.evaluate(&inputs, None).unwrap(), expected);
        let mut evaluator = graph.evaluator(None).unwrap();
        assert_eq!(evaluator.evaluate(&inputs).unwrap(), expected);
    }

    #[test]
    fn intermediate_and_unknown_graph_versions_are_rejected() {
        for bytes in [
            b"CWGR\x01DZ\0payload".as_slice(),
            b"CWGR\x02FZ\0payload".as_slice(),
            b"CWGR\x03FZ\0payload".as_slice(),
            b"CWGR\x05PZ\0payload".as_slice(),
        ] {
            let error = init_graph_for::<Fr>(bytes).err().unwrap();
            assert!(error
                .to_string()
                .contains("unsupported witness graph format"));
        }
    }
}
