// SPDX-License-Identifier: GPL-3.0-only

use std::{env, ffi::OsString, path::PathBuf};

use circom_witness_graph_builder::{
    generate_witness_graph_from_file_with_options, GraphBuildOptions,
};
use eyre::{eyre, Context as _};

fn usage() -> &'static str {
    "usage: circom-witness-graph-builder [--O1|--O2] [--prime bls12381|bn128] \
     [--compression-level LEVEL] <circuit> [output] [library paths...]\n\
     The prime defaults to CIRCOM_PRIME if set, otherwise bls12381."
}

/// A parsed command line. `None` from [`parse_cli`] means `--help` was requested.
#[derive(Debug)]
struct Cli {
    options: GraphBuildOptions,
    circuit: PathBuf,
    output: PathBuf,
    library_paths: Vec<PathBuf>,
}

/// Parses the arguments after the program name. `circom_prime` is the `CIRCOM_PRIME` value, read
/// only when `--prime` is absent.
fn parse_cli(
    arguments: impl IntoIterator<Item = OsString>,
    circom_prime: Option<OsString>,
) -> eyre::Result<Option<Cli>> {
    let mut arguments = arguments.into_iter().peekable();
    let mut options = GraphBuildOptions::default();
    let mut prime_flag = None;
    while let Some(argument) = arguments.peek().and_then(|argument| argument.to_str()) {
        match argument {
            "--O1" => {
                options.use_o1 = true;
                arguments.next();
            }
            "--O2" => {
                options.use_o1 = false;
                arguments.next();
            }
            "--prime" => {
                arguments.next();
                prime_flag = arguments
                    .next()
                    .ok_or_else(|| eyre!("--prime requires a Circom prime name"))?
                    .to_str()
                    .ok_or_else(|| eyre!("prime name is not valid UTF-8"))?
                    .parse()
                    .map(Some)?;
            }
            "--compression-level" => {
                arguments.next();
                let level = arguments
                    .next()
                    .ok_or_else(|| eyre!("--compression-level requires a signed integer"))?;
                options.compression_level = level
                    .to_str()
                    .ok_or_else(|| eyre!("compression level is not valid UTF-8"))?
                    .parse()
                    .wrap_err("compression level must be a signed integer")?;
            }
            "--help" | "-h" => return Ok(None),
            flag if flag.starts_with('-') => return Err(eyre!("unknown option {flag:?}")),
            _ => break,
        }
    }
    options.prime = match (prime_flag, circom_prime) {
        (Some(prime), _) => prime,
        (None, Some(prime)) => prime
            .to_str()
            .ok_or_else(|| eyre!("CIRCOM_PRIME is not valid UTF-8"))?
            .parse()
            .wrap_err("invalid CIRCOM_PRIME")?,
        (None, None) => options.prime,
    };
    let circuit = arguments
        .next()
        .map(PathBuf::from)
        .ok_or_else(|| eyre!(usage()))?;
    let output = arguments
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("graph.bin"));
    let library_paths = arguments.map(PathBuf::from).collect();
    Ok(Some(Cli {
        options,
        circuit,
        output,
        library_paths,
    }))
}

fn main() -> eyre::Result<()> {
    let Some(cli) = parse_cli(env::args_os().skip(1), env::var_os("CIRCOM_PRIME"))? else {
        println!("{}", usage());
        return Ok(());
    };
    let graph = generate_witness_graph_from_file_with_options(
        &cli.circuit,
        &cli.library_paths,
        cli.options,
    )?;
    std::fs::write(&cli.output, graph)
        .wrap_err_with(|| format!("failed to write graph to {}", cli.output.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use circom_witness_graph_builder::CircomPrime;

    use super::*;

    fn prime(circom_prime: Option<&str>, arguments: &[&str]) -> eyre::Result<CircomPrime> {
        let arguments = arguments
            .iter()
            .chain(&["circuit.circom"])
            .map(OsString::from)
            .collect::<Vec<_>>();
        let cli = parse_cli(arguments, circom_prime.map(OsString::from))?;
        Ok(cli.expect("not a --help invocation").options.prime)
    }

    #[test]
    fn prime_defaults_to_bls12_381() {
        assert_eq!(prime(None, &[]).unwrap(), CircomPrime::Bls12381);
    }

    #[test]
    fn circom_prime_selects_the_prime() {
        assert_eq!(prime(Some("bn128"), &[]).unwrap(), CircomPrime::Bn128);
        assert_eq!(prime(Some("bls12381"), &[]).unwrap(), CircomPrime::Bls12381);
    }

    #[test]
    fn prime_flag_overrides_circom_prime() {
        assert_eq!(
            prime(Some("bn128"), &["--prime", "bls12381"]).unwrap(),
            CircomPrime::Bls12381
        );
        assert_eq!(
            prime(Some("bls12381"), &["--prime", "bn128"]).unwrap(),
            CircomPrime::Bn128
        );
    }

    #[test]
    fn invalid_circom_prime_is_rejected() {
        let error = prime(Some("goldilocks"), &[]).unwrap_err();
        assert!(
            format!("{error:#}").contains("invalid CIRCOM_PRIME"),
            "{error:#}"
        );
    }

    #[test]
    fn circom_prime_is_ignored_when_unused() {
        assert_eq!(
            prime(Some("goldilocks"), &["--prime", "bn128"]).unwrap(),
            CircomPrime::Bn128
        );
        let help = parse_cli(
            [OsString::from("--help")],
            Some(OsString::from("goldilocks")),
        );
        assert!(help.unwrap().is_none());
    }
}
