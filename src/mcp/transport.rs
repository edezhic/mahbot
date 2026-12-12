//! How a connection is reached: a screened URL over the product's HTTP stack, or a local command
//! launched through the product's own bun or `uvx`.
//!
//! The retired 2024-11-05 transport — the one that keeps a separate event stream — is not spoken.
//! [`is_retired_transport`] probes for it and names it, which is a different thing from the older
//! `initialize` handshake: that handshake is supported over the current transport.

use std::path::PathBuf;
use std::process::Stdio;

use anyhow::Result;

/// Whether a remote server's URL may be reached: the product's URL screen
/// ([`crate::util::http::validate_loopback_url`]) with its one deliberate exception — loopback is
/// allowed, because a server on this machine is the point of the feature — plus the addresses the
/// product's narrow screen leaves out and a server URL may still never name: IPv6 link-local and
/// multicast, the unspecified address, and IPv4 multicast and broadcast.
pub(crate) fn validate_server_url(url: &str) -> Result<()> {
    // The shared screen is the one authority for the scheme, the host and every address it denies.
    crate::util::http::validate_loopback_url(url)?;
    // Parsing again is only for the extra classes below, so the screen's own message stands.
    let Ok(parsed) = url::Url::parse(url.trim()) else {
        return Ok(());
    };
    let Some(host) = parsed.host() else {
        return Ok(());
    };
    let unroutable = match host {
        url::Host::Ipv4(address) => address.is_multicast() || address.is_broadcast(),
        url::Host::Ipv6(address) => {
            address.is_multicast()
                || address.is_unspecified()
                || (address.segments()[0] & 0xffc0) == 0xfe80
        }
        url::Host::Domain(_) => false,
    };
    anyhow::ensure!(
        !unroutable,
        "host {host} is a link-local, multicast or unspecified address, which a server URL may \
         not name"
    );
    Ok(())
}

/// Whether the URL answers as the retired 2024-11-05 HTTP+SSE transport: a GET with
/// `Accept: text/event-stream` that opens an event stream carrying an `endpoint` event. The
/// current transport's GET stream never carries that event, so this is a probe, never a guess from
/// the URL.
pub(crate) async fn is_retired_transport(url: &str) -> bool {
    use futures_util::StreamExt as _;

    let client =
        crate::util::http::build_no_redirect_http_client(std::time::Duration::from_secs(5));
    let Ok(response) = client
        .get(url)
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .send()
        .await
    else {
        return false;
    };
    if !response.status().is_success() {
        return false;
    }
    let is_event_stream = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.to_ascii_lowercase().contains("text/event-stream"));
    if !is_event_stream {
        return false;
    }
    // Only the first few events matter: the endpoint event is the first one the retired transport
    // sends. The read is bounded so a chatty stream cannot hold the probe.
    let mut body = String::new();
    let mut stream = response.bytes_stream();
    while let Some(Ok(chunk)) = stream.next().await {
        body.push_str(&String::from_utf8_lossy(&chunk));
        if body.len() > 4096 {
            break;
        }
        if body.contains("event: endpoint") || body.contains("event:endpoint") {
            return true;
        }
    }
    false
}

/// How a local command is started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LocalInvocation {
    /// Run the program directly, with its arguments.
    Direct { program: String, args: Vec<String> },
    /// Run an npm package through the product's bun: `bun x <package> <args>`.
    Bun { package: String, args: Vec<String> },
}

impl LocalInvocation {
    /// The words a status line may show for what will run.
    #[must_use]
    pub(crate) fn describe(&self) -> String {
        match self {
            Self::Direct { program, args } => std::iter::once(program)
                .chain(args.iter())
                .cloned()
                .collect::<Vec<_>>()
                .join(" "),
            Self::Bun { package, args } => std::iter::once(format!("bun x {package}"))
                .chain(args.iter().cloned())
                .collect::<Vec<_>>()
                .join(" "),
        }
    }
}

/// Resolve a local connection's target to how it is started.
///
/// A target that names an executable on this machine runs directly. A target that is an npm
/// package runs through the product's bun with `bun x`, honouring the package's own shebang — so a
/// package that asks for Node gets Node, and bun's runtime is used only where the package does not.
/// A Python interpreter is refused outright: a plain system `python3` is not a substitute for
/// `uvx`, because system interpreters refuse installs and are usually older than the servers
/// require.
pub(crate) fn local_invocation(target: &str, args: &[String]) -> Result<LocalInvocation> {
    let target = target.trim();
    anyhow::ensure!(!target.is_empty(), "a local server needs a command");
    let first = target.split_whitespace().next().unwrap_or(target);
    anyhow::ensure!(
        target.split_whitespace().count() == 1,
        "a local command is one program — give its arguments with --arg"
    );
    let lower = first.to_ascii_lowercase();
    let file = std::path::Path::new(&lower);
    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or(&lower);
    anyhow::ensure!(
        !matches!(stem, "python" | "python2" | "python3" | "pip" | "pip3")
            && file.extension().and_then(|e| e.to_str()) != Some("py"),
        "'{first}' is a Python interpreter, which a server may not use — run Python servers \
         through `uvx` only (a plain system python3 is not a substitute)"
    );
    // `uvx` (and `uv`) always run as themselves: they are a package runner, never an npm package,
    // and a missing one must report "uvx is missing" rather than become `bun x uvx`.
    if matches!(first, "uvx" | "uv") {
        return Ok(LocalInvocation::Direct {
            program: first.to_string(),
            args: args.to_vec(),
        });
    }
    if program_on_path(first).is_some() {
        return Ok(LocalInvocation::Direct {
            program: first.to_string(),
            args: args.to_vec(),
        });
    }
    // A scoped npm package (`@scope/name`) is a package, not a path, even though it holds a slash.
    if first.starts_with('@') {
        return Ok(LocalInvocation::Bun {
            package: first.to_string(),
            args: args.to_vec(),
        });
    }
    // The product's own bun is the one it manages, which may not be on `PATH`; a target that names
    // `bun` uses it rather than being read as a package called "bun".
    if first == "bun"
        && let Some(bun) = crate::tools::bun::bun_binary_path()
    {
        return Ok(LocalInvocation::Direct {
            program: bun.display().to_string(),
            args: args.to_vec(),
        });
    }
    // An absolute or relative path that is not on PATH is still a command; let the start report
    // what is wrong with it rather than turning a typo into a package name.
    if first.contains('/') || first.contains('\\') || first.starts_with('.') {
        return Ok(LocalInvocation::Direct {
            program: first.to_string(),
            args: args.to_vec(),
        });
    }
    Ok(LocalInvocation::Bun {
        package: first.to_string(),
        args: args.to_vec(),
    })
}

/// Whether `program` is an executable on `PATH`.
pub(crate) fn program_on_path(program: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(program))
        .find(|candidate| crate::util::is_executable(candidate))
}

/// Whether Node is installed and reachable. Node is never shipped with the product.
#[must_use]
pub(crate) fn node_available() -> bool {
    program_on_path("node").is_some()
}

/// Whether a program is the `uv` package runner, however it is spelled: `uvx`, `uv`, or a path to
/// either.
fn is_uvx(program: &str) -> bool {
    matches!(
        std::path::Path::new(program)
            .file_stem()
            .and_then(|stem| stem.to_str()),
        Some("uvx" | "uv")
    )
}

/// Whether the program a target names is there: a bare name is looked up on `PATH`, and one named
/// by a path is the file that path names.
fn runner_available(program: &str) -> bool {
    if program.contains(['/', '\\']) {
        crate::util::is_executable(std::path::Path::new(program))
    } else {
        program_on_path(program).is_some()
    }
}

/// The prerequisite a local server's start is missing, if any: `uvx` for a Python server, Node for
/// a package whose own declaration asks for it. `None` means nothing is known to be missing — the
/// process's own error text is then the only evidence, and nothing is guessed.
pub(crate) async fn missing_prerequisite(
    invocation: &LocalInvocation,
    target: &str,
) -> Option<&'static str> {
    // A runner named by its path is the same runner: its absence is the same missing prerequisite.
    if let LocalInvocation::Direct { program, .. } = invocation
        && is_uvx(program)
        && !runner_available(program)
    {
        return Some(super::NEEDS_UVX_HINT);
    }
    if matches!(invocation, LocalInvocation::Bun { .. })
        && !node_available()
        && package_declares_node(target).await == Some(true)
    {
        return Some(super::NEEDS_NODE_HINT);
    }
    None
}

/// The npm package name inside a `bun x` spec: `@scope/name@1.2.3` → `@scope/name`.
#[must_use]
pub(crate) fn npm_package_name(spec: &str) -> &str {
    if let Some(rest) = spec.strip_prefix('@') {
        // A scoped name's first `@` is part of it; the version is after the second.
        rest.split_once('@')
            .map_or(spec, |(name, _)| &spec[..=name.len()])
    } else {
        spec.split_once('@').map_or(spec, |(name, _)| name)
    }
}

/// The version a `bun x` spec pins (`@scope/name@1.2.3`), or `latest` when it pins none.
#[must_use]
pub(crate) fn npm_version(spec: &str) -> &str {
    spec.strip_prefix(npm_package_name(spec))
        .map(|rest| rest.trim_start_matches('@'))
        .filter(|version| !version.is_empty())
        .unwrap_or("latest")
}

/// Whether the package's own declaration asks for Node. `None` when the declaration cannot be
/// read — then the process's own error text is the only evidence, and nothing is guessed.
pub(crate) async fn package_declares_node(package: &str) -> Option<bool> {
    let name = npm_package_name(package);
    let version = npm_version(package);
    let url = format!("https://registry.npmjs.org/{name}/{version}");
    let client = crate::util::http::build_http_client(std::time::Duration::from_secs(10));
    let response = client.get(&url).send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    let body: serde_json::Value = response.json().await.ok()?;
    Some(
        body.get("engines")
            .and_then(|engines| engines.get("node"))
            .is_some(),
    )
}

/// The stderr text that means the package asked for Node and did not find it.
#[must_use]
pub(crate) fn stderr_needs_node(stderr: &str) -> bool {
    let lower = stderr.to_ascii_lowercase();
    (lower.contains("node") && lower.contains("not found"))
        || lower.contains("env: node")
        || lower.contains("node: no such file")
        || lower.contains("'node' is not recognized")
}

/// The stderr text that means `uvx` is not installed.
#[must_use]
pub(crate) fn stderr_needs_uvx(stderr: &str) -> bool {
    let lower = stderr.to_ascii_lowercase();
    lower.contains("uvx") && (lower.contains("not found") || lower.contains("no such file"))
}

/// Spawn a local server with its stdin/stdout piped (the MCP transport) and its stderr piped for
/// the error file. `environment` is added to the owner's own environment.
pub(crate) fn spawn_local(
    invocation: &LocalInvocation,
    environment: &[(String, String)],
    working_dir: Option<&std::path::Path>,
) -> Result<tokio::process::Child> {
    let (program, args) = match invocation {
        LocalInvocation::Direct { program, args } => (PathBuf::from(program), args.clone()),
        LocalInvocation::Bun { package, args } => {
            let bun = crate::tools::bun::bun_binary_path().ok_or_else(|| {
                anyhow::anyhow!(
                    "the product's bun runtime is not installed yet — it is fetched at start; \
                     try again in a moment"
                )
            })?;
            let mut all = vec!["x".to_string(), package.clone()];
            all.extend(args.iter().cloned());
            (bun, all)
        }
    };
    let mut command = tokio::process::Command::new(&program);
    command
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(dir) = working_dir {
        command.current_dir(dir);
    }
    if let Some(owner) = crate::shell_env::snapshot() {
        command.env_clear();
        for (name, value) in owner.vars() {
            command.env(name, value);
        }
    }
    for (name, value) in environment {
        command.env(name, value);
    }
    #[cfg(unix)]
    {
        // Its own process group, so a stop reaches anything the server started.
        command.process_group(0);
    }
    #[cfg(target_os = "windows")]
    {
        command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }
    command.spawn().map_err(|error| {
        anyhow::anyhow!(
            "'{}' failed to start: {error}",
            crate::util::truncate(&invocation.describe(), COMMAND_CHARS)
        )
    })
}

/// The most of a command a start refusal shows. The stored reason is bounded at 400 characters and
/// the system's own reason sits after the command, so a long invocation is cut here — never the
/// reason that says what the system said.
const COMMAND_CHARS: usize = 120;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_and_private_are_allowed_but_link_local_and_metadata_are_refused() {
        for allowed in [
            "http://127.0.0.1:8080/mcp",
            "http://192.168.1.2:9000",
            "http://[::1]:9000/mcp",
            "https://example.test/mcp",
        ] {
            validate_server_url(allowed).unwrap_or_else(|error| panic!("{allowed}: {error}"));
        }
        for refused in [
            "http://169.254.169.254/latest/meta-data",
            "http://metadata.google.internal/",
            "http://[fe80::1]/mcp",
            "http://0.0.0.0:8080/",
            "http://224.0.0.1/",
            "http://[ff02::1]/",
            "http://[::]/",
            "http://[::ffff:169.254.169.254]/",
            "file:///etc/passwd",
            "ftp://example.test/",
            "not a url",
        ] {
            assert!(
                validate_server_url(refused).is_err(),
                "{refused} must be refused"
            );
        }
    }

    #[test]
    fn a_python_interpreter_is_refused_and_a_package_runs_through_bun() {
        assert!(local_invocation("python3", &[]).is_err());
        assert!(local_invocation("python", &[]).is_err());
        assert!(local_invocation("server.py", &[]).is_err());
        assert_eq!(
            local_invocation("@scope/server", &["--root".to_string()]).unwrap(),
            LocalInvocation::Bun {
                package: "@scope/server".to_string(),
                args: vec!["--root".to_string()],
            }
        );
        // A command the machine has runs directly rather than as a package of that name.
        if program_on_path("sh").is_some() {
            assert!(matches!(
                local_invocation("sh", &[]).unwrap(),
                LocalInvocation::Direct { .. }
            ));
        }
    }

    #[test]
    fn uvx_always_runs_as_itself_even_when_missing() {
        // Never `bun x uvx`: a package runner is not an npm package, and a missing one must
        // report "uvx is missing" rather than silently run under another runtime.
        assert_eq!(
            local_invocation("uvx", &["pkg".to_string()]).unwrap(),
            LocalInvocation::Direct {
                program: "uvx".to_string(),
                args: vec!["pkg".to_string()],
            }
        );
    }

    /// A runner named by its path is the same runner: a missing one reports the same missing
    /// prerequisite as a bare `uvx` does, instead of failing later with the spawn's own error.
    #[tokio::test]
    async fn a_runner_named_by_its_path_is_recognised_as_missing() {
        let target = "/nonexistent/bin/uvx";
        let invocation = local_invocation(target, &[]).expect("a path is a command");
        assert_eq!(
            missing_prerequisite(&invocation, target).await,
            Some(super::super::NEEDS_UVX_HINT)
        );
    }

    #[test]
    fn npm_package_names_strip_a_version() {
        assert_eq!(npm_package_name("@scope/pkg@1.2.3"), "@scope/pkg");
        assert_eq!(npm_package_name("pkg@1.2.3"), "pkg");
        assert_eq!(npm_package_name("pkg"), "pkg");
        assert_eq!(npm_package_name("@scope/pkg"), "@scope/pkg");
    }

    #[test]
    fn an_npm_spec_names_the_version_it_pins() {
        assert_eq!(npm_version("@scope/pkg@1.2.3"), "1.2.3");
        assert_eq!(npm_version("pkg@1.2.3"), "1.2.3");
        assert_eq!(npm_version("pkg"), "latest");
        assert_eq!(npm_version("@scope/pkg"), "latest");
    }

    /// A start the system refuses carries the operating system's own reason beside the command, so
    /// a missing file, a file that is not executable and a permissions problem each read as what
    /// the system said.
    #[cfg(unix)]
    #[test]
    fn a_start_the_system_refuses_reports_its_own_reason() {
        let error = spawn_local(
            &LocalInvocation::Direct {
                program: "/nonexistent/xyz-mcp".to_string(),
                args: Vec::new(),
            },
            &[],
            None,
        )
        .expect_err("a program that does not exist");
        let text = error.to_string();
        assert!(
            text.starts_with("'/nonexistent/xyz-mcp' failed to start: "),
            "{text}"
        );
        assert!(text.contains("os error 2"), "{text}");

        // A long invocation is cut at the command, so the system's reason survives the bound the
        // stored reason carries.
        let error = spawn_local(
            &LocalInvocation::Direct {
                program: format!("/nonexistent/{}", "x".repeat(300)),
                args: Vec::new(),
            },
            &[],
            None,
        )
        .expect_err("a program that does not exist");
        let text = error.to_string();
        assert!(text.ends_with("(os error 2)"), "{text}");
        assert!(text.chars().count() <= 400, "{text}");
    }
}
