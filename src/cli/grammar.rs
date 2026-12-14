//! The product's flag grammar: a token is `--<flag>`, `--<flag>=<value>` or `--<flag> <value>`, and
//! its value is the next token VERBATIM — never echoed back if mistyped as a positional.
//! `-h`/`--help` counts only where a FLAG could stand. The refusals are worded here too, so
//! frontends cannot drift apart.
//!
//! Shared by [`crate::cli`] (including `mahbot trace`) and `mahbot audio`; the browser-automation
//! command ([`crate::chrome::cli`]) and the OpenRouter benchmark read their own flags.

pub(crate) fn is_help(token: &str) -> bool {
    token == "-h" || token == "--help"
}

pub(crate) enum Token<'a> {
    /// `-h`/`--help`.
    Help,
    /// `--<name>`, with any inline `=` value.
    Flag {
        name: &'a str,
        inline: Option<&'a str>,
    },
}

/// Read one token; `Err` is a non-flag, refused without being echoed.
pub(crate) fn read_token(token: &str) -> Result<Token<'_>, String> {
    if is_help(token) {
        return Ok(Token::Help);
    }
    let Some(spelled) = token.strip_prefix("--") else {
        return Err("unexpected argument where a '--flag' was expected".to_string());
    };
    Ok(match spelled.split_once('=') {
        Some((name, inline)) => Token::Flag {
            name,
            inline: Some(inline),
        },
        None => Token::Flag {
            name: spelled,
            inline: None,
        },
    })
}

pub(crate) fn unknown_flag(name: &str, operation: &str) -> String {
    format!("unknown flag '--{name}' for '{operation}'")
}

pub(crate) fn repeated_flag(name: &str) -> String {
    format!("flag '--{name}' was given more than once")
}

pub(crate) fn flag_value_missing(name: &str) -> String {
    format!("flag '--{name}' needs a value: '--{name} <value>'")
}

/// A value that is not a whole number of `unit`; names the flag, not the value.
pub(crate) fn bad_number(name: &str, unit: &str) -> String {
    format!("flag '--{name}' needs a whole number of {unit}")
}
