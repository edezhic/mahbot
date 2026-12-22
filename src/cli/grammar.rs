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

/// One flag's value: the inline `=` value when present, otherwise the next token — taken only when
/// needed, so an inline value never consumes the token after it.
pub(crate) fn flag_value(
    name: &str,
    inline: Option<&str>,
    rest: &mut std::slice::Iter<'_, String>,
) -> Result<String, String> {
    match inline {
        Some(value) => Ok(value.to_string()),
        None => rest.next().cloned().ok_or_else(|| flag_value_missing(name)),
    }
}

/// A value that is not a whole number of `unit`; names the flag, not the value.
pub(crate) fn bad_number(name: &str, unit: &str) -> String {
    format!("flag '--{name}' needs a whole number of {unit}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_value_takes_the_inline_value_without_consuming_the_next_token() {
        let tokens = vec!["next".to_string()];
        let mut rest = tokens.iter();
        assert_eq!(
            flag_value("name", Some("inline"), &mut rest).unwrap(),
            "inline"
        );
        assert_eq!(rest.next().map(String::as_str), Some("next"));
    }

    #[test]
    fn flag_value_reads_the_next_token_when_there_is_no_inline_value() {
        let tokens = vec!["value".to_string()];
        let mut rest = tokens.iter();
        assert_eq!(flag_value("name", None, &mut rest).unwrap(), "value");
        assert_eq!(
            flag_value("name", None, &mut rest),
            Err(flag_value_missing("name"))
        );
    }
}
