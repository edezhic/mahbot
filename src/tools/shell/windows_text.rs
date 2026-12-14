//! The platform's own text: how the bytes a program writes are read back.
//!
//! On unix this is the lossy UTF-8 reading the shell always had. On Windows the machine's own
//! programs write in the code page it uses for console output, so reading their bytes as UTF-8
//! alone yields replacement characters; [`decode`] uses the OEM code page the machine reports
//! (`GetOEMCP`) through the platform's own converter (`MultiByteToWideChar`), covering every page a
//! machine can be set to.
//!
//! The reading is per line: valid UTF-8 is untouched, and one line that is not does not make the
//! rest unreadable, because only that line is handed to the code page.
//!
//! Residuals are stated, not repaired: a line valid both as UTF-8 and in the code page reads as
//! UTF-8, a mostly-UTF-8 line with one bad byte is handed over whole, and a program that writes its
//! own encoding still reads back wrong. Reading an arbitrary file stays the read tool's own.

/// Decode one program's output bytes into the text the agent reads: the lines that are valid UTF-8
/// are kept byte for byte, each line that is not is handed to this platform's fallback whole.
pub(super) fn decode(bytes: &[u8]) -> String {
    decode_lines(bytes, decode_fallback)
}

/// The per-line reading, with the fallback as an argument so any host's test lane can drive both
/// halves of it.
fn decode_lines(bytes: &[u8], mut fallback: impl FnMut(&[u8]) -> String) -> String {
    let mut out = String::with_capacity(bytes.len());
    // The break is the reading's own, never the fallback's: `\n` is the same character under every
    // reading.
    let mut first = true;
    for line in bytes.split(|b| *b == b'\n') {
        if !first {
            out.push('\n');
        }
        first = false;
        match std::str::from_utf8(line) {
            Ok(text) => out.push_str(text),
            Err(_) => out.push_str(&fallback(line)),
        }
    }
    out
}

/// The reading of a line that is not UTF-8, for this platform.
#[cfg(not(windows))]
fn decode_fallback(bytes: &[u8]) -> String {
    lossy(bytes)
}

/// The reading of a line that is not UTF-8: the machine's console code page.
#[cfg(windows)]
fn decode_fallback(bytes: &[u8]) -> String {
    // SAFETY: `GetOEMCP` takes no arguments and touches no memory this module owns.
    let code_page = unsafe { windows_sys::Win32::Globalization::GetOEMCP() };
    // Zero reports nothing, and the converter would read it as the ANSI code page.
    if code_page == 0 {
        return lossy(bytes);
    }
    decode_code_page(bytes, code_page)
}

/// The reading of a line no converter describes, and the Windows backstop; nothing here may drop a
/// line of output a program has already written.
fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Convert one line with `code_page`; a byte the page does not define comes back as the converter's
/// substitute character.
#[cfg(windows)]
fn decode_code_page(bytes: &[u8], code_page: u32) -> String {
    // The capture cap is far below `i32::MAX`, so a line's length fits the platform's `int`.
    let Ok(len) = i32::try_from(bytes.len()) else {
        return lossy(bytes);
    };
    // SAFETY: both calls pass a pointer to a buffer of exactly `len` bytes with its length; the
    // second also passes a wide buffer of the size the first reported. Neither retains a pointer.
    let width = unsafe {
        windows_sys::Win32::Globalization::MultiByteToWideChar(
            code_page,
            0,
            bytes.as_ptr(),
            len,
            std::ptr::null_mut(),
            0,
        )
    };
    let Ok(code_units) = usize::try_from(width) else {
        return lossy(bytes);
    };
    if code_units == 0 {
        return lossy(bytes);
    }
    let mut wide = vec![0u16; code_units];
    // SAFETY: as above; `wide` holds the `width` code units the first call reported.
    let written = unsafe {
        windows_sys::Win32::Globalization::MultiByteToWideChar(
            code_page,
            0,
            bytes.as_ptr(),
            len,
            wide.as_mut_ptr(),
            width,
        )
    };
    match usize::try_from(written) {
        Ok(written) => {
            wide.truncate(written);
            String::from_utf16_lossy(&wide)
        }
        Err(_) => lossy(bytes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in for a code page: every byte stands for itself, so the fallback's input is
    /// readable.
    fn bytewise(bytes: &[u8]) -> String {
        bytes.iter().map(|b| char::from(*b)).collect()
    }

    /// A case for [`decode_lines`]: the capture, its fallback, and the text it must produce.
    struct DecodeCase {
        name: &'static str,
        input: &'static [u8],
        fallback: fn(&[u8]) -> String,
        expected: &'static str,
    }

    /// A valid UTF-8 line is kept byte for byte, whatever its neighbours are.
    #[test]
    fn valid_utf8_lines_are_kept_beside_lines_that_are_not() {
        // The middle line is genuinely not UTF-8: `\x80`/`\x81` are continuation bytes with no
        // lead.
        let mixed = b"ok: h\xc3\xa9llo\nnot utf-8: \x80\x81\nok: done\n";
        let cases: &[DecodeCase] = &[
            DecodeCase {
                name: "the lines around the one that is not UTF-8 are kept",
                input: mixed,
                fallback: bytewise,
                expected: "ok: héllo\nnot utf-8: \u{80}\u{81}\nok: done\n",
            },
            DecodeCase {
                name: "only the unreadable line takes the fallback's reading",
                input: mixed,
                fallback: |_| "<other>".to_string(),
                expected: "ok: héllo\n<other>\nok: done\n",
            },
        ];
        for case in cases {
            let decoded = decode_lines(case.input, case.fallback);
            assert_eq!(decoded, case.expected, "[{}]", case.name);
        }
    }

    /// A `\r` before a break belongs to the line the fallback is handed.
    #[test]
    fn the_inputs_own_line_breaks_are_left_where_they_were() {
        let cases: &[DecodeCase] = &[
            DecodeCase {
                name: "the break belongs to the reader, the \\r to the line",
                input: b"\xff\r\nplain",
                fallback: bytewise,
                expected: "\u{ff}\r\nplain",
            },
            DecodeCase {
                name: "an empty capture stays empty",
                input: b"",
                fallback: bytewise,
                expected: "",
            },
        ];
        for case in cases {
            let decoded = decode_lines(case.input, case.fallback);
            assert_eq!(decoded, case.expected, "[{}]", case.name);
        }
    }
}
