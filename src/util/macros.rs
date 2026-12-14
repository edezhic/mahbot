//! Declarative macros for column-index constant generation.

/// Join literals with `", "`.
#[macro_export]
macro_rules! __columns_join {
    ($first:literal $(, $rest:literal)* $(,)?) => {
        concat!($first $(, ", ", $rest)*)
    };
}

/// Generate `COL_{prefix}_{name}` constants at their zero-based position.
#[macro_export]
macro_rules! __columns_gen {
    // Last column.
    ($vis:vis $prefix:ident $n:expr, $col:ident) => {
        ::paste::paste! {
            $vis const [<COL_ $prefix _ $col>]: usize = $n;
        }
    };
    // Recursive case: one constant, then the rest at `n + 1`.
    ($vis:vis $prefix:ident $n:expr, $col:ident, $($rest:ident),+) => {
        ::paste::paste! {
            $vis const [<COL_ $prefix _ $col>]: usize = $n;
        }
        $crate::__columns_gen!($vis $prefix $n + 1usize, $($rest),+);
    };
}

/// Generate a column-string constant and its `COL_*` index constants from one list — the single
/// source of truth for both, so a column is added once instead of in 3–4 places.
///
/// `columns!(MY_COLUMNS [MC] { FOO => "foo", BAR => "bar" })` yields `const MY_COLUMNS: &str =
/// "foo, bar";` plus `COL_MC_FOO = 0` and `COL_MC_BAR = 1`. Any SQL expression works as the
/// literal.
#[macro_export]
macro_rules! columns {
    (
        $(#[$attr:meta])*
        $vis:vis $name:ident [$prefix:ident] {
            $($col:ident => $sql:literal),+ $(,)?
        }
    ) => {
        $(#[$attr])*
        $vis const $name: &str = $crate::__columns_join!($($sql),+);

        $crate::__columns_gen!($vis $prefix 0usize, $($col),+);
    };
}

/// Generate a DB-backed store struct, its `open()` constructor and a global `store()` accessor.
///
/// The optional `post_open = $method` names an `async fn(&self) -> anyhow::Result<()>` called after
/// the connection is established, before the store is returned; it lives in a separate `impl`
/// block.
///
/// Every store opens the ONE consolidated database file via [`crate::db::open_consolidated_store`]:
/// no `db_name`/`schema` argument, no per-module `SCHEMA`, since schema changes are append-only
/// entries in [`crate::db::migrations`].
///
/// An arbitrary-block form is **not** provided: Rust `macro_rules!` hygiene prevents user-provided
/// `self` / `conn` tokens inside generated bodies; `post_open` avoids that.
#[macro_export]
macro_rules! define_store {
    (
        $(#[$attr:meta])*
        $vis:vis static $name:ident: $ty:ident,
        $(post_open = $method:ident,)?
        expect = $expect:expr,
    ) => {
        $(#[$attr])*
        #[derive(Clone, Debug)]
        $vis struct $ty {
            /// The connection; `pub` so a store outside this crate can share the handle.
            pub conn: $crate::db::Connection,
        }

        impl $ty {
            /// Open the consolidated domain database and return a **fresh** connection owned by
            /// this store — used by isolated `open_test_store!`.
            ///
            /// Intentionally **test-only**: production constructs the domain stores directly in
            /// [`crate::db::init_all_stores`], so the `dead_code` lint is silenced.
            #[allow(dead_code)]
            $vis async fn open(
                root: &std::path::Path,
            ) -> ::anyhow::Result<Self> {
                let conn = $crate::db::open_consolidated_store(root).await?;
                let this = Self { conn };
                $(this.$method().await?;)?
                Ok(this)
            }
        }

        $(#[$attr])*
        $vis static $name: ::tokio::sync::OnceCell<$ty> =
            ::tokio::sync::OnceCell::const_new();

        #[must_use]
        #[doc = concat!(
            "Get a reference to the global ",
            stringify!($name),
            " store.\n\n# Panics\n\nPanics if the store has not been initialized.",
        )]
        $vis fn store() -> &'static $ty {
            $name.get().expect($expect)
        }
    };
}
