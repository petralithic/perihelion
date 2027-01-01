//! The game's programs and the pipelines built from them: what the shader text is made from
//! ([`text`]), what makes two pipelines the same ([`key`]), which programs the draws run now
//! ([`current`]) and the pipelines made so far ([`pipelines`]).

pub mod current;
pub mod ffi;
pub mod key;
pub mod pipelines;
pub mod text;

#[cfg(test)]
mod tests;
