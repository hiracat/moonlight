use lua_derives::*;
use proc_macro::TokenStream;
use syn::{DeriveInput, parse_macro_input};

// #[proc_macro_derive(LuaRef, attributes(lua))]
// pub fn lua_reference(input: TokenStream) -> TokenStream {
//     let input = parse_macro_input!(input as DeriveInput);
//     derive_lua_reference(input).into()
// }
//
// #[proc_macro_derive(LuaVal, attributes(lua))]
// pub fn lua_value(input: TokenStream) -> TokenStream {
//     let input = parse_macro_input!(input as DeriveInput);
//     derive_lua_value(input).into()
// }
//
// #[proc_macro_derive(LuaUnion, attributes(lua))]
// pub fn derive_lua_union(input: TokenStream) -> TokenStream {
//     let input = parse_macro_input!(input as DeriveInput);
//     derive_lua_value(input).into()
// }
