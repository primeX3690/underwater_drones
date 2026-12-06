// Mode B (hybrid glider swarm) node logic. Everything here is a port of core/uwmesh/swarm.py and is covered by
// known-answer tests generated from the Python reference (core/tools/gen_vectors.py).
pub mod allocation;
pub mod deadman;
pub mod heartbeat;
pub mod link_model;
#[cfg(test)]
mod kat_tests;
