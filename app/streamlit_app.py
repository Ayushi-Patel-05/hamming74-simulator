"""Streamlit interface:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st

from app.simulator import simulate
from app.experiments import make_plot
from db import database as db
from math_engine import hamming
from ds.bitops import text_to_bits, split_nibbles

st.set_page_config(page_title="Hamming (7,4) Simulator", layout="wide")
st.title("Hamming (7,4) Error-Correcting Code Simulator")
st.caption("Linear algebra over GF(2): generator matrix G, parity-check matrix H, syndrome decoding.")

conn = db.connect()
tab_sim, tab_math, tab_plot, tab_hist = st.tabs(
    ["Simulator", "Math: G, H, subspace", "Error-rate plot", "Database log"])

# ------------------------------------------------------------------ simulator
with tab_sim:
    text = st.text_input("Message", "Hello, Hamming!")
    c1, c2 = st.columns(2)
    p = c1.slider("Channel error rate (probability each bit flips)", 0.0, 0.5, 0.05, 0.005)
    seed_in = c2.number_input("Random seed (0 = random each time)", min_value=0, value=0, step=1)

    if st.button("Transmit", type="primary"):
        res = simulate(text, p, seed=int(seed_in) or None)
        mid = db.insert_message(conn, text, res.num_bits, res.num_blocks)
        tid = db.insert_transmission(conn, mid, res)
        st.session_state["last"] = (res, tid)

    if "last" in st.session_state:
        res, tid = st.session_state["last"]
        a, b, c = st.columns(3)
        a.subheader("Original");  a.code(res.original_text)
        b.subheader("Received (no code)"); b.code(res.received_text)
        c.subheader("Corrected (Hamming)"); c.code(res.corrected_text)

        m = st.columns(5)
        m[0].metric("Bits flipped (coded channel)", res.bits_flipped)
        m[1].metric("Blocks with errors", res.blocks_with_errors)
        m[2].metric("Blocks corrected", res.blocks_corrected)
        m[3].metric("Message-bit errors, no code", res.raw_bit_errors)
        m[4].metric("Message-bit errors, with code", res.residual_bit_errors)
        st.caption(f"Logged as transmission #{tid} (seed {res.seed}). "
                   "Blocks with 2+ flips exceed the code's power: they are miscorrected.")
        if res.log:
            st.dataframe(pd.DataFrame(res.log), width="stretch")

# ------------------------------------------------------------------ math
with tab_math:
    st.subheader("Matrices")
    g, h = st.columns(2)
    g.write("Generator matrix G (4 x 7):  codeword = message · G")
    g.dataframe(pd.DataFrame(hamming.G))
    h.write("Parity-check matrix H (3 x 7):  syndrome = H · received")
    h.dataframe(pd.DataFrame(hamming.H))

    st.subheader("The 16 codewords form a subspace")
    facts = hamming.verify_subspace()
    st.json(facts)
    words = hamming.all_codewords()
    msgs = [''.join(str((k >> (3 - i)) & 1) for i in range(4)) for k in range(16)]
    st.dataframe(pd.DataFrame({"message": msgs,
                               "codeword": [''.join(map(str, w)) for w in words]}))

    st.subheader("Syndrome lookup table")
    rows = [{"syndrome": format(s, "03b"),
             "bit in error": ("none" if pos < 0 else str(pos))}
            for s, pos in enumerate(hamming.TABLE.table)]
    st.dataframe(pd.DataFrame(rows))

# ------------------------------------------------------------------ plot
with tab_plot:
    n_blocks = st.select_slider("Blocks per point", [2000, 5000, 20000, 50000], 20000)
    if st.button("Run experiment"):
        fig, _ = make_plot(n_blocks=n_blocks)
        st.pyplot(fig)

# ------------------------------------------------------------------ history
with tab_hist:
    st.subheader("Recent transmissions")
    rows = db.recent_transmissions(conn, 50)
    if rows:
        st.dataframe(pd.DataFrame([dict(r) for r in rows]), width="stretch")
    else:
        st.info("Nothing logged yet. Transmit a message first.")
    st.subheader("Which syndromes have been seen?")
    hist = db.syndrome_histogram(conn)
    if hist:
        st.dataframe(pd.DataFrame([dict(r) for r in hist]))
