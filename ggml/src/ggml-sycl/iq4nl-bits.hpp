#pragma once

#include <cstdint>

// kvalues_iq4nl by bit logic instead of a table: the 8 nibbles of a dword to their int8 values,
// low nibbles to the bytes of val1 and high nibbles to the bytes of val2, byte i from byte i.
// U is uint32_t, or an ESIMD simd<uint32_t, N> that decodes N dwords at once: only shifts,
// bitwise ops and one subtraction, all lane-wise.
//
// With u = value + 128: u >> 4 is code - [9 <= code <= 14], and each bit of u & 15 is a 4-input
// boolean function of the code, evaluated in place for all 8 nibbles. c9_14 is non-zero only for
// codes >= 9, so the subtraction never borrows across nibbles. Exact for all 16 codes.
template <typename U> __attribute__((always_inline)) inline void iq4nl_codes_to_int8(const U q4, U & val1, U & val2) {
    const U l1 = q4 << 1;
    const U l2 = q4 << 2;
    const U l3 = q4 << 3;
    const U r1 = q4 >> 1;
    const U r2 = q4 >> 2;
    const U r3 = q4 >> 3;

    // bits 0..3 of u; the arguments are the code bits 0..3 moved to that position
    // bit0(q0, q1, q2, q3) = ~(q2 ^ ((q0 | q2) & ~(q1 ^ (q3 & (q1 | ~q2)))))
    const U bit0 = ~(r2 ^ ((q4 | r2) & ~(r1 ^ (r3 & (r1 | ~r2)))));
    // bit1(q0, q1, q2, q3) = q0 ^ ((q0 & ~q1) | (q2 & ~(q0 ^ q3)))
    const U bit1 = l1 ^ ((l1 & ~q4) | (r1 & ~(l1 ^ r2)));
    // bit2(q0, q1, q2, q3) = (q0 & (q2 ^ q3)) | (q1 ^ (q2 | (q1 & q3)))
    const U bit2 = (l2 & (q4 ^ r1)) | (l1 ^ (q4 | (l1 & r1)));
    // bit3(q0, q1, q2, q3) = ~((q3 | ~(q1 ^ q2)) & ~(q0 ^ (q1 | (q0 & q2))))
    const U bit3 = ~((q4 | ~(l2 ^ l1)) & ~(l3 ^ (l2 | (l3 & l1))));

    const U b01 = (bit0 & 0x55555555u) | (bit1 & 0xaaaaaaaau);
    const U b23 = (bit2 & 0x55555555u) | (bit3 & 0xaaaaaaaau);
    const U lo  = (b01 & 0x33333333u) | (b23 & 0xccccccccu);

    const U c9_14 = r3 & ((q4 ^ r1) | (q4 ^ r2)) & 0x11111111u;
    const U hi    = (q4 - c9_14) ^ 0x88888888u; // remove the +128 offset

    val1 = (lo & 0x0f0f0f0fu) | ((hi << 4) & 0xf0f0f0f0u);
    val2 = ((lo >> 4) & 0x0f0f0f0fu) | (hi & 0xf0f0f0f0u);
}
