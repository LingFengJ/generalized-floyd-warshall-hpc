#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "transitive_closures.hpp"
#include "tc_packed_bdl_layout.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace {

bool all_packed_rows_full(const std::uint64_t* C,
                          const std::size_t n,
                          const std::size_t words_per_row) {
    const std::size_t words = n * words_per_row;
    for (std::size_t word = 0; word < words; ++word) {
        if (C[word] != UINT64_MAX) {
            return false;
        }
    }
    return true;
}

}  // namespace

void fw_tc_avx512_packed(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t vec_width = 8; // 8 * 64-bit = 512 bits

    const std::size_t words_per_row =
        (n + bits_per_word - 1) / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;

            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            std::size_t word = 0;

            // --- AVX-512 vector loop ---
            for (; word + vec_width <= words_per_row; word += vec_width) {
                __m512i vi = _mm512_loadu_si512((__m512i const*)(row_i + word));
                __m512i vk = _mm512_loadu_si512((__m512i const*)(row_k + word));

                vi = _mm512_or_si512(vi, vk);

                _mm512_storeu_si512((__m512i*)(row_i + word), vi);
            }
        }
    }
}

void fw_tc_avx512_packed_unrolled(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t vec_width = 8; // 8 * 64-bit = 512 bits
    constexpr std::size_t unroll = 4;

    const std::size_t words_per_row = n / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;

            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            std::size_t word = 0;
            for (; word + unroll * vec_width <= words_per_row;
                 word += unroll * vec_width) {
                __m512i vi0 = _mm512_load_si512((__m512i const*)(row_i + word));
                __m512i vk0 = _mm512_load_si512((__m512i const*)(row_k + word));
                __m512i vi1 =
                    _mm512_load_si512((__m512i const*)(row_i + word + vec_width));
                __m512i vk1 =
                    _mm512_load_si512((__m512i const*)(row_k + word + vec_width));
                __m512i vi2 =
                    _mm512_load_si512((__m512i const*)(row_i + word + 2 * vec_width));
                __m512i vk2 =
                    _mm512_load_si512((__m512i const*)(row_k + word + 2 * vec_width));
                __m512i vi3 =
                    _mm512_load_si512((__m512i const*)(row_i + word + 3 * vec_width));
                __m512i vk3 =
                    _mm512_load_si512((__m512i const*)(row_k + word + 3 * vec_width));

                vi0 = _mm512_or_si512(vi0, vk0);
                vi1 = _mm512_or_si512(vi1, vk1);
                vi2 = _mm512_or_si512(vi2, vk2);
                vi3 = _mm512_or_si512(vi3, vk3);

                _mm512_store_si512((__m512i*)(row_i + word), vi0);
                _mm512_store_si512((__m512i*)(row_i + word + vec_width), vi1);
                _mm512_store_si512((__m512i*)(row_i + word + 2 * vec_width), vi2);
                _mm512_store_si512((__m512i*)(row_i + word + 3 * vec_width), vi3);
            }

            for (; word + vec_width <= words_per_row; word += vec_width) {
                __m512i vi = _mm512_load_si512((__m512i const*)(row_i + word));
                __m512i vk = _mm512_load_si512((__m512i const*)(row_k + word));

                vi = _mm512_or_si512(vi, vk);

                _mm512_store_si512((__m512i*)(row_i + word), vi);
            }
        }
    }
}

void fw_tc_avx512_packed_store_skip(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t vec_width = 8; // 8 * 64-bit = 512 bits
    constexpr std::size_t unroll = 4;
    constexpr __mmask8 unchanged = 0xff;

    const std::size_t words_per_row = n / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;

            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            std::size_t word = 0;
            for (; word + unroll * vec_width <= words_per_row;
                 word += unroll * vec_width) {
                __m512i vi0 = _mm512_load_si512((__m512i const*)(row_i + word));
                __m512i vk0 = _mm512_load_si512((__m512i const*)(row_k + word));
                __m512i vi1 =
                    _mm512_load_si512((__m512i const*)(row_i + word + vec_width));
                __m512i vk1 =
                    _mm512_load_si512((__m512i const*)(row_k + word + vec_width));
                __m512i vi2 =
                    _mm512_load_si512((__m512i const*)(row_i + word + 2 * vec_width));
                __m512i vk2 =
                    _mm512_load_si512((__m512i const*)(row_k + word + 2 * vec_width));
                __m512i vi3 =
                    _mm512_load_si512((__m512i const*)(row_i + word + 3 * vec_width));
                __m512i vk3 =
                    _mm512_load_si512((__m512i const*)(row_k + word + 3 * vec_width));

                const __m512i merged0 = _mm512_or_si512(vi0, vk0);
                const __m512i merged1 = _mm512_or_si512(vi1, vk1);
                const __m512i merged2 = _mm512_or_si512(vi2, vk2);
                const __m512i merged3 = _mm512_or_si512(vi3, vk3);

                if (_mm512_cmpeq_epi64_mask(vi0, merged0) != unchanged) {
                    _mm512_store_si512((__m512i*)(row_i + word), merged0);
                }
                if (_mm512_cmpeq_epi64_mask(vi1, merged1) != unchanged) {
                    _mm512_store_si512((__m512i*)(row_i + word + vec_width),
                                       merged1);
                }
                if (_mm512_cmpeq_epi64_mask(vi2, merged2) != unchanged) {
                    _mm512_store_si512((__m512i*)(row_i + word + 2 * vec_width),
                                       merged2);
                }
                if (_mm512_cmpeq_epi64_mask(vi3, merged3) != unchanged) {
                    _mm512_store_si512((__m512i*)(row_i + word + 3 * vec_width),
                                       merged3);
                }
            }

            for (; word + vec_width <= words_per_row; word += vec_width) {
                const __m512i vi =
                    _mm512_load_si512((__m512i const*)(row_i + word));
                const __m512i vk =
                    _mm512_load_si512((__m512i const*)(row_k + word));
                const __m512i merged = _mm512_or_si512(vi, vk);

                if (_mm512_cmpeq_epi64_mask(vi, merged) != unchanged) {
                    _mm512_store_si512((__m512i*)(row_i + word), merged);
                }
            }
        }
    }
}

void fw_tc_avx512_packed_row_block4_basic(std::uint64_t* C,
                                          const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t vec_width = 8; // 8 * 64-bit = 512 bits
    constexpr std::size_t row_block = 4;

    const std::size_t words_per_row = n / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        std::size_t i = 0;
        for (; i + row_block <= n; i += row_block) {
            std::uint64_t* row0 = C + (i + 0) * words_per_row;
            std::uint64_t* row1 = C + (i + 1) * words_per_row;
            std::uint64_t* row2 = C + (i + 2) * words_per_row;
            std::uint64_t* row3 = C + (i + 3) * words_per_row;

            const bool active0 = (row0[k_word] & k_mask) != 0;
            const bool active1 = (row1[k_word] & k_mask) != 0;
            const bool active2 = (row2[k_word] & k_mask) != 0;
            const bool active3 = (row3[k_word] & k_mask) != 0;

            if (!(active0 || active1 || active2 || active3)) {
                continue;
            }

            for (std::size_t word = 0; word + vec_width <= words_per_row;
                 word += vec_width) {
                const __m512i vk =
                    _mm512_load_si512((__m512i const*)(row_k + word));
                if (active0) {
                    const __m512i vi =
                        _mm512_load_si512((__m512i const*)(row0 + word));
                    _mm512_store_si512((__m512i*)(row0 + word),
                                       _mm512_or_si512(vi, vk));
                }
                if (active1) {
                    const __m512i vi =
                        _mm512_load_si512((__m512i const*)(row1 + word));
                    _mm512_store_si512((__m512i*)(row1 + word),
                                       _mm512_or_si512(vi, vk));
                }
                if (active2) {
                    const __m512i vi =
                        _mm512_load_si512((__m512i const*)(row2 + word));
                    _mm512_store_si512((__m512i*)(row2 + word),
                                       _mm512_or_si512(vi, vk));
                }
                if (active3) {
                    const __m512i vi =
                        _mm512_load_si512((__m512i const*)(row3 + word));
                    _mm512_store_si512((__m512i*)(row3 + word),
                                       _mm512_or_si512(vi, vk));
                }
            }
        }

        for (; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            for (std::size_t word = 0; word + vec_width <= words_per_row;
                 word += vec_width) {
                const __m512i vi =
                    _mm512_load_si512((__m512i const*)(row_i + word));
                const __m512i vk =
                    _mm512_load_si512((__m512i const*)(row_k + word));
                _mm512_store_si512((__m512i*)(row_i + word),
                                   _mm512_or_si512(vi, vk));
            }
        }
    }
}

void fw_tc_avx512_packed_row_block4(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t vec_width = 8; // 8 * 64-bit = 512 bits
    constexpr std::size_t unroll = 4;
    constexpr std::size_t row_block = 4;

    const std::size_t words_per_row = n / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        std::size_t i = 0;
        for (; i + row_block <= n; i += row_block) {
            std::uint64_t* row0 = C + (i + 0) * words_per_row;
            std::uint64_t* row1 = C + (i + 1) * words_per_row;
            std::uint64_t* row2 = C + (i + 2) * words_per_row;
            std::uint64_t* row3 = C + (i + 3) * words_per_row;

            const bool active0 = (row0[k_word] & k_mask) != 0;
            const bool active1 = (row1[k_word] & k_mask) != 0;
            const bool active2 = (row2[k_word] & k_mask) != 0;
            const bool active3 = (row3[k_word] & k_mask) != 0;
            const unsigned active_mask = static_cast<unsigned>(active0) |
                                         (static_cast<unsigned>(active1) << 1) |
                                         (static_cast<unsigned>(active2) << 2) |
                                         (static_cast<unsigned>(active3) << 3);

            if (active_mask == 0) {
                continue;
            }

            std::size_t word = 0;
            for (; word + unroll * vec_width <= words_per_row;
                 word += unroll * vec_width) {
                const __m512i vk0 =
                    _mm512_load_si512((__m512i const*)(row_k + word));
                const __m512i vk1 =
                    _mm512_load_si512((__m512i const*)(row_k + word + vec_width));
                const __m512i vk2 = _mm512_load_si512(
                    (__m512i const*)(row_k + word + 2 * vec_width));
                const __m512i vk3 = _mm512_load_si512(
                    (__m512i const*)(row_k + word + 3 * vec_width));

                if (active0) {
                    _mm512_store_si512(
                        (__m512i*)(row0 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row0 + word)),
                            vk0));
                    _mm512_store_si512(
                        (__m512i*)(row0 + word + vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row0 + word + vec_width)),
                            vk1));
                    _mm512_store_si512(
                        (__m512i*)(row0 + word + 2 * vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row0 + word + 2 * vec_width)),
                            vk2));
                    _mm512_store_si512(
                        (__m512i*)(row0 + word + 3 * vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row0 + word + 3 * vec_width)),
                            vk3));
                }
                if (active1) {
                    _mm512_store_si512(
                        (__m512i*)(row1 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row1 + word)),
                            vk0));
                    _mm512_store_si512(
                        (__m512i*)(row1 + word + vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row1 + word + vec_width)),
                            vk1));
                    _mm512_store_si512(
                        (__m512i*)(row1 + word + 2 * vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row1 + word + 2 * vec_width)),
                            vk2));
                    _mm512_store_si512(
                        (__m512i*)(row1 + word + 3 * vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row1 + word + 3 * vec_width)),
                            vk3));
                }
                if (active2) {
                    _mm512_store_si512(
                        (__m512i*)(row2 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row2 + word)),
                            vk0));
                    _mm512_store_si512(
                        (__m512i*)(row2 + word + vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row2 + word + vec_width)),
                            vk1));
                    _mm512_store_si512(
                        (__m512i*)(row2 + word + 2 * vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row2 + word + 2 * vec_width)),
                            vk2));
                    _mm512_store_si512(
                        (__m512i*)(row2 + word + 3 * vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row2 + word + 3 * vec_width)),
                            vk3));
                }
                if (active3) {
                    _mm512_store_si512(
                        (__m512i*)(row3 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row3 + word)),
                            vk0));
                    _mm512_store_si512(
                        (__m512i*)(row3 + word + vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row3 + word + vec_width)),
                            vk1));
                    _mm512_store_si512(
                        (__m512i*)(row3 + word + 2 * vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row3 + word + 2 * vec_width)),
                            vk2));
                    _mm512_store_si512(
                        (__m512i*)(row3 + word + 3 * vec_width),
                        _mm512_or_si512(
                            _mm512_load_si512(
                                (__m512i const*)(row3 + word + 3 * vec_width)),
                            vk3));
                }
            }

            for (; word + vec_width <= words_per_row; word += vec_width) {
                const __m512i vk =
                    _mm512_load_si512((__m512i const*)(row_k + word));
                if (active0) {
                    _mm512_store_si512(
                        (__m512i*)(row0 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row0 + word)),
                            vk));
                }
                if (active1) {
                    _mm512_store_si512(
                        (__m512i*)(row1 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row1 + word)),
                            vk));
                }
                if (active2) {
                    _mm512_store_si512(
                        (__m512i*)(row2 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row2 + word)),
                            vk));
                }
                if (active3) {
                    _mm512_store_si512(
                        (__m512i*)(row3 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row3 + word)),
                            vk));
                }
            }
        }

        for (; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            for (std::size_t word = 0; word + vec_width <= words_per_row;
                 word += vec_width) {
                const __m512i vi =
                    _mm512_load_si512((__m512i const*)(row_i + word));
                const __m512i vk =
                    _mm512_load_si512((__m512i const*)(row_k + word));
                _mm512_store_si512((__m512i*)(row_i + word),
                                   _mm512_or_si512(vi, vk));
            }
        }
    }
}

void fw_tc_avx512_packed_row_block8_basic(std::uint64_t* C,
                                          const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t vec_width = 8; // 8 * 64-bit = 512 bits
    constexpr std::size_t row_block = 8;

    const std::size_t words_per_row = n / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        std::size_t i = 0;
        for (; i + row_block <= n; i += row_block) {
            std::uint64_t* row0 = C + (i + 0) * words_per_row;
            std::uint64_t* row1 = C + (i + 1) * words_per_row;
            std::uint64_t* row2 = C + (i + 2) * words_per_row;
            std::uint64_t* row3 = C + (i + 3) * words_per_row;
            std::uint64_t* row4 = C + (i + 4) * words_per_row;
            std::uint64_t* row5 = C + (i + 5) * words_per_row;
            std::uint64_t* row6 = C + (i + 6) * words_per_row;
            std::uint64_t* row7 = C + (i + 7) * words_per_row;

            const bool active0 = (row0[k_word] & k_mask) != 0;
            const bool active1 = (row1[k_word] & k_mask) != 0;
            const bool active2 = (row2[k_word] & k_mask) != 0;
            const bool active3 = (row3[k_word] & k_mask) != 0;
            const bool active4 = (row4[k_word] & k_mask) != 0;
            const bool active5 = (row5[k_word] & k_mask) != 0;
            const bool active6 = (row6[k_word] & k_mask) != 0;
            const bool active7 = (row7[k_word] & k_mask) != 0;
            const unsigned active_mask =
                static_cast<unsigned>(active0) |
                (static_cast<unsigned>(active1) << 1) |
                (static_cast<unsigned>(active2) << 2) |
                (static_cast<unsigned>(active3) << 3) |
                (static_cast<unsigned>(active4) << 4) |
                (static_cast<unsigned>(active5) << 5) |
                (static_cast<unsigned>(active6) << 6) |
                (static_cast<unsigned>(active7) << 7);

            if (active_mask == 0) {
                continue;
            }

            if (active_mask == 0xff) {
                for (std::size_t word = 0; word + vec_width <= words_per_row;
                     word += vec_width) {
                    const __m512i vk =
                        _mm512_load_si512((__m512i const*)(row_k + word));
                    _mm512_store_si512(
                        (__m512i*)(row0 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row0 + word)),
                            vk));
                    _mm512_store_si512(
                        (__m512i*)(row1 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row1 + word)),
                            vk));
                    _mm512_store_si512(
                        (__m512i*)(row2 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row2 + word)),
                            vk));
                    _mm512_store_si512(
                        (__m512i*)(row3 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row3 + word)),
                            vk));
                    _mm512_store_si512(
                        (__m512i*)(row4 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row4 + word)),
                            vk));
                    _mm512_store_si512(
                        (__m512i*)(row5 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row5 + word)),
                            vk));
                    _mm512_store_si512(
                        (__m512i*)(row6 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row6 + word)),
                            vk));
                    _mm512_store_si512(
                        (__m512i*)(row7 + word),
                        _mm512_or_si512(
                            _mm512_load_si512((__m512i const*)(row7 + word)),
                            vk));
                }
            } else {
                for (std::size_t word = 0; word + vec_width <= words_per_row;
                     word += vec_width) {
                    const __m512i vk =
                        _mm512_load_si512((__m512i const*)(row_k + word));
                    if (active0) {
                        _mm512_store_si512(
                            (__m512i*)(row0 + word),
                            _mm512_or_si512(
                                _mm512_load_si512(
                                    (__m512i const*)(row0 + word)),
                                vk));
                    }
                    if (active1) {
                        _mm512_store_si512(
                            (__m512i*)(row1 + word),
                            _mm512_or_si512(
                                _mm512_load_si512(
                                    (__m512i const*)(row1 + word)),
                                vk));
                    }
                    if (active2) {
                        _mm512_store_si512(
                            (__m512i*)(row2 + word),
                            _mm512_or_si512(
                                _mm512_load_si512(
                                    (__m512i const*)(row2 + word)),
                                vk));
                    }
                    if (active3) {
                        _mm512_store_si512(
                            (__m512i*)(row3 + word),
                            _mm512_or_si512(
                                _mm512_load_si512(
                                    (__m512i const*)(row3 + word)),
                                vk));
                    }
                    if (active4) {
                        _mm512_store_si512(
                            (__m512i*)(row4 + word),
                            _mm512_or_si512(
                                _mm512_load_si512(
                                    (__m512i const*)(row4 + word)),
                                vk));
                    }
                    if (active5) {
                        _mm512_store_si512(
                            (__m512i*)(row5 + word),
                            _mm512_or_si512(
                                _mm512_load_si512(
                                    (__m512i const*)(row5 + word)),
                                vk));
                    }
                    if (active6) {
                        _mm512_store_si512(
                            (__m512i*)(row6 + word),
                            _mm512_or_si512(
                                _mm512_load_si512(
                                    (__m512i const*)(row6 + word)),
                                vk));
                    }
                    if (active7) {
                        _mm512_store_si512(
                            (__m512i*)(row7 + word),
                            _mm512_or_si512(
                                _mm512_load_si512(
                                    (__m512i const*)(row7 + word)),
                                vk));
                    }
                }
            }
        }

        for (; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            for (std::size_t word = 0; word + vec_width <= words_per_row;
                 word += vec_width) {
                const __m512i vi =
                    _mm512_load_si512((__m512i const*)(row_i + word));
                const __m512i vk =
                    _mm512_load_si512((__m512i const*)(row_k + word));
                _mm512_store_si512((__m512i*)(row_i + word),
                                   _mm512_or_si512(vi, vk));
            }
        }
    }
}

void fw_tc_avx512_packed_row_block8_early_stop(std::uint64_t* C,
                                               const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t vec_width = 8;
    constexpr std::size_t row_block = 16;
    constexpr std::size_t early_stop_period = 1;

    const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        std::size_t i = 0;
        for (; i + row_block <= n; i += row_block) {
            std::uint64_t* row0 = C + (i + 0) * words_per_row;
            std::uint64_t* row1 = C + (i + 1) * words_per_row;
            std::uint64_t* row2 = C + (i + 2) * words_per_row;
            std::uint64_t* row3 = C + (i + 3) * words_per_row;
            std::uint64_t* row4 = C + (i + 4) * words_per_row;
            std::uint64_t* row5 = C + (i + 5) * words_per_row;
            std::uint64_t* row6 = C + (i + 6) * words_per_row;
            std::uint64_t* row7 = C + (i + 7) * words_per_row;
            std::uint64_t* row8 = C + (i + 8) * words_per_row;
            std::uint64_t* row9 = C + (i + 9) * words_per_row;
            std::uint64_t* row10 = C + (i + 10) * words_per_row;
            std::uint64_t* row11 = C + (i + 11) * words_per_row;
            std::uint64_t* row12 = C + (i + 12) * words_per_row;
            std::uint64_t* row13 = C + (i + 13) * words_per_row;
            std::uint64_t* row14 = C + (i + 14) * words_per_row;
            std::uint64_t* row15 = C + (i + 15) * words_per_row;

            const bool active0 = (row0[k_word] & k_mask) != 0;
            const bool active1 = (row1[k_word] & k_mask) != 0;
            const bool active2 = (row2[k_word] & k_mask) != 0;
            const bool active3 = (row3[k_word] & k_mask) != 0;
            const bool active4 = (row4[k_word] & k_mask) != 0;
            const bool active5 = (row5[k_word] & k_mask) != 0;
            const bool active6 = (row6[k_word] & k_mask) != 0;
            const bool active7 = (row7[k_word] & k_mask) != 0;
            const bool active8 = (row8[k_word] & k_mask) != 0;
            const bool active9 = (row9[k_word] & k_mask) != 0;
            const bool active10 = (row10[k_word] & k_mask) != 0;
            const bool active11 = (row11[k_word] & k_mask) != 0;
            const bool active12 = (row12[k_word] & k_mask) != 0;
            const bool active13 = (row13[k_word] & k_mask) != 0;
            const bool active14 = (row14[k_word] & k_mask) != 0;
            const bool active15 = (row15[k_word] & k_mask) != 0;
            const unsigned active_mask = (static_cast<unsigned>(active0) << 0) | (static_cast<unsigned>(active1) << 1) | (static_cast<unsigned>(active2) << 2) | (static_cast<unsigned>(active3) << 3) | (static_cast<unsigned>(active4) << 4) | (static_cast<unsigned>(active5) << 5) | (static_cast<unsigned>(active6) << 6) | (static_cast<unsigned>(active7) << 7) | (static_cast<unsigned>(active8) << 8) | (static_cast<unsigned>(active9) << 9) | (static_cast<unsigned>(active10) << 10) | (static_cast<unsigned>(active11) << 11) | (static_cast<unsigned>(active12) << 12) | (static_cast<unsigned>(active13) << 13) | (static_cast<unsigned>(active14) << 14) | (static_cast<unsigned>(active15) << 15);

            if (active_mask == 0) continue;

            std::size_t word = 0;
            for (; word + vec_width <= words_per_row; word += vec_width) {
                const __m512i vk = _mm512_loadu_si512((__m512i const*)(row_k + word));
                if (active_mask == 65535) {
                    _mm512_storeu_si512((__m512i*)(row0 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row0 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row1 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row1 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row2 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row2 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row3 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row3 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row4 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row4 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row5 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row5 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row6 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row6 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row7 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row7 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row8 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row8 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row9 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row9 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row10 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row10 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row11 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row11 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row12 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row12 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row13 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row13 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row14 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row14 + word)), vk));
                    _mm512_storeu_si512((__m512i*)(row15 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row15 + word)), vk));
                } else {
                    if (active0) _mm512_storeu_si512((__m512i*)(row0 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row0 + word)), vk));
                    if (active1) _mm512_storeu_si512((__m512i*)(row1 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row1 + word)), vk));
                    if (active2) _mm512_storeu_si512((__m512i*)(row2 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row2 + word)), vk));
                    if (active3) _mm512_storeu_si512((__m512i*)(row3 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row3 + word)), vk));
                    if (active4) _mm512_storeu_si512((__m512i*)(row4 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row4 + word)), vk));
                    if (active5) _mm512_storeu_si512((__m512i*)(row5 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row5 + word)), vk));
                    if (active6) _mm512_storeu_si512((__m512i*)(row6 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row6 + word)), vk));
                    if (active7) _mm512_storeu_si512((__m512i*)(row7 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row7 + word)), vk));
                    if (active8) _mm512_storeu_si512((__m512i*)(row8 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row8 + word)), vk));
                    if (active9) _mm512_storeu_si512((__m512i*)(row9 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row9 + word)), vk));
                    if (active10) _mm512_storeu_si512((__m512i*)(row10 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row10 + word)), vk));
                    if (active11) _mm512_storeu_si512((__m512i*)(row11 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row11 + word)), vk));
                    if (active12) _mm512_storeu_si512((__m512i*)(row12 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row12 + word)), vk));
                    if (active13) _mm512_storeu_si512((__m512i*)(row13 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row13 + word)), vk));
                    if (active14) _mm512_storeu_si512((__m512i*)(row14 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row14 + word)), vk));
                    if (active15) _mm512_storeu_si512((__m512i*)(row15 + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row15 + word)), vk));
                }
            }
        }

        for (; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) continue;
            for (std::size_t word = 0; word + vec_width <= words_per_row; word += vec_width) {
                __m512i vi = _mm512_loadu_si512((__m512i const*)(row_i + word));
                __m512i vk = _mm512_loadu_si512((__m512i const*)(row_k + word));
                _mm512_storeu_si512((__m512i*)(row_i + word), _mm512_or_si512(vi, vk));
            }
        }

        if ((k + 1) % early_stop_period == 0 && all_packed_rows_full(C, n, words_per_row)) {
            return;
        }
    }
}


void fw_tc_avx512_packed_bdl_word(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t vec_width = tc_packed_bdl::kWordBlock;

    const std::size_t words = tc_packed_bdl::words_per_row(n);
    const std::size_t row_blocks = n / tc_packed_bdl::kRowBlock;
    const std::size_t word_blocks = words / tc_packed_bdl::kWordBlock;
    const std::size_t bytes = n * words * sizeof(std::uint64_t);
    auto* bdl_matrix = static_cast<std::uint64_t*>(
        std::aligned_alloc(64, bytes));

    tc_packed_bdl::convert_to_bdl(C, bdl_matrix, n);

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / tc_packed_bdl::kBitsPerWord;
        const std::uint64_t k_mask =
            std::uint64_t{1} << (k % tc_packed_bdl::kBitsPerWord);
        const std::size_t k_row_block = k / tc_packed_bdl::kRowBlock;
        const std::size_t k_row = k % tc_packed_bdl::kRowBlock;
        const std::size_t k_word_block = k_word / tc_packed_bdl::kWordBlock;
        const std::size_t k_word_offset = k_word % tc_packed_bdl::kWordBlock;

        for (std::size_t br = 0; br < row_blocks; ++br) {
            const std::uint64_t* active_block = tc_packed_bdl::block(
                bdl_matrix, br, k_word_block, word_blocks);

            bool active[tc_packed_bdl::kRowBlock] = {};
            unsigned active_mask = 0;
            for (std::size_t r = 0; r < tc_packed_bdl::kRowBlock; ++r) {
                active[r] =
                    (active_block[r * tc_packed_bdl::kWordBlock +
                                  k_word_offset] &
                     k_mask) != 0;
                active_mask |= static_cast<unsigned>(active[r]) << r;
            }
            if (active_mask == 0) {
                continue;
            }

            for (std::size_t bw = 0; bw < word_blocks; ++bw) {
                const std::uint64_t* row_k_block = tc_packed_bdl::block(
                    bdl_matrix, k_row_block, bw, word_blocks);
                const auto* row_k =
                    reinterpret_cast<const __m512i*>(
                        row_k_block + k_row * vec_width);
                const __m512i vk = _mm512_load_si512(row_k);
                std::uint64_t* dest_block =
                    tc_packed_bdl::block(bdl_matrix, br, bw, word_blocks);

                for (std::size_t r = 0; r < tc_packed_bdl::kRowBlock; ++r) {
                    if (!active[r]) {
                        continue;
                    }
                    auto* row_i = reinterpret_cast<__m512i*>(
                        dest_block + r * vec_width);
                    const __m512i vi = _mm512_load_si512(row_i);
                    _mm512_store_si512(row_i, _mm512_or_si512(vi, vk));
                }
            }
        }
    }

    tc_packed_bdl::convert_from_bdl(bdl_matrix, C, n);
    std::free(bdl_matrix);
}

#else
void fw_tc_avx512_packed(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

void fw_tc_avx512_packed_unrolled(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

void fw_tc_avx512_packed_store_skip(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

void fw_tc_avx512_packed_row_block4_basic(std::uint64_t* C,
                                          const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

void fw_tc_avx512_packed_row_block4(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

void fw_tc_avx512_packed_row_block8_basic(std::uint64_t* C,
                                          const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

void fw_tc_avx512_packed_row_block8_early_stop(std::uint64_t* C,
                                               const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

void fw_tc_avx512_packed_bdl_word(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

#endif
