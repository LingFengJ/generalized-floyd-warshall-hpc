#include <cstddef>
#include <cstdint>

#include "transitive_closures.hpp"

namespace {

constexpr std::size_t kEarlyStopCheckPeriod = 1;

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

void fw_tc_baseline_packed(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            for (std::size_t word = 0; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }
    }
}

void fw_tc_baseline_packed_unrolled(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t unroll = 8;
    const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;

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
            for (; word + unroll <= words_per_row; word += unroll) {
                row_i[word + 0] |= row_k[word + 0];
                row_i[word + 1] |= row_k[word + 1];
                row_i[word + 2] |= row_k[word + 2];
                row_i[word + 3] |= row_k[word + 3];
                row_i[word + 4] |= row_k[word + 4];
                row_i[word + 5] |= row_k[word + 5];
                row_i[word + 6] |= row_k[word + 6];
                row_i[word + 7] |= row_k[word + 7];
            }

            for (; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }
    }
}

void fw_tc_baseline_packed_row_block4_basic(std::uint64_t* C,
                                            const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t row_block = 4;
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

            const bool active0 = (row0[k_word] & k_mask) != 0;
            const bool active1 = (row1[k_word] & k_mask) != 0;
            const bool active2 = (row2[k_word] & k_mask) != 0;
            const bool active3 = (row3[k_word] & k_mask) != 0;

            if (!(active0 || active1 || active2 || active3)) {
                continue;
            }

            for (std::size_t word = 0; word < words_per_row; ++word) {
                const std::uint64_t rk = row_k[word];
                if (active0) {
                    row0[word] |= rk;
                }
                if (active1) {
                    row1[word] |= rk;
                }
                if (active2) {
                    row2[word] |= rk;
                }
                if (active3) {
                    row3[word] |= rk;
                }
            }
        }

        for (; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            for (std::size_t word = 0; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }
    }
}

void fw_tc_baseline_packed_row_block4(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t row_block = 4;
    constexpr std::size_t unroll = 8;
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
            if (active_mask == 0x0f) {
                for (; word + unroll <= words_per_row; word += unroll) {
                    const std::uint64_t rk0 = row_k[word + 0];
                    const std::uint64_t rk1 = row_k[word + 1];
                    const std::uint64_t rk2 = row_k[word + 2];
                    const std::uint64_t rk3 = row_k[word + 3];
                    const std::uint64_t rk4 = row_k[word + 4];
                    const std::uint64_t rk5 = row_k[word + 5];
                    const std::uint64_t rk6 = row_k[word + 6];
                    const std::uint64_t rk7 = row_k[word + 7];

                    row0[word + 0] |= rk0;
                    row0[word + 1] |= rk1;
                    row0[word + 2] |= rk2;
                    row0[word + 3] |= rk3;
                    row0[word + 4] |= rk4;
                    row0[word + 5] |= rk5;
                    row0[word + 6] |= rk6;
                    row0[word + 7] |= rk7;

                    row1[word + 0] |= rk0;
                    row1[word + 1] |= rk1;
                    row1[word + 2] |= rk2;
                    row1[word + 3] |= rk3;
                    row1[word + 4] |= rk4;
                    row1[word + 5] |= rk5;
                    row1[word + 6] |= rk6;
                    row1[word + 7] |= rk7;

                    row2[word + 0] |= rk0;
                    row2[word + 1] |= rk1;
                    row2[word + 2] |= rk2;
                    row2[word + 3] |= rk3;
                    row2[word + 4] |= rk4;
                    row2[word + 5] |= rk5;
                    row2[word + 6] |= rk6;
                    row2[word + 7] |= rk7;

                    row3[word + 0] |= rk0;
                    row3[word + 1] |= rk1;
                    row3[word + 2] |= rk2;
                    row3[word + 3] |= rk3;
                    row3[word + 4] |= rk4;
                    row3[word + 5] |= rk5;
                    row3[word + 6] |= rk6;
                    row3[word + 7] |= rk7;
                }

                for (; word < words_per_row; ++word) {
                    const std::uint64_t rk = row_k[word];
                    row0[word] |= rk;
                    row1[word] |= rk;
                    row2[word] |= rk;
                    row3[word] |= rk;
                }
            } else {
                for (; word + unroll <= words_per_row; word += unroll) {
                    const std::uint64_t rk0 = row_k[word + 0];
                    const std::uint64_t rk1 = row_k[word + 1];
                    const std::uint64_t rk2 = row_k[word + 2];
                    const std::uint64_t rk3 = row_k[word + 3];
                    const std::uint64_t rk4 = row_k[word + 4];
                    const std::uint64_t rk5 = row_k[word + 5];
                    const std::uint64_t rk6 = row_k[word + 6];
                    const std::uint64_t rk7 = row_k[word + 7];

                    if (active0) {
                        row0[word + 0] |= rk0;
                        row0[word + 1] |= rk1;
                        row0[word + 2] |= rk2;
                        row0[word + 3] |= rk3;
                        row0[word + 4] |= rk4;
                        row0[word + 5] |= rk5;
                        row0[word + 6] |= rk6;
                        row0[word + 7] |= rk7;
                    }
                    if (active1) {
                        row1[word + 0] |= rk0;
                        row1[word + 1] |= rk1;
                        row1[word + 2] |= rk2;
                        row1[word + 3] |= rk3;
                        row1[word + 4] |= rk4;
                        row1[word + 5] |= rk5;
                        row1[word + 6] |= rk6;
                        row1[word + 7] |= rk7;
                    }
                    if (active2) {
                        row2[word + 0] |= rk0;
                        row2[word + 1] |= rk1;
                        row2[word + 2] |= rk2;
                        row2[word + 3] |= rk3;
                        row2[word + 4] |= rk4;
                        row2[word + 5] |= rk5;
                        row2[word + 6] |= rk6;
                        row2[word + 7] |= rk7;
                    }
                    if (active3) {
                        row3[word + 0] |= rk0;
                        row3[word + 1] |= rk1;
                        row3[word + 2] |= rk2;
                        row3[word + 3] |= rk3;
                        row3[word + 4] |= rk4;
                        row3[word + 5] |= rk5;
                        row3[word + 6] |= rk6;
                        row3[word + 7] |= rk7;
                    }
                }

                for (; word < words_per_row; ++word) {
                    const std::uint64_t rk = row_k[word];
                    if (active0) {
                        row0[word] |= rk;
                    }
                    if (active1) {
                        row1[word] |= rk;
                    }
                    if (active2) {
                        row2[word] |= rk;
                    }
                    if (active3) {
                        row3[word] |= rk;
                    }
                }
            }
        }

        for (; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }
            for (std::size_t word = 0; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }
    }
}

void fw_tc_baseline_packed_row_block4_early_stop(std::uint64_t* C,
                                                 const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t row_block = 4;
    constexpr std::size_t unroll = 8;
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
            if (active_mask == 0x0f) {
                for (; word + unroll <= words_per_row; word += unroll) {
                    const std::uint64_t rk0 = row_k[word + 0];
                    const std::uint64_t rk1 = row_k[word + 1];
                    const std::uint64_t rk2 = row_k[word + 2];
                    const std::uint64_t rk3 = row_k[word + 3];
                    const std::uint64_t rk4 = row_k[word + 4];
                    const std::uint64_t rk5 = row_k[word + 5];
                    const std::uint64_t rk6 = row_k[word + 6];
                    const std::uint64_t rk7 = row_k[word + 7];

                    row0[word + 0] |= rk0;
                    row0[word + 1] |= rk1;
                    row0[word + 2] |= rk2;
                    row0[word + 3] |= rk3;
                    row0[word + 4] |= rk4;
                    row0[word + 5] |= rk5;
                    row0[word + 6] |= rk6;
                    row0[word + 7] |= rk7;

                    row1[word + 0] |= rk0;
                    row1[word + 1] |= rk1;
                    row1[word + 2] |= rk2;
                    row1[word + 3] |= rk3;
                    row1[word + 4] |= rk4;
                    row1[word + 5] |= rk5;
                    row1[word + 6] |= rk6;
                    row1[word + 7] |= rk7;

                    row2[word + 0] |= rk0;
                    row2[word + 1] |= rk1;
                    row2[word + 2] |= rk2;
                    row2[word + 3] |= rk3;
                    row2[word + 4] |= rk4;
                    row2[word + 5] |= rk5;
                    row2[word + 6] |= rk6;
                    row2[word + 7] |= rk7;

                    row3[word + 0] |= rk0;
                    row3[word + 1] |= rk1;
                    row3[word + 2] |= rk2;
                    row3[word + 3] |= rk3;
                    row3[word + 4] |= rk4;
                    row3[word + 5] |= rk5;
                    row3[word + 6] |= rk6;
                    row3[word + 7] |= rk7;
                }

                for (; word < words_per_row; ++word) {
                    const std::uint64_t rk = row_k[word];
                    row0[word] |= rk;
                    row1[word] |= rk;
                    row2[word] |= rk;
                    row3[word] |= rk;
                }
            } else {
                for (; word + unroll <= words_per_row; word += unroll) {
                    const std::uint64_t rk0 = row_k[word + 0];
                    const std::uint64_t rk1 = row_k[word + 1];
                    const std::uint64_t rk2 = row_k[word + 2];
                    const std::uint64_t rk3 = row_k[word + 3];
                    const std::uint64_t rk4 = row_k[word + 4];
                    const std::uint64_t rk5 = row_k[word + 5];
                    const std::uint64_t rk6 = row_k[word + 6];
                    const std::uint64_t rk7 = row_k[word + 7];

                    if (active0) {
                        row0[word + 0] |= rk0;
                        row0[word + 1] |= rk1;
                        row0[word + 2] |= rk2;
                        row0[word + 3] |= rk3;
                        row0[word + 4] |= rk4;
                        row0[word + 5] |= rk5;
                        row0[word + 6] |= rk6;
                        row0[word + 7] |= rk7;
                    }
                    if (active1) {
                        row1[word + 0] |= rk0;
                        row1[word + 1] |= rk1;
                        row1[word + 2] |= rk2;
                        row1[word + 3] |= rk3;
                        row1[word + 4] |= rk4;
                        row1[word + 5] |= rk5;
                        row1[word + 6] |= rk6;
                        row1[word + 7] |= rk7;
                    }
                    if (active2) {
                        row2[word + 0] |= rk0;
                        row2[word + 1] |= rk1;
                        row2[word + 2] |= rk2;
                        row2[word + 3] |= rk3;
                        row2[word + 4] |= rk4;
                        row2[word + 5] |= rk5;
                        row2[word + 6] |= rk6;
                        row2[word + 7] |= rk7;
                    }
                    if (active3) {
                        row3[word + 0] |= rk0;
                        row3[word + 1] |= rk1;
                        row3[word + 2] |= rk2;
                        row3[word + 3] |= rk3;
                        row3[word + 4] |= rk4;
                        row3[word + 5] |= rk5;
                        row3[word + 6] |= rk6;
                        row3[word + 7] |= rk7;
                    }
                }

                for (; word < words_per_row; ++word) {
                    const std::uint64_t rk = row_k[word];
                    if (active0) {
                        row0[word] |= rk;
                    }
                    if (active1) {
                        row1[word] |= rk;
                    }
                    if (active2) {
                        row2[word] |= rk;
                    }
                    if (active3) {
                        row3[word] |= rk;
                    }
                }
            }
        }

        for (; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }
            for (std::size_t word = 0; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }

        if ((k + 1) % kEarlyStopCheckPeriod == 0 &&
            all_packed_rows_full(C, n, words_per_row)) {
            return;
        }
    }
}
