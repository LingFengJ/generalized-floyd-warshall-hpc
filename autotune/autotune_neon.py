import argparse
import itertools
import os
import re
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
GEN_DIR = os.path.join(SCRIPT_DIR, "generated")
GEN_COMMON_DIR = os.path.join(GEN_DIR, "common")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
BUILD_DIR = os.path.join(BASE_DIR, "build_autotune")
TARGET_FILENAME = "fw_tiled_neon.hpp"


def generate_neon_unrolled_body(Ui, Uj):
    assert Uj % 2 == 0, "Uj must be a multiple of 4 for NEON 128-bit registers"

    code = ""

    for i in range(Ui):
        for j in range(0, Uj, 2):
            code += f"                float64x2_t c{i}{j} = vld1q_f64(&C[(i + {i}) * stride + j + {j}]);\n"
    code += "\n"

    for i in range(Ui):
        code += f"                float64x2_t a{i} = vdupq_n_f64(A[(i + {i}) * stride + k]);\n"
    code += "\n"

    for j in range(0, Uj, 2):
        code += f"                float64x2_t b{j} = vld1q_f64(&B[k * stride + j + {j}]);\n"
        for i in range(Ui):
            code += f"                c{i}{j} = OUTER_V(c{i}{j}, INNER_V(a{i}, b{j}));\n"
    code += "\n"

    for i in range(Ui):
        for j in range(0, Uj, 2):
            code += f"                vst1q_f64(&C[(i + {i}) * stride + j + {j}], c{i}{j});\n"

    return code


def write_neon_header(Ui, Uj, L1, L2, dest_path):
    body = generate_neon_unrolled_body(Ui, Uj)

    template = f"""#pragma once

#ifndef Ui
#define Ui {Ui}
#endif

#ifndef Uj
#define Uj {Uj}
#endif

#ifndef Ui_abc
#define Ui_abc 8
#endif

#ifndef Uj_abc
#define Uj_abc 8
#endif

#ifndef Uk_abc
#define Uk_abc 8
#endif

#ifndef L1
#define L1 {L1}
#endif

#ifndef L2
#define L2 {L2}
#endif

#ifndef INNER_V
#define INNER_V(a, b) vminnmq_f64(a, b)
#endif

#ifndef OUTER_V
#define OUTER_V(a, b) vmaxnmq_f64(a, b)
#endif

#include <arm_neon.h>
#include <cstddef>

static inline void FWI_NEON(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {{
    for (std::size_t k = 0; k < n; k++) {{
        for (std::size_t i = 0; i < n; i += Ui) {{
            for (std::size_t j = 0; j < n; j += Uj) {{
                for (std::size_t i1 = i; i1 < i + Ui; i1++) {{
                    const double A_i1_k = A[i1 * stride + k];
                    float64x2_t A_i1_k_v = vdupq_n_f64(A_i1_k);

                    for (std::size_t j1 = j; j1 < j + Uj; j1 += 2) {{
                        float64x2_t B_k_j1_v = vld1q_f64(&B[k * stride + j1]);
                        float64x2_t C_i1_j1_v = vld1q_f64(&C[i1 * stride + j1]);

                        float64x2_t res_0 = INNER_V(A_i1_k_v, B_k_j1_v);
                        float64x2_t res_1 = OUTER_V(C_i1_j1_v, res_0);

                        vst1q_f64(&C[i1 * stride + j1], res_1);
                    }}
                }}
            }}
        }}
    }}
}}

static inline void FWI_NEON_unrolled(double* A, double* B, double* C,
                                         const std::size_t n, const std::size_t stride) {{
    for (std::size_t k = 0; k < n; k++) {{
        for (std::size_t i = 0; i < n; i += {Ui}) {{
            for (std::size_t j = 0; j < n; j += {Uj}) {{
{body}
            }}
        }}
    }}
}}

static inline void FWIabc_NEON(double* A, double* B, double* C,
                               const std::size_t n,
                               const std::size_t stride) {{
    for (std::size_t i = 0; i < n; i += Ui_abc) {{
        for (std::size_t j = 0; j < n; j += Uj_abc) {{
            for (std::size_t k = 0; k < n; k += Uk_abc) {{
                for (std::size_t k1 = k; k1 < k + Uk_abc; k1++) {{
                    for (std::size_t i1 = i; i1 < i + Ui_abc; i1++) {{
                        const double A_i1_k1 = A[i1 * stride + k1];
                        float64x2_t A_i1_k1_v = vdupq_n_f64(A_i1_k1);

                        for (std::size_t j1 = j; j1 < j + Uj_abc; j1 += 2) {{
                            float64x2_t B_k1_j1_v = vld1q_f64(&B[k1 * stride + j1]);
                            float64x2_t C_i1_j1_v = vld1q_f64(&C[i1 * stride + j1]);

                            float64x2_t res_0 = INNER_V(A_i1_k1_v, B_k1_j1_v);
                            float64x2_t res_1 = OUTER_V(C_i1_j1_v, res_0);

                            vst1q_f64(&C[i1 * stride + j1], res_1);
                        }}
                    }}
                }}
            }}
        }}
    }}
}}

static inline void FWT_NEON(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {{
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {{
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWI_NEON(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {{
            if (j == k) continue;
            FWI_NEON(A_k_k, B + k * L1 * stride + j * L1,
                     C + k * L1 * stride + j * L1, L1, stride);
        }}

        for (std::size_t i = 0; i < M; i++) {{
            if (i == k) continue;
            FWI_NEON(A + i * L1 * stride + k * L1, B_k_k,
                     C + i * L1 * stride + k * L1, L1, stride);
        }}

        for (std::size_t i = 0; i < M; i++) {{
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {{
                if (j == k) continue;
                FWIabc_NEON(A_i_k, B + k * L1 * stride + j * L1,
                            C + i * L1 * stride + j * L1, L1, stride);
            }}
        }}
    }}
}}

static inline void FWTabc_NEON(double* A, double* B, double* C,
                               const std::size_t n,
                               const std::size_t stride) {{
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {{
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWIabc_NEON(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {{
            if (j == k) continue;
            FWIabc_NEON(A_k_k, B + k * L1 * stride + j * L1,
                        C + k * L1 * stride + j * L1, L1, stride);
        }}

        for (std::size_t i = 0; i < M; i++) {{
            if (i == k) continue;
            FWIabc_NEON(A + i * L1 * stride + k * L1, B_k_k,
                        C + i * L1 * stride + k * L1, L1, stride);
        }}

        for (std::size_t i = 0; i < M; i++) {{
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {{
                if (j == k) continue;
                FWIabc_NEON(A_i_k, B + k * L1 * stride + j * L1,
                            C + i * L1 * stride + j * L1, L1, stride);
            }}
        }}
    }}
}}

static inline void FWD_NEON(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {{
    const std::size_t M = n / L2;
    for (std::size_t k = 0; k < M; k++) {{
        double* A_k_k = A + k * L2 * stride + k * L2;
        double* B_k_k = B + k * L2 * stride + k * L2;
        double* C_k_k = C + k * L2 * stride + k * L2;

        FWT_NEON(A_k_k, B_k_k, C_k_k, L2, stride);

        for (std::size_t j = 0; j < M; j++) {{
            if (j == k) continue;
            FWT_NEON(A_k_k, B + k * L2 * stride + j * L2,
                     C + k * L2 * stride + j * L2, L2, stride);
        }}

        for (std::size_t i = 0; i < M; i++) {{
            if (i == k) continue;
            FWT_NEON(A + i * L2 * stride + k * L2, B_k_k,
                     C + i * L2 * stride + k * L2, L2, stride);
        }}

        for (std::size_t i = 0; i < M; i++) {{
            if (i == k) continue;
            double* A_i_k = A + i * L2 * stride + k * L2;
            for (std::size_t j = 0; j < M; j++) {{
                if (j == k) continue;
                FWTabc_NEON(A_i_k, B + k * L2 * stride + j * L2,
                            C + i * L2 * stride + j * L2, L2, stride);
            }}
        }}
    }}
}}
"""

    if not os.path.exists(GEN_COMMON_DIR):
        os.makedirs(GEN_COMMON_DIR)

    with open(dest_path, "w") as f:
        f.write(template)


def configure_cmake():
    print("Configuring CMake for NEON Autotuning...")
    cmd = [
        "cmake", "-S", BASE_DIR, "-B", BUILD_DIR,
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_CXX_FLAGS=-I{GEN_DIR}" # Forces the compiler to look in 'generated' first
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)


def build_project():
    res = subprocess.run(
        ["cmake", "--build", BUILD_DIR, "-j"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    return res.returncode == 0


def run_benchmark(n, filter_str):
    cmd = [os.path.join(BUILD_DIR, "fw"), "-n", str(n), "-f", filter_str]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        match = re.search(r"\(median\):\s+(\d+)\s+cycles", result.stdout)
        if match:
            return int(match.group(1))
    except subprocess.CalledProcessError:
        pass
    return float('inf')


def main():
    parser = argparse.ArgumentParser(description="Auto-tuner for Floyd-Warshall NEON")
    parser.add_argument("-n", "--size", type=int, required=True, help="Size of the matrix")
    args = parser.parse_args()

    target_N = args.size
    filter_regex = "fw_bp_tiled_fwi_unrolled_neon"

    # Research space
    space_Ui = [2, 4, 8]
    space_Uj = [2, 4, 8, 16]
    space_L1 = [16, 32, 64, 128]
    space_L2 = [64, 128, 256, 512]

    os.makedirs(GEN_COMMON_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    configure_cmake()

    best_cycles = float('inf')
    best_params = None

    print(f"\n=== Beginning NEON auto-tuning for N={target_N} ===")

    for ui, uj, l1, l2 in itertools.product(space_Ui, space_Uj, space_L1, space_L2):
        if l1 >= l2: continue
        if l1 % ui != 0 or l1 % uj != 0: continue

        print(f"Test config: Ui={ui:2}, Uj={uj:2}, L1={l1:3}, L2={l2:3} ... ", end="", flush=True)

        temp_file = os.path.join(GEN_COMMON_DIR, TARGET_FILENAME)
        write_neon_header(ui, uj, l1, l2, temp_file)

        if not build_project():
            print("[Build Error]")
            continue

        cycles = run_benchmark(target_N, filter_regex)

        if cycles != float('inf'):
            print(f"[{cycles} cycles]")
            if cycles < best_cycles:
                best_cycles = cycles
                best_params = (ui, uj, l1, l2)
        else:
            print("[Run error]")

    print("\n" + "="*50)
    if best_params:
        print("Tuning completed")
        print(f"Best configuration found for N = {target_N}:")
        print(f"Ui = {best_params[0]}, Uj = {best_params[1]}")
        print(f"L1 = {best_params[2]}, L2 = {best_params[3]}")
        print(f"Cycles registered: {best_cycles}")

        final_dest = os.path.join(RESULTS_DIR, TARGET_FILENAME)
        write_neon_header(*best_params, final_dest)
        print(f"Header saved in:\n{final_dest}")
    else:
        print("No valid configuration found.")
    print("="*50)


if __name__ == "__main__":
    main()