import argparse
import itertools
import os
import re
import shutil
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
BUILD_DIR = os.path.join(BASE_DIR, "build_autotune")
TARGET_CPP_PATH = os.path.join(BASE_DIR, "src", "transitive_closures", "tc_avx512.cpp")

def generate_row_block_body(row_block, unroll_words):
    code = ""

    for b in range(row_block):
        code += f"            std::uint64_t* row{b} = C + (i + {b}) * words_per_row;\n"
    code += "\n"

    for b in range(row_block):
        code += f"            const bool active{b} = (row{b}[k_word] & k_mask) != 0;\n"

    mask_expr = " | ".join([f"(static_cast<unsigned>(active{b}) << {b})" for b in range(row_block)])
    code += f"            const unsigned active_mask = {mask_expr};\n\n"

    code += "            if (active_mask == 0) continue;\n\n"

    full_mask = (1 << row_block) - 1

    code += "            std::size_t word = 0;\n"

    if unroll_words > 1:
        step = unroll_words * 8
        code += f"            for (; word + {step} <= words_per_row; word += {step}) {{\n"
        for u in range(unroll_words):
            offset = "" if u == 0 else f" + {u} * vec_width"
            code += f"                const __m512i vk{u} = _mm512_loadu_si512((__m512i const*)(row_k + word{offset}));\n"

        for b in range(row_block):
            code += f"                if (active{b}) {{\n"
            for u in range(unroll_words):
                offset = "" if u == 0 else f" + {u} * vec_width"
                code += f"                    _mm512_storeu_si512((__m512i*)(row{b} + word{offset}), "
                code += f"_mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row{b} + word{offset})), vk{u}));\n"
            code += f"                }}\n"
        code += "            }\n"

    code += f"            for (; word + vec_width <= words_per_row; word += vec_width) {{\n"
    code += f"                const __m512i vk = _mm512_loadu_si512((__m512i const*)(row_k + word));\n"
    code += f"                if (active_mask == {full_mask}) {{\n"
    for b in range(row_block):
        code += f"                    _mm512_storeu_si512((__m512i*)(row{b} + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row{b} + word)), vk));\n"
    code += "                } else {\n"
    for b in range(row_block):
        code += f"                    if (active{b}) _mm512_storeu_si512((__m512i*)(row{b} + word), _mm512_or_si512(_mm512_loadu_si512((__m512i const*)(row{b} + word)), vk));\n"
    code += "                }\n"
    code += "            }\n"

    return code

def generate_full_function(row_block, unroll_words, early_stop_period):
    body = generate_row_block_body(row_block, unroll_words)

    func =  "void fw_tc_avx512_packed_row_block8_early_stop(std::uint64_t* C,\n"
    func += "                                               const std::size_t n) {\n"
    func += "    constexpr std::size_t bits_per_word = 64;\n"
    func += "    constexpr std::size_t vec_width = 8;\n"
    func += f"    constexpr std::size_t row_block = {row_block};\n"
    func += f"    constexpr std::size_t early_stop_period = {early_stop_period};\n\n"
    func += "    const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;\n\n"
    func += "    for (std::size_t k = 0; k < n; ++k) {\n"
    func += "        const std::size_t k_word = k / bits_per_word;\n"
    func += "        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);\n"
    func += "        const std::uint64_t* row_k = C + k * words_per_row;\n\n"
    func += "        std::size_t i = 0;\n"
    func += "        for (; i + row_block <= n; i += row_block) {\n"
    func += body
    func += "        }\n\n"
    func += "        for (; i < n; ++i) {\n"
    func += "            std::uint64_t* row_i = C + i * words_per_row;\n"
    func += "            if ((row_i[k_word] & k_mask) == 0) continue;\n"
    func += "            for (std::size_t word = 0; word + vec_width <= words_per_row; word += vec_width) {\n"
    func += "                __m512i vi = _mm512_loadu_si512((__m512i const*)(row_i + word));\n"
    func += "                __m512i vk = _mm512_loadu_si512((__m512i const*)(row_k + word));\n"
    func += "                _mm512_storeu_si512((__m512i*)(row_i + word), _mm512_or_si512(vi, vk));\n"
    func += "            }\n"
    func += "        }\n\n"
    if early_stop_period > 0:
        func += f"        if ((k + 1) % early_stop_period == 0 && all_packed_rows_full(C, n, words_per_row)) {{\n"
        func += "            return;\n"
        func += "        }\n"
    func += "    }\n"
    func += "}\n"

    return func

def patch_cpp_file(file_path, new_function_code):
    with open(file_path, 'r') as f:
        content = f.read()

    target_name = "fw_tc_avx512_packed_row_block8_early_stop"
    pattern = re.compile(r"void\s+" + re.escape(target_name) + r"\s*\([^)]*\)\s*\{")
    match = pattern.search(content)

    if not match:
        raise ValueError(f"Function {target_name} not found in {file_path}")

    start_idx = match.start()

    open_braces = 0
    in_function = False
    end_idx = -1

    for i in range(match.end() - 1, len(content)):
        if content[i] == '{':
            open_braces += 1
            in_function = True
        elif content[i] == '}':
            open_braces -= 1
            if in_function and open_braces == 0:
                end_idx = i + 1
                break

    if end_idx == -1:
        raise ValueError("Unbalanced braces: cannot find the end of the function.")

    new_content = content[:start_idx] + new_function_code + content[end_idx:]

    with open(file_path, 'w') as f:
        f.write(new_content)

def configure_cmake():
    print("Configuring CMake for AVX-512...")
    cmd = [
        "cmake", "-S", BASE_DIR, "-B", BUILD_DIR,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CXX_FLAGS=-march=native -mavx512f"
    ]
    local_gtest = os.path.join(BASE_DIR, "build", "_deps", "googletest-src")
    if os.path.isdir(local_gtest):
        cmd.append(f"-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST={local_gtest}")
    subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)

def build_project():
    res = subprocess.run(
        ["cmake", "--build", BUILD_DIR, "-j"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    return res.returncode == 0

def run_benchmark(n, filter_str):
    cmd = [os.path.join(BUILD_DIR, "fw"), "-n", str(n), "-f", filter_str]
    if shutil.which("taskset"):
        cmd = ["taskset", "-c", "0"] + cmd
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        match = re.search(r"\(median\):\s+([\deE+\.-]+)\s+cycles", result.stdout)
        if match:
            return float(match.group(1))
    except subprocess.CalledProcessError:
        pass
    return float('inf')

def main():
    parser = argparse.ArgumentParser(description="Auto-tuner in-place for Transitive Closure AVX-512")
    parser.add_argument("-n", "--size", type=int, required=True, help="Size of the matrix")
    parser.add_argument("-f", "--filter", type=str, default="fw_tc_avx512_packed_row_block8_early_stop", help="Benchmark filter")
    args = parser.parse_args()

    target_N = args.size
    filter_regex = args.filter

    space_row_block = [4, 8, 12, 16]
    space_unroll_words = [1, 2, 4]
    space_early_stop = [0, 1, 16, 64]

    configure_cmake()

    best_cycles = float('inf')
    best_params = None

    with open(TARGET_CPP_PATH, 'r') as f:
        original_cpp_content = f.read()

    print(f"\n=== Beginning AVX-512 in-place auto-tuning for TC (N={target_N}) ===")

    try:
        for rb, uw, es in itertools.product(space_row_block, space_unroll_words, space_early_stop):
            if rb * uw > 24: continue

            print(f"Test config: ROW_BLOCK={rb:2}, UNROLL={uw:2}, EARLY_STOP={es:3} ... ", end="", flush=True)

            new_func = generate_full_function(rb, uw, es)
            patch_cpp_file(TARGET_CPP_PATH, new_func)

            if not build_project():
                print("[Build Error]")
                continue

            cycles = run_benchmark(target_N, filter_regex)

            if cycles != float('inf'):
                print(f"[{cycles} cycles]")
                if cycles < best_cycles:
                    best_cycles = cycles
                    best_params = (rb, uw, es)
            else:
                print("[Run error]")

    except KeyboardInterrupt:
        print("\n[!] Autotuning stop requested.")

    finally:
        print("\n" + "="*50)
        if best_params:
            print("Tuning completed")
            print(f"Best configuration found for N = {target_N}:")
            print(f"ROW_BLOCK = {best_params[0]}")
            print(f"UNROLL_WORDS = {best_params[1]}")
            print(f"EARLY_STOP_PERIOD = {best_params[2]} iterazioni")
            print(f"Cycles registered: {best_cycles}")

            best_func = generate_full_function(*best_params)
            with open(TARGET_CPP_PATH, 'w') as f:
                f.write(original_cpp_content)
            patch_cpp_file(TARGET_CPP_PATH, best_func)

            print(f"File {TARGET_CPP_PATH} overridden with tuned version.")
        else:
            print("No valid configuration found. Resetting original file.")
            with open(TARGET_CPP_PATH, 'w') as f:
                f.write(original_cpp_content)
        print("="*50)

if __name__ == "__main__":
    main()
