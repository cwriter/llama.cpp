# llama.cpp for SYCL

- [Background](#background)
- [Recommended Release](#recommended-release)
- [News](#news)
- [OS](#os)
- [Hardware](#hardware)
- [Performance Reference](#performance-reference)
- [Docker](#docker)
- [Linux](#linux)
- [Windows](#windows-1)
- [Environment Variable](#environment-variable)
- [Design Rule](#design-rule)
- [Known Issue](#known-issues)
- [Q&A](#qa)
- [TODO](#todo)

## Background

**SYCL** is a high-level parallel programming model designed to improve developers productivity writing code across various hardware accelerators such as CPUs, GPUs, and FPGAs. It is a single-source language designed for heterogeneous computing and based on standard C++17.

**oneAPI** is an open ecosystem and a standard-based specification, supporting multiple architectures including but not limited to Intel CPUs, GPUs and FPGAs. The key components of the oneAPI ecosystem include:

- **DPCPP** *(Data Parallel C++)*: The primary oneAPI SYCL implementation, which includes the icpx/icx Compilers.
- **oneAPI Libraries**: A set of highly optimized libraries targeting multiple domains *(e.g. Intel oneMKL, oneMath and oneDNN)*.
- **oneAPI LevelZero**: A high performance low level interface for fine-grained control over Intel iGPUs and dGPUs.

### Llama.cpp + SYCL

The llama.cpp SYCL backend is primarily designed for **Intel GPUs**.
SYCL cross-platform capabilities enable support for other vendor GPUs as well.

## Recommended Release

### Windows

The following releases are verified and recommended:

|Commit ID|Tag|Release|Verified  Platform| Update date|
|-|-|-|-|-|
|24e86cae7219b0f3ede1d5abdf5bf3ad515cccb8|b5377 |[llama-b5377-bin-win-sycl-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b5377/llama-b5377-bin-win-sycl-x64.zip) |Arc B580/Linux/oneAPI 2025.1<br>LNL Arc GPU/Windows 11/oneAPI 2025.1.1|2025-05-15|
|3bcd40b3c593d14261fb2abfabad3c0fb5b9e318|b4040 |[llama-b4040-bin-win-sycl-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b4040/llama-b4040-bin-win-sycl-x64.zip) |Arc A770/Linux/oneAPI 2024.1<br>MTL Arc GPU/Windows 11/oneAPI 2024.1| 2024-11-19|
|fb76ec31a9914b7761c1727303ab30380fd4f05c|b3038 |[llama-b3038-bin-win-sycl-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b3038/llama-b3038-bin-win-sycl-x64.zip) |Arc A770/Linux/oneAPI 2024.1<br>MTL Arc GPU/Windows 11/oneAPI 2024.1||

### Ubuntu 24.04

The release packages for Ubuntu 24.04 x64 (FP32/FP16) only include the binary files of the llama.cpp SYCL backend. They require the target machine to have pre-installed Intel GPU drivers and oneAPI packages that are the same version as the build package. To get the version and installation info, refer to [.github/workflows/release.yml#1447](../../.github/workflows/release.yml#L1447): `ubuntu-24-sycl` -> `Download & Install oneAPI`.

It is recommended to use them with [Intel Docker](https://hub.docker.com/r/intel/deep-learning-essentials).

The packages for FP32 and FP16 would have different accuracy and performance on LLMs. Please choose it according to the test result.

## News

- 2026.11
  - Update the CI and release build for oneAPI 2026.2 and Level Zero SDK 1.34.0. oneDNN is updated to the 2026.1 stand-alone package.

- 2026.09
  - Update the CI build environment for oneAPI 2026.1 (unified oneAPI Toolkit). oneDNN is removed from the Deep Learning Essentials package in 2026.0, so the CI now uses the oneAPI Toolkit installer which still includes oneDNN.
  - oneAPI 2026.1 improves the SYCL build performance: measured with the same code on Arc B570, prompt processing 1331 vs 434 t/s (3.1x) vs the 2025.3-based release build.

- 2026.04-05
  - Optimize mul_mat by reorder feature for data type: Q4_K, Q5_K, Q6_K, Q8_0.
  - Fused MoE.
  - Upgrade CI and built package for oneAPI 2025.3.3, support Ubuntu 24.04 built package.

- 2026.03
  - Support Flash-Attention: less memory usage, performance impact depends on LLM.

- 2026.02
  - Remove support for Nvidia & AMD GPU, because the oneAPI plugin for Nvidia & AMD GPU is unavailable: download/installation channels are out of work. User can't build up the software for Nvidia & AMD GPU.

- 2025.11
  - Support malloc memory on device more than 4GB.

- 2025.2
  - Optimize MUL_MAT Q4_0 on Intel GPU for all dGPUs and built-in GPUs since MTL. Increase the performance of LLM (llama-2-7b.Q4_0.gguf) 21%-87% on Intel GPUs (MTL, ARL-H, Arc, Flex, PVC).
    |GPU|Base tokens/s|Increased tokens/s|Percent|
    |-|-|-|-|
    |PVC 1550|39|73|+87%|
    |Flex 170|39|50|+28%|
    |Arc A770|42|55|+30%|
    |MTL|13|16|+23%|
    |ARL-H|14|17|+21%|

- 2024.11
  - Use syclcompat to improve the performance on some platforms. This requires to use oneAPI 2025.0 or newer.

- 2024.8
  - Use oneDNN as the default GEMM library, improve the compatibility for new Intel GPUs.

- 2024.5
  - Performance is increased: 34 -> 37 tokens/s of llama-2-7b.Q4_0 on Arc A770.
  - Arch Linux is verified successfully.

- 2024.4
  - Support data types: GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M.

- 2024.3
  - Release binary files of Windows.
  - A blog is published: **Run LLM on all Intel GPUs Using llama.cpp**: [intel.com](https://www.intel.com/content/www/us/en/developer/articles/technical/run-llm-on-all-gpus-using-llama-cpp-artical.html) or [medium.com](https://medium.com/@jianyu_neo/run-llm-on-all-intel-gpus-using-llama-cpp-fd2e2dcbd9bd).
  - New base line is ready: [tag b2437](https://github.com/ggml-org/llama.cpp/tree/b2437).
  - Support multiple cards: **--split-mode**: [none|layer]; not support [row], it's on developing.
  - Support to assign main GPU by **--main-gpu**, replace $GGML_SYCL_DEVICE.
  - Support detecting all GPUs with level-zero and same top **Max compute units**.
  - Support OPs
    - hardsigmoid
    - hardswish
    - pool2d

- 2024.1
  - Create SYCL backend for Intel GPU.
  - Support Windows build

## OS

| OS      | Status  | Verified                                       |
|---------|---------|------------------------------------------------|
| Linux   | Support | Ubuntu 22.04, Fedora Silverblue 39, Arch Linux |
| Windows | Support | Windows 11                                     |


## Hardware

### Intel GPU

SYCL backend supports Intel GPU Family:

- Intel Data Center Max Series
- Intel Flex Series, Arc Series
- Intel Built-in Arc GPU
- Intel iGPU in Core CPU (11th Generation Core CPU and newer, refer to [oneAPI supported GPU](https://www.intel.com/content/www/us/en/developer/articles/system-requirements/intel-oneapi-base-toolkit-system-requirements.html#inpage-nav-1-1)).

#### Verified devices

| Intel GPU                     | Status  | Verified Model                        |
|-------------------------------|---------|---------------------------------------|
| Intel Data Center Max Series  | Support | Max 1550, 1100                        |
| Intel Data Center Flex Series | Support | Flex 170                              |
| Intel Arc A-Series            | Support | Arc A770, Arc A730M, Arc A750         |
| Intel Arc B-Series            | Support | Arc B580                              |
| Intel built-in Arc GPU        | Support | built-in Arc GPU in Meteor Lake, Arrow Lake, Lunar Lake |
| Intel iGPU                    | Support | iGPU in 13700k, 13400, i5-1250P, i7-1260P, i7-1165G7  |

*Notes:*

- **Memory**
  - The device memory is a limitation when running a large model. The loaded model size is displayed in the log when running `./bin/llama-completion`, for example *`load_tensors: SYCL0 model buffer size = 3577.56 MiB`*.
  - Please make sure the GPU shared memory from the host is large enough to account for the model's size. For e.g. the *llama-2-7b.Q4_0* requires at least 8.0GB for integrated GPU and 4.0GB for discrete GPU.

- **Execution Unit (EU)**
  - If the iGPU has less than 80 EUs, the inference speed will likely be too slow for practical use.

### Other Vendor GPU

NA

## Performance Reference


To get the supported LLMs, GPUs, and performance reference, please check [Performance of llama.cpp on Intel GPU with SYCL backend](https://github.com/ggml-org/llama.cpp/discussions/23313).

You could update your test result in it directly.

## Docker

Please refer to [Docker with SYCL](../docker.md#docker-with-sycl) for details.

## Quick Development WOW

This chapter is for quick development & try with SYCL backend on Intel GPU.

You need to install following software before development:
   - Intel GPU driver
   - oneAPI package
   - other development tools.

Please refer to [Linux](#linux) or [Windows](#windows-1) for above installation and resolve the trouble in usage. They have the detailed guide.

- Linux

```
## build from source code
./examples/sycl/build.sh

## run CONV_2D_DW unit test cases
./build/bin/test-backend-ops -b SYCL0 -o CONV_2D_DW

## run all unit test cases
./build/bin/test-backend-ops -b SYCL0

## run with LLM on the first GPU
./examples/sycl/test.sh -mg 0 -m xxxx.gguf

## run service with LLM on the first GPU
export ONEAPI_DEVICE_SELECTOR="level_zero:0"
./examples/sycl/start-svr.sh -m xxxx.gguf

## update the docs/ops.md for new/update OPs
./examples/sycl/update-ops-doc.sh
```

- Windows

```
## build from source code
examples\sycl\win-build-sycl.bat

## check the runtime DLL dependencies of the build output or a release package
examples\sycl\win-check-dlls.bat

## run CONV_2D_DW unit test cases
build\bin\test-backend-ops.exe -b SYCL0 -o CONV_2D_DW

## run all unit test cases
build\bin\test-backend-ops.exe -b SYCL0

## run LLM on the first GPU
examples\sycl\win-test.bat -mg 0 -m xxxx.gguf

## run service with LLM on the first GPU
set ONEAPI_DEVICE_SELECTOR="level_zero:0"
examples\sycl\win-start-svr.bat -m xxxx.gguf

## update the docs/ops.md for new/update OPs
examples\sycl\win-update-ops-doc.bat
```


## Linux

### I. Setup Environment

1. **Install GPU drivers**

  - **Intel GPU**

Intel data center GPUs drivers installation guide and download page can be found here: [Get Intel dGPU Drivers](https://dgpu-docs.intel.com/driver/installation.html#ubuntu-install-steps).

*Note*: for client GPUs *(iGPU & Arc A-Series)*, please refer to the [client iGPU driver installation](https://dgpu-docs.intel.com/driver/client/overview.html).

Once installed, add the user(s) to the `video` and `render` groups.

```sh
sudo usermod -aG render $USER
sudo usermod -aG video $USER
```

*Note*: logout/re-login for the changes to take effect.

Verify installation through `clinfo`:

```sh
sudo apt install clinfo
sudo clinfo -l
```

Sample output:

```sh
Platform #0: Intel(R) OpenCL Graphics
 `-- Device #0: Intel(R) Arc(TM) A770 Graphics

Platform #0: Intel(R) OpenCL HD Graphics
 `-- Device #0: Intel(R) Iris(R) Xe Graphics [0x9a49]
```

2. **Install Intel® oneAPI Toolkit**

SYCL backend depends on:
  - Intel® oneAPI DPC++/C++ compiler/running-time.
  - Intel® oneAPI DPC++/C++ library (oneDPL).
  - Intel® oneAPI Deep Neural Network Library (oneDNN).
  - Intel® oneAPI Math Kernel Library (oneMKL).

- **For Intel GPU**

With the 2026.0 release, the Intel® oneAPI Base toolkit and the HPC toolkit are combined into the **Intel® oneAPI Toolkit**, and **oneDNN is removed from the Intel® Deep Learning Essentials** package (oneDNN is distributed separately since then). The **Intel® oneAPI Toolkit** includes oneDNN until 2027.0.

It's recommended to install the **Intel® oneAPI Toolkit**. This includes all dependencies for the SYCL backend.

The **Intel® oneAPI Toolkit** can be obtained from the official [Intel® oneAPI Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html) page.

Please follow the instructions for downloading and installing the Toolkit for Linux, and preferably keep the default installation values unchanged, notably the installation path *(`/opt/intel/oneapi` by default)*.

Following guidelines/code snippets assume the default installation values. Otherwise, please make sure the necessary changes are reflected where applicable.

Upon a successful installation, SYCL is enabled for the available Intel devices, along with relevant libraries such as oneAPI oneDNN for Intel GPUs.

|Verified release|
|-|
|2026.2 |
|2026.1 |
|2025.3.3 |
|2025.2.1|
|2025.1|
|2024.1|

3. **Verify installation and environment**

In order to check the available SYCL devices on the machine, please use the `sycl-ls` command.
```sh
source /opt/intel/oneapi/setvars.sh
sycl-ls
```

- **Intel GPU**

When targeting an intel GPU, the user should expect one or more devices among the available SYCL devices. Please make sure that at least one GPU is present via `sycl-ls`, for instance `[level_zero:gpu]` in the sample output below:

```
[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Arc(TM) A770 Graphics 12.55.8 [1.3.29735+27]
[level_zero:gpu][level_zero:1] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) UHD Graphics 730 12.2.0 [1.3.29735+27]
[opencl:cpu][opencl:0] Intel(R) OpenCL, 13th Gen Intel(R) Core(TM) i5-13400 OpenCL 3.0 (Build 0) [2025.20.8.0.06_160000]
[opencl:gpu][opencl:1] Intel(R) OpenCL Graphics, Intel(R) Arc(TM) A770 Graphics OpenCL 3.0 NEO  [24.39.31294]
[opencl:gpu][opencl:2] Intel(R) OpenCL Graphics, Intel(R) UHD Graphics 730 OpenCL 3.0 NEO  [24.39.31294]
```

### II. Build llama.cpp

HTTPS downloads, including Hugging Face models, require OpenSSL development libraries at build time. See the [build prerequisites](../build.md) for installation commands. If OpenSSL is not found, the build can still complete without HTTPS support.

#### Intel GPU

```sh
# Uses FP32, consider using FP16 for better performance in most cases
./examples/sycl/build.sh
```

or

```sh
# Export relevant ENV variables
source /opt/intel/oneapi/setvars.sh

# Option 1: Use FP16 (recommended for better performance in most cases)
cmake -B build -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL_F16=ON

# Option 2: Use FP32
cmake -B build -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx

# build all binary
cmake --build build --config Release -j -v
```

It is possible to come across some precision issues when running tests that stem from using faster
instructions, which can be circumvented by setting the environment variable `SYCL_PROGRAM_COMPILE_OPTIONS`
as `-cl-fp32-correctly-rounded-divide-sqrt`

### III. Run the inference

#### Retrieve and prepare model

You can refer to the general [*Obtaining and quantizing models*](../../README.md#obtaining-and-quantizing-models) guide for model preparation, or download an already quantized model like [llama-2-7b.Q4_0.gguf](https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_0.gguf?download=true) or [Meta-Llama-3-8B-Instruct-Q4_0.gguf](https://huggingface.co/aptha/Meta-Llama-3-8B-Instruct-Q4_0-GGUF/resolve/main/Meta-Llama-3-8B-Instruct-Q4_0.gguf).

##### Check device

1. Enable oneAPI running environment

```sh
source /opt/intel/oneapi/setvars.sh
```

2. List devices information

Similar to the native `sycl-ls`, available SYCL devices can be queried as follow:

```sh
./build/bin/llama-ls-sycl-device
```

This command will only display the selected backend that is supported by SYCL. The default backend is level_zero. For example, in a system with 2 *Intel GPU* it would look like the following:
```
found 2 SYCL devices:

|  |                  |                                             |Compute   |Max compute|Max work|Max sub|               |
|ID|       Device Type|                                         Name|capability|units      |group   |group  |Global mem size|
|--|------------------|---------------------------------------------|----------|-----------|--------|-------|---------------|
| 0|[level_zero:gpu:0]|               Intel(R) Arc(TM) A770 Graphics|       1.3|        512|    1024|     32|    16225243136|
| 1|[level_zero:gpu:1]|                    Intel(R) UHD Graphics 770|       1.3|         32|     512|     32|    53651849216|
```

#### Choose level-zero devices

|Chosen Device ID|Setting|
|-|-|
|0|`export ONEAPI_DEVICE_SELECTOR="level_zero:0"` or no action|
|1|`export ONEAPI_DEVICE_SELECTOR="level_zero:1"`|
|0 & 1|`export ONEAPI_DEVICE_SELECTOR="level_zero:0;level_zero:1"`|

#### Execute

Choose one of following methods to run.

1. Script

- Use device 0:

```sh
./examples/sycl/test.sh -mg 0
```
- Use multiple devices:

```sh
./examples/sycl/test.sh
```

- Run llama-server:

```sh
./examples/sycl/start-svr.sh -m PATH/MODEL_FILE
```

2. Command line
Launch inference

There are two device selection modes:

- Single device: Use one device assigned by user. Default device id is 0.
- Multiple devices: Automatically choose the devices with the same backend.

In two device selection modes, the default SYCL backend is level_zero, you can choose other backend supported by SYCL by setting environment variable ONEAPI_DEVICE_SELECTOR.

| Device selection | Parameter                              |
|------------------|----------------------------------------|
| Single device    | --split-mode none --main-gpu DEVICE_ID |
| Multiple devices | --split-mode layer (default)           |
| Multiple devices | --split-mode tensor (tensor parallelism) |

`--split-mode tensor` (tensor parallelism) shards each layer across the selected
GPUs. It requires flash attention, which is auto-enabled when `--flash-attn` is
left at its default `auto`, so `--split-mode tensor` works out of the box.
Passing `--flash-attn off` together with `--split-mode tensor` is rejected at
context creation. The default `f16` KV cache is recommended. Tensor parallelism
is currently optimized for 2 GPUs; other device counts fall back to a generic
all-reduce.

Examples:

- Use device 0:

```sh
ZES_ENABLE_SYSMAN=1 ./build/bin/llama-completion -no-cnv -m models/llama-2-7b.Q4_0.gguf -p "Building a website can be done in 10 simple steps:" -n 400 -e -ngl 99 -sm none -mg 0 --load-mode auto
```

- Use multiple devices:

```sh
ZES_ENABLE_SYSMAN=1 ./build/bin/llama-completion -no-cnv -m models/llama-2-7b.Q4_0.gguf -p "Building a website can be done in 10 simple steps:" -n 400 -e -ngl 99 -sm layer --load-mode auto
```

*Notes:*

- Upon execution, verify the selected device(s) ID(s) in the output log, which can for instance be displayed as follow:

```sh
detect 1 SYCL GPUs: [0] with top Max compute units:512
```
Or
```sh
use 1 SYCL GPUs: [0] with Max compute units:512
```

User can use the device management in [docs/multi-gpu.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md), like parameter `--device SYCL0,SYCL1` to assign one or more devices.

## Windows

### Install GPU driver

Intel GPU drivers instructions guide and download page can be found here: [Get Intel GPU Drivers](https://www.intel.com/content/www/us/en/products/docs/discrete-gpus/arc/software/drivers.html).

### Option 1: download the binary package directly

Download the binary package for Windows from: https://github.com/ggml-org/llama.cpp/releases.

Extract the package to local folder, run the llama tools directly. Refer to [Run the inference](#iii-run-the-inference-1).

Note, the package includes the SYCL running time and all depended dll files, no need to install oneAPI package and activate them.

### Option 2: build locally from the source code.

#### I. Setup environment

1. Install Visual Studio

If you already have a recent version of Microsoft Visual Studio, you can skip this step. Otherwise, please refer to the official download page for [Microsoft Visual Studio](https://visualstudio.microsoft.com/downloads/). During installation, select the **Desktop development with C++** workload (required for `cl.exe` and Windows build tools).

2. Install Intel® oneAPI Toolkit

SYCL backend depends on:
  - Intel® oneAPI DPC++/C++ compiler/running-time.
  - Intel® oneAPI DPC++/C++ library (oneDPL).
  - Intel® oneAPI Deep Neural Network Library (oneDNN).
  - Intel® oneAPI Math Kernel Library (oneMKL).

a. Install the toolkit

It's recommended to install the [Intel® oneAPI Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit.html).
Alternatively, users can install **Intel® Deep Learning Essentials** + **oneDNN** to provide the necessary libraries with lesser size.

Please follow the instructions for downloading and installing the Toolkit for Windows, and preferably keep the default installation values unchanged, notably the installation path *(`C:\Program Files (x86)\Intel\oneAPI` by default)*.

Following guidelines/code snippets assume the default installation values. Otherwise, please make sure the necessary changes are reflected where applicable.

b. Enable oneAPI running environment:

- Type "oneAPI" in the search bar, then open the `Intel oneAPI command prompt for Intel 64 for Visual Studio 2022` App.

- On the command prompt, enable the runtime environment with the following:
```
"C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
```

- if you are using Powershell, enable the runtime environment with the following:

```
cmd.exe "/K" '"C:\Program Files (x86)\Intel\oneAPI\setvars.bat" && powershell'
```

c. Verify installation

In the oneAPI command line, run the following to print the available SYCL devices:

```
sycl-ls.exe
```

There should be one or more *level-zero* GPU devices displayed as **[ext_oneapi_level_zero:gpu]**. Below is example of such output detecting an *Intel Iris Xe* GPU as a Level-zero SYCL device:

Output (example):
```
[opencl:acc:0] Intel(R) FPGA Emulation Platform for OpenCL(TM), Intel(R) FPGA Emulation Device OpenCL 1.2  [2023.16.10.0.17_160000]
[opencl:cpu:1] Intel(R) OpenCL, 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz OpenCL 3.0 (Build 0) [2023.16.10.0.17_160000]
[opencl:gpu:2] Intel(R) OpenCL Graphics, Intel(R) Iris(R) Xe Graphics OpenCL 3.0 NEO  [31.0.101.5186]
[ext_oneapi_level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Iris(R) Xe Graphics 1.3 [1.3.28044]
```

3. Install build tools:\
   a. Download & install cmake for Windows: https://cmake.org/download/ (CMake can also be installed from Visual Studio Installer)\
   b. The new Visual Studio will install Ninja as default. (If not, please install it manually: https://ninja-build.org/)

#### II. Build llama.cpp

You could download the release package for Windows directly, which including binary files and depended oneAPI dll files.

Choose one of following methods to build from source code.

##### Option 1: Script

```sh
# Uses FP32, consider using FP16 for better performance in most cases
.\examples\sycl\win-build-sycl.bat
```
##### Option 2: CMake

On the oneAPI command line window, step into the `llama.cpp` main directory and run one of the following methods:

#### Method A: Standard CMake commands

```
# Initialize the Intel oneAPI environment variables (required for icx and SYCL libraries)
@call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 --force

# Configure the build (choose Option 1 OR Option 2):
# Option 1: Use FP16 (recommended for better performance in most cases)
cmake -B build -G "Ninja" -DGGML_SYCL=ON -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx -DCMAKE_BUILD_TYPE=Release -DGGML_SYCL_F16=ON

# Option 2: Or FP32
cmake -B build -G "Ninja" -DGGML_SYCL=ON -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx -DCMAKE_BUILD_TYPE=Release

# Build all binaries in Release mode
cmake --build build --config Release -j
```

#### Method B: CMake presets (alternative shortcut)

You can also use the predefined presets in CMakePresets.json to configure and build llama-completion:

```
# Release build with FP16 enabled
cmake -DGGML_SYCL_F16=ON --preset x64-windows-sycl-release
cmake --build build-x64-windows-sycl-release -j --target llama-completion

# Release build with default FP32
cmake --preset x64-windows-sycl-release
cmake --build build-x64-windows-sycl-release -j --target llama-completion

# Debug build
cmake --preset x64-windows-sycl-debug
cmake --build build-x64-windows-sycl-debug -j --target llama-completion
```

##### Option 3: Visual Studio

You have two options to use Visual Studio to build llama.cpp:
- As CMake Project using CMake presets.
- Creating a Visual Studio solution to handle the project.

**Note**:

All following commands are executed in PowerShell.

###### - Open as a CMake Project

You can use Visual Studio to open the `llama.cpp` folder directly as a CMake project. Before compiling, select one of the SYCL CMake presets:

- `x64-windows-sycl-release`

- `x64-windows-sycl-debug`

*Notes:*
- For a minimal experimental setup, you can build only the inference executable using:

    ```Powershell
    cmake --build build --config Release -j --target llama-completion
    ```

###### - Generating a Visual Studio Solution

You can use Visual Studio solution to build and work on llama.cpp on Windows. You need to convert the CMake Project into a `.sln` file.

If you want to use the Intel C++ Compiler for the entire `llama.cpp` project, run the following command:

```Powershell
cmake -B build -G "Visual Studio 17 2022" -T "Intel C++ Compiler 2025" -A x64 -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release
```

If you prefer to use the Intel C++ Compiler only for `ggml-sycl`, ensure that `ggml` and its backend libraries are built as shared libraries ( i.e. `-DBUILD_SHARED_LIBRARIES=ON`, this is default behaviour):

```Powershell
cmake -B build -G "Visual Studio 17 2022" -A x64 -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release \
      -DSYCL_INCLUDE_DIR="C:\Program Files (x86)\Intel\oneAPI\compiler\latest\include" \
      -DSYCL_LIBRARY_DIR="C:\Program Files (x86)\Intel\oneAPI\compiler\latest\lib"
```

If successful the build files have been written to: *path/to/llama.cpp/build*
Open the project file **build/llama.cpp.sln** with Visual Studio.

Once the Visual Studio solution is created, follow these steps:

1. Open the solution in Visual Studio.

2. Right-click on `ggml-sycl` and select **Properties**.

3. In the left column, expand **C/C++** and select **DPC++**.

4. In the right panel, find **Enable SYCL Offload** and set it to `Yes`.

5. Apply the changes and save.


*Navigation Path:*

```
Properties -> C/C++ -> DPC++ -> Enable SYCL Offload (Yes)
```

Now, you can build `llama.cpp` with the SYCL backend as a Visual Studio project.
To do it from menu: `Build -> Build Solution`.
Once it is completed, final results will be in **build/Release/bin**

*Additional Note*

- You can avoid specifying `SYCL_INCLUDE_DIR` and `SYCL_LIBRARY_DIR` in the CMake command by setting the environment variables:

    - `SYCL_INCLUDE_DIR_HINT`

    - `SYCL_LIBRARY_DIR_HINT`

- Above instruction has been tested with Visual Studio 17 Community edition and oneAPI 2025.0. We expect them to work also with future version if the instructions are adapted accordingly.

### III. Run the inference

#### Retrieve and prepare model

You can refer to the general [*Obtaining and quantizing models*](../../README.md#obtaining-and-quantizing-models) guide for model preparation, or download an already quantized model like [llama-2-7b.Q4_0.gguf](https://huggingface.co/TheBloke/Llama-2-7B-GGUF/blob/main/llama-2-7b.Q4_0.gguf) or [Meta-Llama-3-8B-Instruct-Q4_0.gguf](https://huggingface.co/aptha/Meta-Llama-3-8B-Instruct-Q4_0-GGUF/resolve/main/Meta-Llama-3-8B-Instruct-Q4_0.gguf).

##### Check device

1. Enable oneAPI running environment

On the oneAPI command line window, run the following and step into the llama.cpp directory:
```
"C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
```

2. List devices information

Similar to the native `sycl-ls`, available SYCL devices can be queried as follow:

```
build\bin\llama-ls-sycl-device.exe
```

This command will only display the selected backend that is supported by SYCL. The default backend is level_zero. For example, in a system with 2 *Intel GPU* it would look like the following:
```
found 2 SYCL devices:
|  |                  |                                             |Compute   |Max compute|Max work|Max sub|               |
|ID|       Device Type|                                         Name|capability|units      |group   |group  |Global mem size|
|--|------------------|---------------------------------------------|----------|-----------|--------|-------|---------------|
| 0|[level_zero:gpu:0]|               Intel(R) Arc(TM) A770 Graphics|       1.3|        512|    1024|     32|    16225243136|
| 1|[level_zero:gpu:1]|                    Intel(R) UHD Graphics 770|       1.3|         32|     512|     32|    53651849216|

```

##### Choose level-zero devices

|Chosen Device ID|Setting|
|-|-|
|0|Default option. You may also want to `set ONEAPI_DEVICE_SELECTOR="level_zero:0"`|
|1|`set ONEAPI_DEVICE_SELECTOR="level_zero:1"`|
|0 & 1|`set ONEAPI_DEVICE_SELECTOR="level_zero:0;level_zero:1"` or `set ONEAPI_DEVICE_SELECTOR="level_zero:*"`|

##### Execute

Choose one of following methods to run.

1. Script (replace `PATH\MODEL_FILE` with the path to your downloaded `.gguf` model file)
- Run test:
  ```
  examples\sycl\win-test.bat
  ```
- Run llama-server:
  ```
  examples\sycl\win-start-svr.bat -m PATH\MODEL_FILE
  ```

2. Command line

Launch inference

There are two device selection modes:

- Single device: Use one device assigned by user. Default device id is 0.
- Multiple devices: Automatically choose the devices with the same backend.

In two device selection modes, the default SYCL backend is level_zero, you can choose other backend supported by SYCL by setting environment variable ONEAPI_DEVICE_SELECTOR.

| Device selection | Parameter                              |
|------------------|----------------------------------------|
| Single device    | --split-mode none --main-gpu DEVICE_ID |
| Multiple devices | --split-mode layer (default)           |
| Multiple devices | --split-mode tensor (tensor parallelism) |

`--split-mode tensor` (tensor parallelism) shards each layer across the selected
GPUs. It requires flash attention, which is auto-enabled when `--flash-attn` is
left at its default `auto`, so `--split-mode tensor` works out of the box.
Passing `--flash-attn off` together with `--split-mode tensor` is rejected at
context creation. The default `f16` KV cache is recommended. Tensor parallelism
is currently optimized for 2 GPUs; other device counts fall back to a generic
all-reduce.

Examples:

- Use device 0:

```
build\bin\llama-completion.exe -no-cnv -m models\llama-2-7b.Q4_0.gguf -p "Building a website can be done in 10 simple steps:\nStep 1:" -n 400 -e -ngl 99 -sm none -mg 0 --load-mode auto
```

- Use multiple devices:

```
build\bin\llama-completion.exe -no-cnv -m models\llama-2-7b.Q4_0.gguf -p "Building a website can be done in 10 simple steps:\nStep 1:" -n 400 -e -ngl 99 -sm layer --load-mode auto
```


Note:

- Upon execution, verify the selected device(s) ID(s) in the output log, which can for instance be displayed as follow:

```sh
detect 1 SYCL GPUs: [0] with top Max compute units:512
```

Or

```sh
use 1 SYCL GPUs: [0] with Max compute units:512
```

User can use the device management in [docs/multi-gpu.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md), like parameter `--device SYCL0,SYCL1` to assign one or more devices.

## Environment Variable

### Build

| Name               | Value                                 | Function                                    |
|--------------------|---------------------------------------|---------------------------------------------|
| GGML_SYCL          | ON (mandatory)                        | Enable build with SYCL code path.           |
| GGML_SYCL_TARGET   | INTEL *(default)*                     | Set the SYCL target device type.            |
| GGML_SYCL_DEVICE_ARCH | Optional                           | Set the SYCL device architecture. Setting the device architecture can improve the performance. See the table [--offload-arch](https://github.com/intel/llvm/blob/sycl/sycl/doc/design/OffloadDesign.md#--offload-arch) for a list of valid architectures. |
| GGML_SYCL_DEVICE_CODE_SPLIT | per_kernel, per_source, auto (empty: compiler default) | Passed as `-fsycl-device-code-split`. Under JIT the default groups a source file's kernels into few large device images, and the first use of any kernel compiles its whole image; `per_kernel` compiles only the kernels a run uses, at the cost of a much longer link. |
| GGML_SYCL_F16      | OFF *(default)* \|ON *(optional)*     | Enable FP16 build with SYCL code path. [1.](#sycl-f16-footnote) |
| GGML_SYCL_SUPPORT_XMX | ON *(default)* \|OFF *(Optional)* | Build the code paths that use XMX (DPAS) instructions. Set OFF for AOT builds targeting iGPUs without XMX, which otherwise fail to compile. |
| GGML_SYCL_GRAPH    | ON *(default)* \|OFF *(Optional)*     | Enable build with [SYCL Graph extension](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_oneapi_graph.asciidoc). |
| GGML_SYCL_DNN      | ON *(default)* \|OFF *(Optional)*     | Enable build with oneDNN.                   |
| GGML_SYCL_XMX_EMULATION | OFF *(default)* \|ON *(debug)* | Compute the XMX instructions (ESIMD `dpas`, `joint_matrix`) in software (`xmx-compat.hpp`), so kernels run on devices that lack their XMX shape, e.g. the 8-wide Xe-HPG kernels on Xe2 (see `GGML_SYCL_HWEMUL`); a `joint_matrix` kernel of a sub-group size the device lacks runs on logical sub-groups. Slow. |
| GGML_SYCL_SUPPORT_LEVEL_ZERO_API | ON *(default)* \|OFF *(Optional)* | Support to use Level Zero API for device memory allocation. Requires Level Zero headers/library at build time and Intel GPU driver (Level Zero runtime) at run time. Reduces system RAM usage during multi-GPU inference. SYCL backend always runs on Level Zero running time even if it's set as OFF (the SYCL API is then used for memory allocation).|
| CMAKE_C_COMPILER   | `icx` *(Linux)*, `icx/cl` *(Windows)* | Set `icx` compiler for SYCL code path.      |
| CMAKE_CXX_COMPILER | `icpx` *(Linux)*, `icx` *(Windows)*   | Set `icpx/icx` compiler for SYCL code path. |

1. <a id="sycl-f16-footnote"></a>FP32 or FP16 have different performance impact to LLM. Recommended to test them for better prompt processing performance on your models. You need to rebuild the code after change `GGML_SYCL_F16=OFF/ON`.

### Runtime

| Name              | Value            | Function                                                                                                                  |
|-------------------|------------------|---------------------------------------------------------------------------------------------------------------------------|
| GGML_SYCL_DEBUG   | 0 (default) or 1 | Enable log function: GGML_SYCL_DEBUG() for common debug. |
| GGML_SYCL_DEV_DEBUG   | 0 (default) or 1 | Enable log function: GGML_SYCL_DEV_DEBUG() for developmental purposes by replacing GGML_SYCL_DEBUG() in special codes. Restore to GGML_SYCL_DEBUG() before committing code.|
| GGML_SYCL_DEV2DEV_MEMCPY | 0 (default), 1, 2 | Choose the method of dev2dev memory copy.<br>Value: <br>*  0: SYCL API (default), only support dGPUs.<br>* 1: L0 API -- Better performance, only support dGPUs, found to lead to abnormal crash in some case. <br>* 2: Host Forward -- Most stable method for all cases (including iGPU + dGPU*N), but with lower performance (-2% to -5%).<br>SYCL & L0 API are easy to be impacted by Intel GPU driver issue. When you meet the garbled output or crash issues in multiple GPUs case, try with this debug flag to work around or check the issue.|
| GGML_SYCL_ENABLE_COMMU_FAST | 0 (default) or 1 | Enable fast communication between GPUs for `-sm tensor` on Linux when the GPUs share a SYCL context. Driver issues can cause failures in some workloads. |
| GGML_SYCL_ENABLE_FLASH_ATTN | 1 (default) or 0| Enable Flash-Attention. It can reduce memory usage. The performance impact depends on the LLM.|
| GGML_SYCL_ENABLE_OPT | 0 or 1 (default)| Enable optimize features for Intel GPUs. (Recommended to 0 for Intel devices older than Gen 10) |
| GGML_SYCL_ENABLE_GRAPH | 0 (default) or 1 | Enable SYCL graph recording and replay. Each device records its own graph. oneMKL GEMMs are supported; oneDNN capture requires version 3.12.3 or newer. Host-waiting attention paths remain excluded. Disabled by default; performance depends on the workload and device. |
| GGML_SYCL_GRAPH_RECORD_THRESHOLD | 8 (default) or positive integer | To improve the effectiveness of saving SYCL graphs, set the number of consecutive times a SYCL graph must remain stable before it is recorded. Only used with `GGML_SYCL_ENABLE_GRAPH=1`. [1.](#sycl-graph-support) |
| GGML_SYCL_GRAPH_EVICTION_TIMEOUT | 10 (default) or positive integer | Seconds a cached SYCL graph can go unused before it is evicted. Checked on a sweep that runs every half of this timeout. |
| GGML_SYCL_ENABLE_HOST_PINNED_MEM | 0 or 1 (default) | Enable host pinned memory to speed up copy data from host to device. When disable it, host memory will common malloc() on CPU. Disable it when use `--load-mode mlock`.|
| GGML_SYCL_HOST_PINNED_MEM_2G | 0 (default) or 1 | Limit the max memory allocation to be no more than 2GB when enable host pinned memory. USM allocations above 2 GiB take the relaxed/large-allocation path, which serializes H2D copies with compute and prevents copy/compute overlap. It will impact the startup time. Need more test. Depend on `GGML_SYCL_ENABLE_HOST_PINNED_MEM=1`.|
| GGML_SYCL_UPLOAD_STAGING_SLOTS | 4 (default) or non-negative integer | Number of 8 MiB pinned host slots used to stage tensor uploads (model loading), so the host copy of one slot overlaps the transfer of the previous one. Set to 0 to use the old path: a malloc'd bounce buffer and a blocking copy per tensor. |
| GGML_SYCL_GET_MEM_API | 0 (default) or 1  | Set to get memory info (free, total) by Level Zero or SYCL API:<br>0 - Level Zero API: support more GPUs, only run on Level Zero running time. When there is an error, fallback to call SYCL API. Depend on GGML_SYCL_SUPPORT_LEVEL_ZERO_API.<br>1 - SYCL API: legacy, support more running time, it can't get the free size of some GPUs (like Arc770). In such case, return the free size as value of total size.|
| GGML_SYCL_USE_LEVEL_ZERO_API | 1 (default) or 0 | Use Level Zero API for device memory allocation instead of SYCL. Reduces system RAM usage on Intel dGPUs by avoiding DMA-buf/TTM host memory staging. Requires GGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON at build time. SYCL backend always runs on Level Zero running time even if it's set as OFF (the SYCL API is then used for memory allocation).|
| GGML_SYCL_ENABLE_DNN | 0 or 1 (default)| Enable running computations through oneDNN and always use oneMKL. |
| GGML_SYCL_DNN_DETERMINISTIC | 0 (default) or 1 | Request oneDNN's deterministic mode (`primitive_attr::set_deterministic`) for the oneDNN matmuls (`DnnlGemmWrapper`). Some GEMM shapes split the K reduction across work-groups and accumulate with atomics, so repeated runs on the same input can round differently. With 1, oneDNN is asked to run those matmuls deterministically. The speed change depends on the shape: some shapes get slower, some do not change, some get faster. Only used with `GGML_SYCL_ENABLE_DNN=1`; the oneDNN flash-attention path (`GGML_SYCL_FA_ONEDNN`) is not covered. |
| GGML_SYCL_FA_ONEDNN | 1 (default) or 0 | Enable the oneDNN fused SDPA (flash-attention) path on supported GPUs. Set to 0 to always use the native SYCL flash-attention kernel. |
| GGML_SYCL_FA_ONEDNN_MAX_KV | 0 (default, disabled) or positive integer | By default (0), all sequences are handled by the oneDNN fused SDPA path, regardless of KV length; a positive value caps that length, past which sequences fall back to the native kernel. If GPU driver watchdog resets (DEVICE_LOST) occur during long-context inference, set this near the context depth where they start, e.g. 24576. |
| GGML_SYCL_FA_DPAS | 1 (default), 0 or 2 | Enable XMX flash attention on Xe2 or newer GPUs (Arc B-series, Lunar Lake, Panther Lake, Wildcat Lake) with up to 32 query heads per KV head. Mode 1 reads matching q4_0, q4_1 or q8_0 K/V caches directly for batches up to 31 tokens, and f16 caches for 2 to 31 tokens, at head sizes 64, 96, 128, 256 or 512. Mode 2 also enables experimental prefill for 32 or more tokens and head sizes 64, 96, 128 or 256, including per-sequence K/V row lists. Prefill reads f16 caches directly and converts q4_0, q4_1 or q8_0 K/V to f16 once per attention call when the staging budget allows. Mode 0 disables these kernels. |
| GGML_SYCL_FA_XMX | 1 (default) or 0 | Enable the XMX flash-attention kernel for batches of 64 tokens or more over at least 1024 KV cells on Arc B-series GPUs, head sizes 64, 128 and 256. It needs a bit-packed mask (see GGML_SYCL_KQ_MASK_BITS) or none, takes the K/V row lists of a unified KV cache, and unpacks the KV cache in small chunks. Set to 0 to use oneDNN or oneMKL. |
| GGML_SYCL_FA_DPAS_F16_KV | 0 (default) or 1 | Set to 1 to also run single-token decode for an F16 KV cache (`-ctk f16 -ctv f16`) at head size 256 with at least 6 query heads per KV head on the XMX kernel of `GGML_SYCL_FA_DPAS`, on Xe2 or newer GPUs. Faster at long context. Has no effect when `GGML_SYCL_FA_DPAS=0`. Any other numeric value is reported with a warning in the log and treated as 0. Experimental. |
| GGML_SYCL_FA_DPAS_Q8_0_RETILE | 0 (default) or 1 | Set to 1 to use 64-key instead of 128-key tiles in the XMX kernel of `GGML_SYCL_FA_DPAS` for single-token decode with a q8_0 KV cache at head size 256 and at most 16 query heads per KV head; other shapes are unchanged. Faster at long context. Has no effect when `GGML_SYCL_FA_DPAS=0`. Any other numeric value is reported with a warning in the log and treated as 0. |
| GGML_SYCL_ENABLE_VMM | 0 or 1 (default) | Enable the virtual-memory device pool. |
| GGML_SYCL_ENABLE_MKL_FA | 1 (default), bitset, or 0 | Enable oneMKL GEMM flash attention for XMX-accelerated prompt processing with quantized KV cache. Automatically activates during prefill (prompt processing) when all conditions are met: (1) flash-attn enabled (`-fa` or `--flash-attn on`), (2) KV cache quantized (`--cache-type-k q8_0 --cache-type-v q8_0` or other `*_0/*_1` types), (3) batch size ≥ 1024 (`--batch-size 1024`), (4) prompt length ≥ 1024 tokens. Set to 0 to force the TILE kernel for A/B testing. Other non-zero values are a bitset for A/B testing of the older, slower kernels: bit 2 normalizes the output one head at a time; bit 4 keeps the two-pass softmax (reads the scores twice), the separate accumulate kernel and the full-size query tile (without it a tile's f32 scores are capped at 24 MiB, unless GGML_SYCL_MKL_FA_Q_TILE is set). E.g. 5 = oneMKL with the older softmax. Example minimum command: `llama-cli -m model.gguf -fa -ngl 99 --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 1024 -p "your prompt"` |
| GGML_SYCL_MKL_FA_DEBUG | 0 (default) or 1 | Enable per-call diagnostic logging for MKL flash attention: GEMM/softmax timings, interleaved-head detection, and buffer memory usage. |
| GGML_SYCL_FA_TILE_DEBUG | 0 (default) or 1 | Enable per-call diagnostic logging for the flash-attention TILE kernel dispatcher: head dims (DKQ/DV), GQA ratio, query rows, KV length, and whether the GQA-optimized variant is selected. |
| GGML_SYCL_MEMTRACE | 0 (default), 1, 2 | Enable record and output memory allocation diagnostics. Requires `-lv 4`. <br>0 -  Disable<br>1 - Basic memory info, including current and peak allocations, as well allocations from other sources, and the device free memory before each model buffer allocation, around 50 lines per model load.<br>2 - More verbose, logging around 900 specific allocations and deallocations. |
| GGML_SYCL_MEMTRACE_STEP | 64 (default) or positive integer | With GGML_SYCL_MEMTRACE=1, the minimum growth in memory usage to trigger another log record. |
| GGML_SYCL_MKL_FA_DIAG | 0 (default) or 1 | Enable output fingerprinting for MKL flash attention. Dumps the first 64 float output values for the first 6 FA calls with n_kv ≥ 1024, labeled with kernel type (MKL/TILE/VEC) for cross-kernel comparison. |
| GGML_SYCL_ENABLE_FUSION | 0 or 1 (default) | Enable fused-kernel dispatch in graph compute. Unsupported types and layouts fall back to the standalone op kernels. See `ggml_sycl_can_fuse()`. |
| GGML_SYCL_CONSTPROP_CONSUMER | 0 or 1 (default) | Read private constant fill/repeat inputs inside the lightning indexer and construct constant-initialized SET_ROWS outputs (up to 262144 rows) in one kernel. When an ADD reads that SET_ROWS output whole (the DSA top-k mask chain), the ADD writes the result in the same kernel and neither the SET_ROWS nor its fill is allocated. Shared or modified inputs use the normal kernels. |
| GGML_SYCL_TOP_K_MASK_BLOCKS | 0 or 1 (default) | Offer `GGML_OP_TOP_K_MASK` with blocks (the k-pool form of qwen4exp and glm5-next), so those models build the selection as one TOP_K_MASK node. With 0 they build the scattered selection list (fills, SET_ROWS, VIEW, CONT) instead. Either form runs as sparse flash attention without a dense mask when GGML_SYCL_FUSE_QSA_FA_MASK applies; the TOP_K_MASK form also needs no scatter, and with the tiled lightning indexer it reads the picks' scores from the indexer instead of a score tensor. The form without blocks (DSA) is always offered. |
| GGML_SYCL_FUSE_CONV_WINDOW | 0 or 1 (default) | Recurrent conv layers (e.g. qwen4exp): form the conv window of `ssm_conv` from the cached state and the new tokens inside the kernel, and write the new state to the cache from there. Saves the concat, cont and cpy launches of each layer. |
| GGML_SYCL_GDN_STATE_STORE | 0 or 1 (default) | When `gated_delta_net` writes its recurrent state straight into the cache (fused cpy), store it with uncached cache hints, so its lines are not left dirty in L2. Else the next kernels (rms_norm_mul, the attn_gate and ssm_out mat-vecs) pay their writeback. |
| GGML_SYCL_GDN_CHUNKED | 0 or N (default 64) | Run `gated_delta_net` batches of at least N tokens (scalar gate, head size 16/32/64/128) in chunks of 64 tokens: the per-chunk WY factors are built for every chunk at once, and only one pass walks the chunks in order, instead of every token. Writes the final state only, so batches that keep rollback snapshots (speculative decoding, MTP) stay on the recurrent kernel. 0 turns it off. |
| GGML_SYCL_GDN_CHUNKED_XMX | 0, 1 (default) or 2 | Chunked `gated_delta_net` on f16 XMX tiles with f32 sums, where the device has them: 1 builds the chunk factors (k.k, q.k, the inverse of the chunk's triangular system, U and W) and walks the chunks on XMX; 2 keeps the factors scalar and only walks the chunks on XMX; 0 is all scalar. |
| GGML_SYCL_GDN_STATE_GATHER | 0 or 1 (default) | Recurrent layers with one sequence (e.g. qwen4exp): skip the `GET_ROWS` that gathers the recurrent state from the cache when its only reader is `gated_delta_net`, and let the kernel read the cache rows itself. Saves one state copy (3 MiB on qwen4exp) per layer and token. |
| GGML_SYCL_GDN_QK_NORM | 0 or 1 (default) | For a batch of up to 8 tokens per sequence, `gated_delta_net` reads its raw q/k rows and applies their L2 norms (the `rms_norm` + `scale` pair that qwen4exp builds) itself, so those 2 kernels per recurrent layer are skipped. Longer batches keep the separate norm kernels. |
| GGML_SYCL_Q8_0_SIBLINGS | 0, 1 (default) or 2 | One token: two reordered Q8_0 mat-vecs that read the same activation (K 2048 to 4095, e.g. qwen4exp `attn_qkv` + `attn_gate`) run as one ESIMD kernel that loads each activation stripe once. `graph_optimize` moves the second one right behind the first, so ggml-alloc plans its buffer there. 2 uses 256 GRF. |
| GGML_SYCL_FUSE_NORM_GATE | 0 or 1 (default) | `rms_norm(x) * w * gate(z)` with a sigmoid or silu gate (`build_norm_gated`) as one kernel, one sub-group per row, when z is a mat-vec computed before the norm. |
| GGML_SYCL_Q8_0_F32_ROWS | 0 or 1 (default) | One token: a reordered Q8_0 mat-vec with K >= 4096 and an f32 mat-vec of at most 8 rows of the same activation (qwen4exp `hc_*_down` + `hc_*_inject`) in one launch; `graph_optimize` moves the f32 one behind the Q8_0 one. |
| GGML_SYCL_QSA_DECODE | 0 or 1 (default) | QSA layers (qwen4exp) at decode and batches of up to 8 tokens: attention over the listed cells read straight from the q8_0 or f16 cache in two launches, instead of the dense mask, f16 staging and the tile kernel. |
| GGML_SYCL_HOST_KV_WINDOW | 32768 (default) or a number of cells | With `--kv-sparse-host`: the cells of each such layer that are also kept in device memory, rounded up to a power of 2 and shared by all sequences (1088 bytes per cell and layer for qwen4exp with a q8_0 cache). Attention at decode reads a cell that is not there from host memory over the bus, which gives the same result but takes longer. 0 keeps none. |
| GGML_SYCL_QSA_DECODE_XMX | 0 or 1 (default) | With GGML_SYCL_QSA_DECODE: a q8_0 cache on the matrix engines (int8 dpas for the scores against the cache's quants, f16 dpas for the values); 0 uses the vector kernel. |
| GGML_SYCL_FUSE_QSA_LIVE | 0 or 1 (default) | QSA layers (qwen4exp): the elementwise steps that turn the indexer selection into the list flash attention reads (which slots are live, where each dead slot goes) as one launch at the final cast, instead of 14. |
| GGML_SYCL_FUSE_QSA_KPOOL | 0 or 1 (default) | QSA layers (qwen4exp): the indexer key cache chains as two launches instead of 11: the key \| zeros row written to the q8_0 cache, and the new pooled keys (gather, mean, rms norm, rope) written to their pooled slots. |
| GGML_SYCL_FUSE_NORM_ROPE | 0 or 1 (default) | `rope(rms_norm(x) * w)` (the per-head q/k norms of attention layers) as one kernel, one work-group per head row. NEOX and multi-section ropes. |
| GGML_SYCL_REORDER_TYPES | bitmask, all bits set (default) | Types eligible for per-expert SoA weight reorder. Bits: 1 = IQ3_S, 2 = IQ4_NL, 4 = Q8_0, 8 = IQ3_XXS, 16 = IQ4_XS, 32 = Q5_0, 64 = IQ2_S. Q5_0 and IQ2_S apply to MoE weights only. IQ3_XXS and IQ4_XS MoE reorder are enabled by default. Their reordered mat-vec and fused-GEMM readers support decode and later prefill; measured results and remaining experiments are recorded in SYCL-int8-xmx-plan.md. Set to 7 to disable both new formats, 15 for IQ3_XXS only, or 31 for both; use fresh processes for comparisons. Set to 0 to keep canonical MoE weights. Dense IQ3_XXS reorder still uses the IQ3_S bit. |
| GGML_SYCL_MOE_REORDER | -1 (default), 0, or 1 | Control GPU-side expert-major route ordering for quantized MoE matrix operations. The default enables it for at least 64 routed rows. Set to 0 for the direct route-major kernel or 1 to force expert-major ordering. |
| GGML_SYCL_MOE_XMX | 0 or 1 (default) | Enable the Q8_0 XMX consumer for expert-major MoE matrix operations when the device supports signed-int8 joint matrices and the average expert bucket has at least 8 routes. Set to 0 to use the SLM-tiled DP4A consumer. |
| GGML_SYCL_LIGHTNING_INDEXER | 0, 1 or 2 (default) | Lightning indexer kernel. 0 uses one sub-group per key and token. 1 scores several keys per sub-group. 2 uses XMX f16 tiles (f32 accumulation) for 8 or more tokens with F32/F16/BF16 K on devices with joint matrix support, and level 1 otherwise. |
| GGML_SYCL_ENABLE_ESIMD | 0 or 1 (default)| Enable ESIMD kernels when available. |
| GGML_SYCL_ENABLE_XMX_ESIMD | 0 or 1 (default) | Use the XMX (DPAS) multi-column mat-vec kernels for reordered Q2_K to Q6_K and Q8_0 weights on Xe2 GPUs. Speeds up speculative decoding and short prompt batches. |
| GGML_SYCL_XMX_MAX_COLS | non-negative integer, 80 (default) | Most activation columns (batch size) the `GGML_SYCL_ENABLE_XMX_ESIMD` kernels take; wider batches use the other mat-mul kernels. A larger value keeps XMX for bigger batches (as repeated launches), `0` never uses it. |
| GGML_SYCL_XMX_GLU_MAX_COLS | 0 to 16, 16 (default) | Most columns the fused gate and up XMX kernel takes; wider batches run gate and up as separate mat-vecs. 16 is the most the kernel is built for, larger values are clamped to 16 and `0` turns the fused kernel off. |
| GGML_SYCL_XMX_GATHER_TYPES | decimal bitmask, all bits set (default) | Weight formats that may use the XMX dequant-GEMM paths, which dequantize weights straight into the XMX tiles. This speeds up prompt processing of MoE models on GPUs with XMX units (Arc A- and B-series, Arc Pro, Data Center GPU Max), for example pp512 of Qwen3-30B-A3B UD-IQ3_XXS by about 50% on an Arc Pro B60. Bits:<br>* 1: IQ4_NL, 2: IQ3_S, 4: IQ4_XS, 8: IQ3_XXS, 16: IQ2_XXS, 32: IQ2_XS, 64: IQ2_S, 128: IQ1_S, 256: IQ1_M<br>* 512: Q8_0, 1024: Q4_K, 2048: Q5_K, 4096: Q6_K, 8192: Q2_K, 16384: Q3_K, 32768: Q5_0, 65536: Q2_0 (MoE `MUL_MAT_ID` only)<br>* 131072: Q4_0, 262144: Q4_1, 524288: Q5_1, 1048576: Q1_0, 2097152: MXFP4, 4194304: NVFP4, 8388608: F16, 16777216: BF16 (MoE `MUL_MAT_ID` only)<br>Add values to combine them, for example `3` for IQ4_NL and IQ3_S; `0` disables the paths. A set bit does not force the path: batches of more than 64 tokens per expert use the library GEMM unless `GGML_SYCL_MMID_SCHED` bit 2 lifts that limit. Row lengths must be a multiple of the block size (256 for the K-quants and IQ formats except IQ4_NL, 128 for Q1_0, 64 for Q2_0 and NVFP4, 32 for the others). |
| GGML_SYCL_HWEMUL | decimal bitmask, 0 (default) | In a `GGML_SYCL_XMX_EMULATION` build (ignored otherwise), adds the XMX combinations of other architectures to the device's own, so `GGML_SYCL_XMX_GATHER_SHAPES` can pick their kernels on this device: 1: Xe-HPG (Arc A-series, ARL-H; the sub-group-8 combinations), 2: Xe2, Xe3, Xe-HPC (the sub-group-16 ones). The device's own combinations stay available, so 0 is the real device. Example, the Xe-HPG f16 kernel on Xe2: `GGML_SYCL_HWEMUL=1 GGML_SYCL_XMX_GATHER_SHAPES=16`. |
| GGML_SYCL_XMX_GATHER_SHAPES | decimal bitmask, 255 (default) | XMX `joint_matrix` combinations the paths of `GGML_SYCL_XMX_GATHER_TYPES` may use; the operand type comes from `GGML_SYCL_DYNAMIC_PRECISION` and the best supported combination is picked automatically (logged as `fg_pick_combo`). Bits:<br>* Xe2, Xe3, Xe-HPC: 1: f16 8x16x16, 2: f16 16x16x16, 4: f16 32x64x16, 8: f16 32x64x32, 32: tf32 8x16x8, 64: bf16 8x16x16<br>* Xe-HPG (Arc A770, ARL-H): 16: f16 8x8x16, 128: bf16 8x8x16<br>Clear a bit to exclude a combination, or set a single bit to force one for testing. |
| GGML_SYCL_DENSE_ESIMD_MAX_COLS | nonnegative integer, per weight type (default) | Most activation columns (batch size) a quantized, contiguous, single-matrix `MUL_MAT` may have to run on the dense ESIMD dequant GEMM (Xe2 / Xe-HPC, f16 or bf16 B; it declines TF32 and F32 operands, so it is off by default in builds without `GGML_SYCL_F16`): each thread computes 32 weight rows (16 when the row count is a multiple of 16 but not of 32; other row counts keep the normal path) x 64 columns over the whole K or one K range and dequantizes the weights straight into the `dpas` operands, so no f16 copy of the weight is written. By default 1024 for the IQ formats, 256 for Q3_K, Q4_K, Q5_K and Q8_0, 128 for the others; a value here applies to every type and 0 turns the kernel off. It takes only products wider than the mat-vec kernels (more than 8 columns, and more than `GGML_SYCL_XMX_MAX_COLS` on weights the XMX mat-vec covers) and weights of at least `GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS` values. Uses the weight formats of `GGML_SYCL_MMID_ESIMD` and needs it on. Q4_0 weights take it only until their first mat-vec reorders them. |
| GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS | nonnegative integer, 15728640 (default) | Smallest weight (rows x columns) the dense ESIMD GEMM takes; smaller matrices have too few output tiles to fill the device and keep the normal path. |
| GGML_SYCL_DENSE_ESIMD_GM | positive integer, 8 (default) | Dense ESIMD GEMM thread order: row blocks per group, at most the row blocks of the weight. The column tiles of a group run together, so their weight rows are read from DRAM about once per group. |
| GGML_SYCL_DENSE_ESIMD_KRANGES | 1 to 4, auto (default) | Dense ESIMD GEMM: K ranges per output tile, each on its own thread, added with f32 atomics into a zeroed output. A split leaves at least 8 weight blocks in each range, so short rows split less than asked or not at all. Auto uses 640 / tiles ranges, at most 4, so it splits only at 320 tiles or fewer (640, the thread slot count of a B60, on every device). With a split, the f32 sum order varies run to run. |
| GGML_SYCL_DYNAMIC_PRECISION | `F16` (default with `GGML_SYCL_F16=ON`), `BF16`, `TF32` or `F32` (default otherwise) | Operand type of the XMX dequant-GEMM paths (`GGML_SYCL_XMX_GATHER_TYPES`); accumulation is always f32. `F16` is the fastest, but activations above 65504 overflow. `BF16` keeps the f32 range at a 7-bit mantissa, `TF32` keeps the range and the f16 mantissa but is about 30% slower and needs Xe2, Xe3 or Xe-HPC, and `F32` turns the XMX paths off. Ops that request a higher src1 precision ([TAG_GGML_PREC]) get it regardless of this setting. BF16 weights never take `F16` operands: they use `BF16` (or `TF32`), so their f32 range is kept. |
| GGML_SYCL_NARROW | 0 or 1 (default) | With `GGML_SCHED_NARROW` (on by default), activations that every reader converts to f16 before use are stored as f16 by the node that computes them: the gated MUL of the gated norm and of the attention output gate, read by a quantized or f16 projection on the GEMM route. Saves the f32 write, the reader's conversion and half of the tensor's memory; the projection gets the same f16 values as before. 0 keeps them f32. |
| GGML_SYCL_NARROW_MIN_COLS | 128 (default) | Fewest tokens (columns) at which a projection counts as reading its activation in f16 for `GGML_SYCL_NARROW`; the mat-vec, XMX batch and MMQ routes below it read f32. |
| GGML_SYCL_DYNAMIC_REQUIRED_PRECISION | `F32` (default), `TF32`, `BF16` or `F16` | Lowest type the XMX paths may use for an op that requests an F32 src1, such as Mistral 4 `ffn_down_exps`. The default runs such ops on the library f32 GEMM; `TF32` or `BF16` trade mantissa for speed while keeping the f32 range. `F16` ignores the request and can overflow; it is meant for testing only. |
| GGML_SYCL_MMVQ_WIDE | 0 or 1 (default) | Use the wide-load variant of the reordered Q8_0 mat-vec kernel, which reads four contiguous dwords per operand instead of one value at a time. Set to 0 to fall back to the per-value loads. Only affects Q8_0 weights in the reordered layout. |
| GGML_SYCL_SPARSE_FA | 0 (default) or 1 | Enable Sparse Flash-attention.|
| GGML_SYCL_SPARSE_FA_DEBUG | 0 (default) or 1 | Enable to debug for Sparse Flash-attention.|
| GGML_SYCL_SPARSE_FA_MARGIN | [0,..] default:256 | Set the margin value for Sparse Flash-attention.|
| GGML_SYCL_KQ_MASK_BITS | 5 (default), 0 or 1 | Pack an attention mask that the model marks with `ggml_set_binary_mask()` to one bit per KV cell in device memory. The tensor keeps its f16 type and shape, so only this backend sees the difference. 1 packs the upload, 5 also allocates only the packed size, 0 turns packing off. |
| GGML_SYCL_QSA_SPARSE_PREFILL_KV | 12288 (default) or a number of cells | Prompt processing for QSA attention layers with a q8_0 cache: from this many cells on, read only the cells the indexer selected instead of scoring the whole cache. 0 always uses the dense kernels, see GGML_SYCL_QSA_FA_NO_READBACK. |
| GGML_SYCL_QSA_FA_NO_READBACK | 0 (default) or 1 | Prompt processing for QSA (sparse top-k) attention layers, e.g. qwen4exp. By default each flash attention node gathers the union of the cells that a tile of 64 query tokens selects and runs the oneMKL GEMMs over that union. The GEMM sizes must be known on the host, so the host waits for the device once per node. Set to 1 to run the dense oneMKL kernel over the whole cache with the selection folded in: no host wait, but more GEMM work, because the union is only 20-50% of the cache at 8k-64k tokens. On qwen4exp over 3 GPUs it is 4-8% slower when the cards run one after another, so use it only with pipeline parallelism, where the host wait would stop the host from feeding the next card. |
| GGML_SYCL_XMX_GATHER_TYPES | decimal bitmask, all bits set (default) | Select which quantized weight formats may use the XMX dequant-GEMM paths. These paths dequantize the weights inside the matrix multiplication, straight into the XMX tiles, instead of writing them out as f16 and reading them back. They cover the grouped `MUL_MAT_ID` path used by MoE models, and the plain `MUL_MAT` path. Both run on the XMX units, with the operand type set by `GGML_SYCL_DYNAMIC_PRECISION`; without `GGML_SYCL_F16=ON` they are off unless that variable is set.<br>**Who benefits:** Intel GPUs with XMX units (Arc A- and B-series, Arc Pro, Data Center GPU Max) running MoE models whose expert weights use one of the formats below, for example the IQ, Q4_K_M, Q5_K_M and Q8_0 quants of Qwen3 MoE models. It speeds up prompt processing; token generation is unaffected. On an Arc Pro B60, Qwen3-30B-A3B UD-IQ3_XXS runs pp512 about 50% faster.<br>One bit per format; add the values to enable several:<br>* 1: IQ4_NL<br>* 2: IQ3_S<br>* 4: IQ4_XS<br>* 8: IQ3_XXS<br>* 16: IQ2_XXS<br>* 32: IQ2_XS<br>* 64: IQ2_S<br>* 128: IQ1_S<br>* 256: IQ1_M<br>* 512: Q8_0<br>* 1024: Q4_K<br>* 2048: Q5_K<br>* 4096: Q6_K<br>* 8192: Q2_K (grouped only)<br>* 16384: Q3_K (grouped only)<br>IQ3_S, IQ4_NL, IQ3_XXS, IQ4_XS, Q8_0, Q4_K, Q5_K and Q6_K also have an A stage for the reorder (SoA) layout, so they keep the path when `GGML_SYCL_ENABLE_OPT` has rewritten the weights; `MUL_MAT_ID` reorders these formats before the grouped GEMM runs, so for them the SoA stage is the one that runs there.<br>For example, `GGML_SYCL_XMX_GATHER_TYPES=3` (1 + 2) enables only IQ4_NL and IQ3_S. `0` disables the paths and uses the library GEMM, which is the baseline to compare against.<br>**When the path is taken:** an enabled bit allows the path but does not force it. A matrix multiplication uses it only when all of these hold:<br>* `GGML_SYCL_DYNAMIC_PRECISION` is not `F32`, and the device offers an XMX matrix shape of that type allowed by `GGML_SYCL_XMX_GATHER_SHAPES`<br>* a type available there meets the src1 precision the op asks for, if any ([TAG_GGML_PREC], see `GGML_SYCL_DYNAMIC_PRECISION`)<br>* the weight row length is a multiple of 256 (a multiple of 32 for IQ4_NL and Q8_0)<br>* the weights are contiguous and the output is F32 (`MUL_MAT_ID` also needs contiguous F32 activations)<br>* `MUL_MAT`: the batch has at most 64 tokens<br>* `MUL_MAT_ID`: the active experts receive at most 64 tokens each on average<br>Otherwise the operation falls back to the library GEMM. Weight formats not listed here are never affected by this variable. |
| GGML_SYCL_XMX_GATHER_SHAPES | decimal bitmask, 255 (default) | Select which XMX `joint_matrix` combinations (A/B type, M x N x K, sub-group size; the accumulator is always f32) the XMX dequant-GEMM paths of `GGML_SYCL_XMX_GATHER_TYPES` may use. `GGML_SYCL_DYNAMIC_PRECISION` sets the type; the combination is picked per call among the ones of that type that the device reports in `matrix_combinations` and this variable allows. The rules, in order: a tile that does not spill; a B type equal to the src1 type, so src1 is copied without a cast; the device's native DPAS tile (8x16x16 on Xe2, Xe3 and Xe-HPC, 8x8x16 on Xe-HPG), then the largest M x K. With f16 on B60 this picks 8x16x16. The log lines `fg_device_combos` (once per device) and `fg_pick_combo` (once per distinct decision) show the result. One bit per combination:<br>* 1: f16 8x16x16, sub-group 16 (Xe2, Xe3, Xe-HPC)<br>* 2: f16 16x16x16, sub-group 16 (Xe2, Xe3, Xe-HPC)<br>* 4: f16 32x64x16, sub-group 16 (Xe2, Xe3, Xe-HPC)<br>* 8: f16 32x64x32, sub-group 16 (Xe2, Xe3, Xe-HPC)<br>* 16: f16 8x8x16, sub-group 8 (Xe-HPG such as Arc A770, ARL-H)<br>* 32: tf32 8x16x8, sub-group 16 (Xe2, Xe3, Xe-HPC)<br>* 64: bf16 8x16x16, sub-group 16 (Xe2, Xe3, Xe-HPC)<br>* 128: bf16 8x8x16, sub-group 8 (Xe-HPG, ARL-H)<br>The 32x64 shapes spill registers and are much slower, so they are only taken when set alone. Set a single bit of the selected type to force a combination for testing, or clear a bit to exclude one that misbehaves on a device. If no allowed combination of the type is available, the paths are off. An AOT build with `GGML_SYCL_DEVICE_ARCH` compiles only the combinations whose sub-group size fits that target. |
| GGML_SYCL_DYNAMIC_PRECISION | `F16` (default with `GGML_SYCL_F16=ON`), `BF16`, `TF32` or `F32` (default otherwise) | Operand type of the XMX dequant-GEMM paths (`GGML_SYCL_XMX_GATHER_TYPES`). The weights are dequantized into this type and src1 (the activations) is converted to it; the accumulator is always f32.<br>* `F16`: 10-bit mantissa, values up to 65504. A larger activation becomes inf and the result NaN. XMX f16 is on all XMX GPUs.<br>* `BF16`: 7-bit mantissa, f32 range. On all XMX GPUs (8x16x16 on Xe2, Xe3, Xe-HPC; 8x8x16 on Xe-HPG).<br>* `TF32`: 10-bit mantissa, f32 range, about 30% slower than f16 on Arc Pro B60. Only Xe2, Xe3 and Xe-HPC; elsewhere the ops use the library GEMM.<br>* `F32`: the XMX paths are off, and the library GEMM and dequantize-mul-mat-vec kernels do not convert src1 to f16 either.<br>Builds without `GGML_SYCL_F16` default to `F32`, so they get the XMX speedup only when this variable is set.<br>An op can ask for a minimum src1 precision ([TAG_GGML_PREC] in ggml.h, `ggml_prec_set_src`). The XMX paths meet it in every mode: an `F16`, `Q8` or `Q4` request allows any type; a `BF16` request needs the f32 range, so in `F16` mode such an op runs on bf16, else tf32, else the library f32 GEMM; an `F32` request runs on the library f32 GEMM, unless `GGML_SYCL_DYNAMIC_REQUIRED_PRECISION` allows tf32 or bf16. The library GEMM and the dequantize-mul-mat-vec kernels of a `GGML_SYCL_F16=ON` build do not convert src1 to f16 for a `BF16` or `F32` request either. An accumulator request (`ggml_prec_set_acc`) is always met by the XMX paths, which accumulate in f32. In `F16`, `BF16` and `TF32` mode, ops without a request that the XMX paths do not take (for example a `MUL_MAT` of more than 64 tokens) still use the f16 library GEMM in a `GGML_SYCL_F16=ON` build. |
| GGML_SYCL_DYNAMIC_REQUIRED_PRECISION | `F32` (default), `TF32`, `BF16` or `F16` | How far down the XMX dequant-GEMM paths may serve an op that asks for an F32 src1 ([TAG_GGML_PREC], `ggml_prec_set_src(op, GGML_PREC_F32, 1)`, for example Mistral 4 `ffn_down_exps`, whose activations can exceed the f16 range). `F32`: such an op runs on the library f32 GEMM. `TF32`: it may run on tf32 XMX (f32 range, 10-bit mantissa; Xe2, Xe3, Xe-HPC), else the library f32 GEMM. `BF16`: it may run on tf32 XMX, else bf16 XMX (7-bit mantissa), else the library f32 GEMM. `F16`: src1 requests of any rank are ignored and the op runs like one without a request, so it can overflow f16 as `GGML_SYCL_F16=ON` builds did before; meant for testing and comparison, not for use. Like PyTorch `allow_tf32` or `NVIDIA_TF32_OVERRIDE`, it trades the mantissa of an explicit F32 request for speed and keeps the range. It has no effect with `GGML_SYCL_DYNAMIC_PRECISION=F32`. |
| GGML_SYCL_INDEXER_COMPACT | 0 or 1 (default) | Omit tiled indexer score matrices through the fusion allocation plan. Reserves score-tile and selected-score workspace beside top-k indices, reused by the graph allocator. Requires GGML_SYCL_INDEXER_QUERY_TILE; compact execution also handles short batches and small pools to preserve the worst-case allocation plan; Unsupported consumers and evaluation callbacks retain full scores and may reserve unused top-k workspace. |
| GGML_SYCL_INDEXER_QUERY_TILE | 0 (off) or 8-4096, 256 (default) | Query-row tiling for lightning indexer scoring and top-k. Reuses one score tile and defers index/selected-score copies to their original graph nodes. Supports one stream and fewer than 65536 pools; extra full-score consumers and insufficient compact storage fall back. Use GGML_SYCL_INDEXER_COMPACT to omit the full score allocation. |
| GGML_SYCL_MMID_MOE_TILE | 128 (default), 0 (off), or 1-4096 | MoE chain tiling. Process this many 32-route expert tiles per batch with one shared MMID schedule and reusable gate/up scratch. Supports matched SwiGLU chains with at least 32 tokens; unsupported cases retain the existing path. Graph allocator reservations are unchanged. |
| GGML_SYCL_MMID_SWIGLU_PACK | 1 (default) or 0 | Fuse SwiGLU into down-input packing within the tiled MoE path. Set to 0 for separate kernels. |
| GGML_SYCL_MMID_GATE_UP_PACK | 2 (default), 0 (off), or 1 | Fuse matching gate/up projections, SwiGLU and down-input packing within the tiled MoE path. Supports every format the ESIMD grouped GEMM decodes as gate/up weights (IQ3_S, IQ3_XXS, IQ2_S, IQ4_NL, IQ4_XS, Q8_0, Q5_0, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) with the tuned F16 XMX configuration. 1 uses default register allocation for comparison; 2 requests 256 GRF (recommended for the tested IQ3_S workload). This producer includes SwiGLU packing independently of GGML_SYCL_MMID_SWIGLU_PACK. Graph allocator reservations are unchanged. |
| GGML_SYCL_MMID_INT8 | 0 (default), 1, 2 or 3 | Expert weights on the int8 XMX units (Xe2, Xe-HPC) in the grouped `MUL_MAT_ID` GEMM and the tiled MoE chain, for the formats whose values are exact int8 codes with one scale per 32 values: IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, Q8_0, Q5_0 and Q2_0 (the K-quants and IQ2_S have per-16 scales or a min and stay on f16). The codes decode straight to the int8 `dpas` operand; the activations are quantized to int8 with one scale per 32 values (q8_0), once per token in the tiled chain. 1: the f32 rescale every 32 values. 2: activation scales per 256 values and a deferred rescale (iq4_xs sub-scales folded into int32 sums; IQ4 only, other formats use 1); slower than 1 on B60, kept for comparison. 3: two-part split, each activation as a first int8 code and the remainder at 1/254 of its step as a second (two int8 planes and dpas, combined as 254 p_hi + p_lo in int32): about 15 bits a block, as accurate as the f16 path (Qwen3.8-Flash-Next KL divergence 0.0109 vs the f16 run-to-run 0.0106, mode 1: 0.0179) but on B60 slower than the f16 paired kernels (pp4096 -4%). Within the tiled chain the gate and up projections run in one paired int8 kernel that writes the down projection's input as int8 (or f16 when the down weights have no int8 decode). On B60 the MoE kernels of an IQ4 chain take 20-24% less time than the unpaired f16 ones (4-8% less than the paired f16 ones); Qwen3.8-Flash-Next UD-IQ4_XS pp4096 +1.5%. Quantizing the activations to int8 adds error: KL divergence vs the f16 path about twice the f16 run-to-run noise (Qwen3.6-35B-A3B IQ4_XS down weights). |
| GGML_SYCL_MMID_INT8_PAIR | 1 (default) or 0 | With `GGML_SYCL_MMID_INT8`, compute the tiled MoE chain's gate and up projections in one paired int8 kernel with SwiGLU and the down input's quantization in its epilogue. 0 runs them as two int8 GEMMs with an f32 activation buffer and a separate SwiGLU pack. |
| GGML_SYCL_MMID_GATE_UP_REDUCE_REUSE | 1 (default) or 0 | Reuse one shared K-split reduction buffer for gate then up in the 256-GRF paired producer. Retain reduced gate values in registers. IQ3_S shared memory falls from 18 KiB to 14 KiB per workgroup; adds synchronization between the reductions. |
| GGML_SYCL_MMID_ESIMD | 0, 1 (default), 2 | The `MUL_MAT_ID` grouped XMX dequant-GEMM and the fused MoE gate/up GEMM as ESIMD kernels that dequantize the weights straight into the `dpas` register operands, with no shared local memory image of them, from either weight layout (the per-expert reorder or the canonical blocks). The grouped GEMM stands in for the 8x16x16 sub-group-16 combination of f16 or bf16 (Xe2, Xe-HPC) and for the 8x8x16 sub-group-8 one (Xe-HPG: Arc A-series, ARL-H; there it works on 16 rows a thread and reads with 1D block loads, since that architecture has half the register file and no 2D block loads); the fused gate/up GEMM covers the f16 sub-group-16 combination only. While they are on, a grouped call whose weight type they cover is moved to that combination from any other shape of its type and sub-group size, whatever `GGML_SYCL_XMX_GATHER_SHAPES` allows, because the shape bits choose among `joint_matrix` tiles and the ESIMD kernels tile on their own. A call they decline runs that combination's `joint_matrix` kernel. 0 uses the `joint_matrix` kernels, 1 the ESIMD ones, 2 the ESIMD ones summing K in the `joint_matrix` kernel's order (bit-identical output for f16; slower). An AOT build gets their 256-register file through `-ze-opt-enable-auto-large-GRF-mode` (set by the CMake build). |
| GGML_SYCL_MMID_SCHED | decimal bitmask, 1 (default) | Tuning bits for the `MUL_MAT_ID` grouped XMX dequant-GEMM: how its tile schedule is built, and how its tiles are shaped. Only bit 1 (device schedule) is on by default, as on master; `0` selects the host-built schedule, which stays the correctness oracle. The tile and weight-stage bits (64 and up) apply to the f16 8x16x16 combination of `GGML_SYCL_XMX_GATHER_SHAPES` only; other combinations run the plain tile. The device schedule (bit 1) needs a combination with 32-column tiles.<br>* 1: build the tile schedule on the device, so the host never drains the queue to read the routing back.<br>* 2: skip the slice-width heuristic, which the device arm cannot ask because the routing is not on the host.<br>* 4: read the device schedule back and check it against the host one.<br>* 8: run both arms and compare the output bitwise.<br>* 16: keep the host schedule, but pad it to the device arm's bound, to separate the cost of the wider launch from the cost of building the schedule on the device.<br>* 32: pack B at the tile's own first row instead of at a tile-aligned slot, so the packed-B buffer holds one column per routed row rather than one per tile slot.<br>* 64: give a work-group 32 rows of the output instead of 16. A work-group streams the whole packed-B tile of its column group, so half as many row-groups is half the packed-B read traffic; the kernel is L3-bound on that re-read. The cost is register pressure (8 accumulator tiles instead of 4), 4 KiB more shared local memory per work-group, and half the work-groups, so measure it rather than assume it.<br>* 128: build the 32-row kernel of bit 64 with 256 registers per thread instead of 128. Only that kernel; the 16-row one always keeps the default. 8 accumulator tiles is about 64 of 128 registers before anything else, so this is the lever to pull if the profiler reports register spilling. 256 registers halve the threads a vector engine can hold, which is free only while shared local memory is already the tighter limit on how many work-groups fit. Has no effect unless bit 64 is also set.<br>* 256: give a work-group 64 rows instead of 16, one step further than bit 64. This kernel is always built with 256 registers per thread, whatever bit 128 says: 16 accumulator tiles are about 128 of 128 registers on their own, so 128-register mode would spill for certain. Shared local memory goes to 24 KiB per work-group (16 for the staged weights, 8 for the K-split buffer, which stays 16 rows wide). Wins over bit 64 when both are set. Bit 64 moved L3 read traffic by far less than the halved packed-B re-read predicted, so most of that traffic is not the packed-B re-read and this bit is unlikely to repay its registers; measure it.<br>* 512: stage the raw quantized weight bytes through shared local memory. A lane owns one row, so the lane-to-lane stride of every weight field is a whole row of blocks: each of the format's streams touches one cache line per lane to deliver a handful of bytes, and the same line then serves the 8 k steps of its superblock but is evicted by the ~32 KiB of packed B that streams past in between. With this bit the lanes of a sub-group instead copy one stored block of every row of the M tile into shared local memory cooperatively -- contiguous runs, so one line per run rather than one line per lane -- and then decode their own row out of it, which also makes the block resident for all of its k steps. The quantized bytes are staged, not the dequantized halves: one row costs one block (110 B for iq3_s) instead of 8 k steps of 32 f16, so the cost is `FG_KSPLIT * rows * sizeof(block)`, 6.9 KiB at 16 rows and 13.8 KiB at 32 for iq3_s, on top of the 12 and 16 KiB the work-group already asks for. Both the reordered (SoA) and the canonical layout are staged, and every weight format the grouped GEMM decodes is covered. Not offered on the 64-row tile of bit 256, which already asks for 24 KiB, and not on the plain non-grouped fused GEMM, which is not the kernel the weight gather dominates. Shared local memory per work-group is what limits how many of them a vector engine holds, so this trades occupancy for L3 read traffic; measure it.<br>* 1024: software pipeline the weight stage. A k step today stages its weights into shared local memory, waits on a barrier, then loads them as matrix tiles: no weight load ever overlaps a multiply-accumulate, which is what this kernel looks like in a profile -- the execution units are idle about 92 percent of the time while neither the arithmetic nor the bandwidth is the limit. With this bit the staged tile is doubled and the stage of k step n+1 goes into the second copy while the multiply-accumulates of step n read the first, so the barrier before a step publishes the copy the previous step staged instead of the copy its own matrix loads are about to read. One barrier per k step instead of two. Shared local memory per work-group goes from 12 to 16 KiB at 16 rows and from 16 to 24 KiB at 32 rows: 16 KiB is what bit 64 asks for today and that measured faster, 24 KiB is what bit 256 asks for and that measured slower, so measure the 16-row tile first. Not offered on the 64-row tile of bit 256, which would go to 40 KiB, and not combined with bit 512, which adds back the barrier this bit removes; when either is selected this bit is ignored.<br>* 2048: hold one stored weight block in registers across all of its k steps. A k step is 32 weight values, but a superblock format stores 256 of them together, so 8 consecutive k steps read the same stored block and today each of them re-issues all of the format's global reads for it -- about 32 KiB of packed B streams past in between, which evicts the lines. With this bit the k loop walks stored blocks instead of k steps: the block's fields are read once into registers and each of its 8 sub-blocks is decoded from there. This is the same temporal reuse bit 512 buys, without the shared local memory round trip and without its barrier per block, so the two are never combined and bit 512 wins when both are set; bit 1024 is ignored as well. Bit 128 chooses the register count here as it does everywhere else: at 256 registers the kernel measured no spill at all, but 256 registers halve the threads a vector engine holds and that cost more than the removed re-reads saved, and at 128 registers an iq3_s superblock is 110 bytes a lane on top of the accumulators and it spills. Reordered (SoA) weights only -- the canonical layout keeps the single-shot weight stages -- and not on the 64-row tile of bit 256, where a lane owns four rows and so four blocks at once. Register pressure is the whole risk here: the block is 110 bytes for iq3_s, 144 for q4_K, 176 for q5_K and 212 for q6_K, doubled on the 32-row tile of bit 64 where a lane owns two rows, so a format may still spill at 256 registers; measure it per format. Formats with 32 values per block (iq4_nl, q8_0) store one k step per block, so the bit changes nothing for them.<br>* 4096: hold only the cheap streams of a stored weight block in registers, and keep re-reading the wide ones per k step. Bit 2048 removes every re-read of a block by holding all of it, which for iq3_s is 110 bytes, about 28 registers a row on top of the 52 the accumulators and the matrix operands already take. That does not fit in 128 registers, because the sub-block loop is fully unrolled -- deliberately, since a runtime sub-block index would put the block in scratch memory -- so the whole block stays live across eight decode and multiply-accumulate sequences. But a stream is not re-read in proportion to its width: every stream of the block is re-read once per k step whatever its size, so the 6 bytes of iq3_s metadata remove as many re-reads as its 64 bytes of quants do. This bit caches the streams that cost at most 4 registers a block and leaves the rest streaming. For iq3_s that is the metadata (the superblock scale and the packed sub-block scales) and qh, which is one byte per k step: 4 registers a row, and half of the block's 32 global reads removed. For q4_K, q5_K and q6_K it is the scales and the superblock scale factors, 5 registers a row. qs, signs, and the wide qh of q5_K and q6_K keep being read per k step, from the same addresses the uncached path reads them. Unlike bit 2048 this does not force 256 registers per thread -- fitting in 128 is the point of it -- but bit 128 still selects 256 if you want to measure both. Reordered (SoA) weights only, not on the 64-row tile of bit 256, and never combined with bits 512, 1024 or 2048; bit 2048 wins when both are set, being the wider variant of the same idea. Formats with 32 values per block (iq4_nl, q8_0) store one k step per block, so there is no re-read to remove and they keep the plain kernel.<br>* 32768: lay the staged weight tile out as whole 8x16 matrix tiles instead of row major. A sub-group multiplies its 16 rows as two 8x16 matrix tiles a k step, and each tile is loaded out of shared local memory with the tile's row stride, which is 32 halves: the 16 halves a tile row needs are half of that stride, so a tile is not one contiguous run and the load costs one scalar 32-byte message per row. That is 32 messages a k step, more than half of every memory message the k loop issues, on data the same thread wrote a few instructions earlier. With this bit the image holds each 8x16 tile as 256 contiguous bytes, so a tile loads in one message and the k loop issues 4 of them instead of 32. The decode writes its 32 halves into registers first and stores them as the two runs the tiled layout puts them in, so no weight format's decode changes. Shared local memory does not move: the same halves are written and read, only at different addresses, and the barriers that publish the tile are the same. Offered on all three tile widths and with bits 512 and 1024, but not with bits 2048 or 4096, which hold a stored block in registers already and spill at 128 registers; when either is set this bit is ignored.<br>* 65536: hold the iq3_s lookup table in shared local memory, one copy per work-group. The iq3_s weight decode reads 8 table entries per k step per lane, at indices taken from the quantized bytes, so the lanes diverge and the compiler emits 8 stateless 64-bit-addressed gathers plus 8 64-bit address builds per k step, in a loop body of about 640 instructions. That decode is the larger half of this kernel -- with the multiply-accumulates skipped it is 58 percent of the time, and its execution units are still 89 percent idle, so it is waiting on memory rather than computing. The table is 512 dwords, 2 KiB, small enough for a work-group to hold all of it: the 64 work items copy it once at kernel entry, one barrier publishes it, and every gather after that is 32-bit addressed and never leaves the subslice. Checked offline with ocloc on the real kernel: the 8 `load.ugm.d32.a64` in the k loop become 8 `load.slm.d32.a32`, the 8 64-bit address builds go with them, and the copy is one 14-instruction loop and one work-group barrier before the k loop. The copy is once per kernel, not per k step and not per stored block. The cost is 2 KiB of shared local memory per work-group, which is what limits how many of them a vector engine holds here: the 16-row tile goes from 12 to 14 KiB, so floor(128/12) = 10 resident work-groups become floor(128/14) = 9; the 32-row tile of bit 64 goes from 16 to 18 KiB (8 to 7) and the 64-row tile of bit 256 from 24 to 26 KiB (5 to 4). Bit 512 is the warning: it added about 7 KiB and a barrier per stored block and measured 31 percent slower, so this is a trade, not a free win. Both the reordered (SoA) and the canonical weight stage read the staged copy. iq3_s only -- it is the one format here whose table is both read per k step and small enough to stage -- and not combined with bits 2048 or 4096, whose decode keeps reading the table where it lives today. |
| GGML_SYCL_MOE_MMV_ROWS | 0 (default), 1, 2 or 4 | Output rows per sub-group in the reordered `MUL_MAT_ID` mat-vec used at decode. 0 chooses per weight type: 4 for Q8_0 and 2 for IQ4_NL on the plain path, 1 otherwise and on the fused-GLU path, where long rows measured slower with more. 1 is the original kernel; 2 and 4 force that value everywhere. Any other value means 0. |
| GGML_SYCL_MOE_ESIMD | 0, 1, 2, 3, 4 or 5 (default) | Reordered `MUL_MAT_ID` mat-vec at decode on ESIMD kernels that block-load the weights and read the f32 activation directly, so the q8_1 quantize of the activation is skipped. 0 keeps the sub-group kernels (`GGML_SYCL_MOE_MMV_ROWS`). 1: IQ4_NL and Q3_K expert weights. 2: also the IQ3_S and Q3_K gate and up weights with the SWIGLU fused. 3: the IQ3_S gate and up kernel quantizes the activation to int8 in SLM and uses dp4a (rows of at most 4096 columns). 4: the same kernel with each row's blocks split across 2 threads (`GGML_SYCL_IQ3_S_DP4A_KS`, 2 or 5) and 16 row groups per work-group (`GGML_SYCL_IQ3_S_DP4A_RG`), for rows of a multiple of 2 blocks. 5: IQ4_NL rows of exactly 20 blocks (640 columns) load all their blocks in one round, `GGML_SYCL_IQ4_NL_MOE_R` (1, 2 (default) or 4) rows per thread and `GGML_SYCL_IQ4_NL_MOE_WG` (8 (default) or 16) threads per work-group; same arithmetic as level 4. Not used when the routes are sorted by expert (`GGML_SYCL_MOE_REORDER`). Needs ESIMD (`GGML_SYCL_ENABLE_ESIMD`). At level 1 and up the persistent ESIMD kernels also take, when the shape fits: the IQ4_XS, IQ3_XXS and IQ2_S gate and up weights with the SWIGLU fused, the Q5_0 and Q2_0 down weights of 640 columns (int8 activation and dp4a), and Q8_0 expert weights (`GGML_SYCL_MOE_Q8_0_CFG` picks threads x rows per work-group: 24 = 2 x 4, default; 14, 22, 28, 44). To keep one type on the sub-group kernels, clear its bit in `GGML_SYCL_REORDER_TYPES`; Q2_0 is read in its canonical layout, so only level 0 turns it off. |
| GGML_SYCL_Q8_0_MMV_TAIL | 0 or 1 (default) | Reordered Q8_0 ESIMD mat-vec at 1-4 columns: process the blocks left over after the full 8-block stripes in 4- and 2-block stripes instead of one block at a time. Matters when the row length is not a multiple of 64 blocks (for example K=2560). 0 restores the one-block loop. |
| GGML_SYCL_Q8_0_MMV_SHAPES | 0 or 1 (default) | Reordered Q8_0 ESIMD mat-vec at one token: choose rows and threads per work-group by row length. Rows of 64 to 127 blocks (for example K=2560) take 4 rows on 4 threads, longer rows (for example K=6144) 2 rows on 16 threads; the tail stripes of `GGML_SYCL_Q8_0_MMV_TAIL` are always used. 0 keeps 2 rows on 8 threads for every row of 64 blocks or more. Rows shorter than 64 blocks and the multi-column kernels are not affected. |
| GGML_SYCL_FUSE_HC_PRE | 0, 1 or 2 (default) | Hyper-connection blocks (qwen4exp) at decode: run scale -> silu -> the Q8_0 up mat-vec -> the gated `DSV4_HC_PRE` as one kernel, two launches fewer per block. Needs the reordered Q8_0 weight and at most 4 tokens; otherwise the separate ops run. 2: one token with a 320-column weight runs an ESIMD kernel with `GGML_SYCL_HC_PRE_UP_NI` (1, 2 (default) or 4) embedding elements per thread and block loads of their rows. |
| GGML_SYCL_UPLOAD_QUEUE | -1 (default), 0 or 1 | Put staged host-to-device uploads on a separate in-order queue per device, ordered against the compute queue with same-device events only. -1 turns it on exactly when the platform is the Level Zero v2 adapter (the default of oneAPI 2026.1; `UR_LOADER_USE_LEVEL_ZERO_V2`): there a copy queued behind a barrier that waits on another device blocks the host, which serializes pipeline parallelism. On the v1 adapter the second queue costs that overlap instead, so it stays off. |
| GGML_SYCL_F32_MMV_ESIMD | 0 or 1 (default) | f32 mat-vec for one token (e.g. an f32 MoE router) on ESIMD: `GGML_SYCL_F32_MMV_KS` (2 (default), 4, 5 or 8) threads share a row, each loads its weight and activation chunks before the FMAs, partial sums meet in SLM. Rows of a multiple of 128 columns and at least 128 rows; otherwise the split-K kernel runs. Results agree with it to float rounding. |
| GGML_SYCL_F32_MV_TYPES | bitmask, default 3 | One-token mat-vecs of f32 weights (e.g. the qwen4exp MoE router and its fused epilogue and sibling forms) read a 16-bit copy of the weight, made on first use and kept with the weight buffer: half the bytes per token. Bit 0 (1) allows BF16, bit 1 (2) allows F16; the first allowed type the device supports is used (BF16 needs a compiler with the SYCL bfloat16 extension, as the other BF16 paths; F16 needs the `fp16` aspect), else the f32 weight is read. Sums stay f32. BF16 is exact for weights that were BF16 before conversion (the qwen4exp router is). 0 turns it off. |
| GGML_SYCL_BF16_MV | 0 or 1 (default) | One-token mat-vecs of BF16 weights (contiguous, not split across devices) use an ESIMD kernel that widens the weight to f32 and sums in f32. 0 uses the dequantize mat-vec, which converts the activation to f16 and sums in f16 when built with `GGML_SYCL_F16=ON`. F16 weights take the same kernel when their matmul requests F32 (`GGML_PREC_F32` on src1, as llama sets for weights stored narrow by `LLAMA_NARROW_WEIGHTS`). |
| GGML_SYCL_BF16X3_MIN_ROWS | non-negative integer, 128 (default) | A BF16 weight whose batched matmul requests F32 runs as one BF16 GEMM over the activation split exactly into three BF16 parts (the products are exact, the sums f32) when it has at least this many rows; fewer rows widen the weight to f32 instead, which is cheaper for small weights. |
| GGML_SYCL_DNN_FPMATH | `f16` (default with `GGML_SYCL_F16=ON`) or `strict` | Math mode of the oneDNN GEMMs. `f16` lets oneDNN round f32 operands to f16, except for matmuls that request F32 for src1; `strict` keeps every oneDNN GEMM in f32. |
| GGML_SYCL_Q8_0_GLU_ESIMD | 0 or 1 (default) | The fused {gate, up, SWIGLU} mat-vec pair of a dense FFN with reordered Q8_0 weights (the qwen4exp shared expert), one token, on ESIMD: both weights stream on the dense Q8_0 stripes against the f32 activation, without the separate q8_1 quantize launch of the MMVQ path. |
| GGML_SYCL_FUSE_GATE_VIEW | 0 or 1 (default) | Removal of an exclusive F32 CONT feeding a fused unary/multiply pair. Reads the original strided view directly and keeps its source live until the multiply. The shared producer layout and graph precision stay unchanged. Set 0 to restore the copy. |
| GGML_SYCL_FUSE_MATVEC_EPI | 0 or 1 (default) | An f32 mat-vec (one token, at most 512 rows) and the elementwise tail that only it feeds, as one ESIMD launch: SIGMOID, or ADD(bias) -> SOFTPLUS -> MUL(scale) (qwen4exp ssm beta and alpha gates, shared-expert gate). No-op reshapes in between are followed. |
| GGML_SYCL_FUSE_HC_POST_NORM | 0 or 1 (default) | The gated hyper-connection post (qwen4exp `hc_combine`) and the grouped RMS norm * gamma that the next hyper-connection mix runs on its output, as one kernel: a work-group per (stream, token) row writes both. Any token count. |
| GGML_SYCL_FUSE_HC_FFN_TAIL | 0 or 1 (default) | With GGML_SYCL_FUSE_HC_POST_NORM: when the hc_post combines an FFN output that is the MoE weighted sum of the expert outputs (plus the gated shared expert), the fused kernel computes that sum per element itself, so the MoE reduction and the shared-expert multiply-add never launch. 2 (diagnostic): the kernel computes the tail but the separate ops still run and keep their buffers. |
| GGML_SYCL_IQ3_S_PERSIST | 0 or 1 (default) | IQ3_S MoE gate/up (`GGML_SYCL_MOE_ESIMD` >= 4) with an activation shared by all experts: launch one thread per hardware thread slot (compute units x 8, in work-groups of 32; `GGML_SYCL_IQ3_S_PERSIST_WG` overrides the count) and let each walk whole (expert, row) units, so the activation is quantized once per work-group and the main loop has no barrier. |
| GGML_SYCL_IQ4_NL_PERSIST | 0 or 1 (default) | IQ4_NL MoE down with 640-column rows (`GGML_SYCL_MOE_ESIMD` >= 5): one thread per hardware thread slot walks (expert, row pair) units with a stride of the thread count (`GGML_SYCL_IQ4_NL_PERSIST_WG` overrides the work-group count, `_R` the rows per unit: 1, 2 (default) or 4); same arithmetic as level 5. |
| ZES_ENABLE_SYSMAN | 0 (default) or 1 | Support to get free memory of GPU by sycl::aspect::ext_intel_free_memory.<br>Recommended to use when --split-mode = layer |
| UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS | 0 (default) or 1 | Allow SYCL/Unified Runtime Level Zero device allocations larger than 4 GiB. llama.cpp's direct Level Zero allocation path requests the relaxed maximum-size limit itself when GGML_SYCL_ENABLE_LEVEL_ZERO=1. |
| GGML_SYCL_USM_SYSTEM | decimal bitmask, 0 (default) | Enable experimental support for [USM system allocations](https://github.khronos.org/SYCL_Reference/iface/usm_basic_concept.html#system-allocations). This requires an Intel Xe2+ GPU such as BMG or newer and is supported on Linux only, with CONFIG_DRM_XE_GPUSVM enabled; the device must report `usm_system_allocations`, and the bits do nothing if it does not.<br>* 1: back a SYCL buffer of 4 GiB or more with the system allocator instead of device memory. Needs enough host memory for the model weights and caches. This was the whole meaning of the variable when it was a boolean, so `GGML_SYCL_USM_SYSTEM=1` keeps its old behaviour.<br>* 2: **currently disabled and ignored** - gather a host-mapped weight on the device. A weight kept out of VRAM with `-ot <name>=CPU` is mapped from the model file and normally makes the scheduler run its `GET_ROWS` on the CPU, then stage the dense result to the device once per token. With this bit the backend claims that buffer type, so the gather runs on the device, reads the rows it needs straight out of host memory, and only the row indices cross the bus. Aimed at a per-layer embedding table far larger than VRAM, where the rows read are a small fraction of the result. The backend claims such a weight for `GET_ROWS` only: any other op that reads one is left where it was, because it would stream the whole weight across the bus every token. That also means those ops can no longer be offloaded by copy during prompt processing, so do not set this bit together with `-ot` overrides that keep expert weights on the host. |
| GGML_SYCL_USM_SYSTEM_PLACE_ON_GPU_DEVICE | 1 (default) or 0 | With `GGML_SYCL_USM_SYSTEM` bit 1, move each weight to device memory after it is uploaded. A copy leaves pages in host memory, and the GPU then reads them over PCIe for each token or takes slow page faults on the first one. Set to 0 to leave the placement to the driver. No effect on device allocations or on host-mapped weights. |
| GGML_SYCL_REORDER_ON_LOAD | 1 (default) or 0 | Convert the mat-mul weights to the reordered layout on the host while the model loads, so the device never holds the original layout and the first token does not wait for a conversion. Covers MoE expert weights (each expert slice on its own) of every type with a reordered expert layout, and 2D weights of type Q4_0, Q8_0, Q2_K to Q6_K, IQ3_S and IQ3_XXS, and on Xe2 GPUs also Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, IQ2_S and IQ2_XS with rows of a multiple of 256, in a `SYCL<n>_Reorder` buffer. Types without a reordered layout are stored as they are. Set to 0, or use `--no-repack`, to keep the weights in the original layout, which most kernels read slower. The MoE cache (`--moe-cache-mib`) converts Q8_0, Q5_0, Q3_K and IQ experts on the device when it uploads them, and keeps the other types in the original layout. |
| GGML_SYCL_DENSE_MV_MAX_COLS | 0 (default: 10 to 16 by type) | Most columns (tokens or streams at once) for which a reordered weight of type Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, IQ2_S or IQ2_XS takes the ESIMD mat-vec kernel. Wider batches take the GEMM path. |
| GGML_SYCL_VRAM_CHECK | 1 (default) or 0 | Workaround for BMG (Arc B-series) and PVC (Data Center GPU Max) GPUs, where the Level Zero driver accepts device allocations beyond VRAM and the overflow goes to system RAM with no error. Inference then runs many times slower, and host memory can be exhausted when a model does not fit (e.g. `-ngl 999`, see https://github.com/intel/compute-runtime/issues/1047). When enabled, a model or split buffer that does not fit in the device's free memory is refused and the model load fails with an error. On a multi-tile PVC card each tile is checked on its own. Set to 0 to disable. The former name `GGML_SYCL_BMG_VRAM_CHECK` is still honored when `GGML_SYCL_VRAM_CHECK` is not set. |
| GGML_SYCL_VRAM_MARGIN_MIB | MiB, 128 (default), 0 disables | Refuse any device allocation (model, compute and pool buffers) that would leave less than this much VRAM free, instead of letting the xe driver evict other buffers to host memory. Runs in addition to `GGML_SYCL_BMG_VRAM_CHECK`, which also counts allocated but not yet written memory on BMG. |

#### SYCL Graph Support

SYCL Graph support (`GGML_SYCL_ENABLE_GRAPH=1`) is limited to single-GPU workloads and may also depend on the model architecture and kernels in use.
Performance depends on how often a recorded graph can be reused, which will vary by workload.
For this reason, it is recommended to measure performance both with and without graphs enabled on your workloads.

To check whether graphs are supported for your workload, enable INFO logging (`-lv 4`) and look for `enabling SYCL graphs` or `disabling SYCL graphs`.
Support may differ between prefill and decode, so check the status for the phases that matter to you.
DEBUG logging (`-lv 5`) reports why graphs are disabled.

Recording a graph costs more time than one replay saves, so a graph only pays off when the same graph is used many times in a row.
The default `GGML_SYCL_GRAPH_RECORD_THRESHOLD` of 8 skips graphs that repeat only briefly. There are two scenarios where the default may need tuning:

1. Prompt processing with a small `--ubatch-size`: for ubatch sizes smaller than 32, it is recommended to use `256 / ubatch`.
   This prevents recording graphs that will only repeat briefly (the KV length changes every 256 tokens, so the same graph repeats for `256 / ubatch` chunks in a row).

2. Speculative decoding: with a `--spec-draft-n-max` larger than 8, use at least that option's value.
   In tests with a draft model, the default of 8 removed most of the slowdown for `--spec-draft-n-max` up to 8.

Then benchmark with your preferred tool, such as `llama-bench`.
For graph activity details (including reuse), set `GGML_SYCL_DEBUG=1` and look for `[SYCL-GRAPH]` messages.

### Flash-attention kernels

Attention dispatches on shape and hardware.

DPAS is the quantized path. q4_0 or q8_0 KV cache, decode and batches up to 31 tokens, Xe2 and newer only. It issues dpas straight on the quantized blocks and never materialises an f16 copy. vISA gets used here because joint_matrix has no s4 type.

oneDNN does XMX through SDPA but converts KV to f16 first, so it ends up on prefill: 32+ tokens and 1K+ keys. MKL is the prompt processing equivalent through oneMKL GEMM, also f16.

VEC/TILE are plain kernels with no XMX in them. They run when DPAS is off or the hardware doesn't support it.

joint_matrix belongs to the matmul GEMMs. Attention doesn't use it.

## Compile-time Flags

Pass these via `CXXFLAGS` or add a one-off `#define` to enable a flag on the spot.

| Name            | Function                                                                         |
|-----------------|----------------------------------------------------------------------------------|
| DEBUG_SYCL_POOL | Enable device memory pool logging on teardown. Useful for profiling allocations. |
| DEBUG_SYCL_MALLOC | Enable verbose per-call logging of device pool alloc/free operations. |
| GGML_SYCL_SUPPORT_VMM | Support to building with VMM code. Default is Yes. |

## Design Rule

- Open to all contributors.

- All code change should be useful to user:
    - Fix bug.
    - Add new function.
    - Improve the performance/usage.
    - Make code be easy to maintain.
    - ...

- Don't accept the codes of following cases:
    - Break legacy function.
    - Reduce the performance of legacy case in default.
    - Not completed work/the functionality cannot be demonstrated.

- Encourage to use environment variable to control features to be opened/closed.
    - User can evaluate the feature without rebuild the code.
    - Recommend the best features to user by setting them be opened as default.

- Design the code based on the published official releases of oneAPI packages: compiler, library, driver, OS kernel.

- Developers need to maintain the code they submit.

## Known Issues

- `Split-mode:[row]` is not supported.

- Missed the AOT (Ahead-of-Time) in building.
  - Good: Builds quickly, smaller size of binary file.
  - Bad: The startup is slow (JIT) in first time, but subsequent performance is unaffected.

## Q&A

- Error:  `error while loading shared libraries: libsycl.so: cannot open shared object file: No such file or directory`.

  - Potential cause: Unavailable oneAPI installation or not set ENV variables.
  - Solution: Install *oneAPI base toolkit* and enable its ENV through: `source /opt/intel/oneapi/setvars.sh`.

- General compiler error:

  - Remove **build** folder or try a clean-build.

- I can **not** see `[ext_oneapi_level_zero:gpu]` after installing the GPU driver on Linux.

  Please double-check with `sudo sycl-ls`.

  If it's present in the list, please add video/render group to your user then **logout/login** or restart your system:

  ```
  sudo usermod -aG render $USER
  sudo usermod -aG video $USER
  ```
  Otherwise, please double-check the GPU driver installation steps.

- Can I report Ollama issue on Intel GPU to llama.cpp SYCL backend?

  No. We can't support Ollama issue directly, because we aren't familiar with Ollama.

  Suggest reproducing on llama.cpp and report similar issue to llama.cpp. We will support it.

  It's same for other projects including llama.cpp SYCL backend.

- `Native API failed. Native API returns: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)`, `ggml_backend_sycl_buffer_type_alloc_buffer: can't allocate 3503030272 Bytes of memory on device`, or `failed to allocate SYCL0 buffer`

  You are running out of Device Memory.

  |Reason|Solution|
  |-|-|
  | The default context is too big. It leads to excessive memory usage.|Set `-c 8192` or a smaller value.|
  | The model is too big and requires more memory than what is available.|Choose a smaller model or change to a smaller quantization, like Q5 -> Q4;<br>Alternatively, use more than one device to load model.|

- `ggml_backend_sycl_buffer_type_alloc_buffer: can't allocate 5000000000 Bytes of memory on device`

  With the default `GGML_SYCL_USE_LEVEL_ZERO_API=1`, llama.cpp requests Level Zero's relaxed maximum-size allocation limit directly. If Level Zero support is disabled at build time or runtime and the allocation goes through SYCL/Unified Runtime instead, enable support for allocations larger than 4 GiB by:
  ```
    export UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
    set UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
  ```

- When I set `SYCL_CACHE_PERSISTENT=1` in running time, I meet crash.

  `SYCL_CACHE_PERSISTENT=1` is not recommended by llama.cpp SYCL backend.
  When cache is enabled, SYCL runtime will try to cache and reuse JIT-compiled binaries.

  We find some AI will tell user this cmd to speed up SYCL backend. It only speeds up the startup to skip the JIT process, instead of running speed.

  It will bring negative impact when the SYCL binary file is changed frequently in your running environment. The new & old codes mix will lead to crash.

  Compare to the benefit, it has brought more failed cases.
  If you are not familiar with the SYCL compiler principle of JIT and AOT, please don't use it.

  To restore, you need to remove the local cache: `~/.cache/libsycl_cache/` and execute `unset SYCL_CACHE_PERSISTENT` in running time.

- How to use iGPU and dGPU in same time?

  1. Detect the devices in your running time.
  ```
  source /opt/intel/oneapi/setvars.sh
  ./build/bin/llama-server --list-devices

  or
  ./build/bin/llama-cli --list-devices
  ./build/bin/llama-bench --list-devices
  ./build/bin/llama-completion --list-devices

  Available devices:
    SYCL0: Intel(R) Arc(TM) A770 Graphics (15473 MiB, 15473 MiB free)
    SYCL1: Intel(R) UHD Graphics 770 (59675 MiB, 44986 MiB free)
  ```

  The dGPU will be in the head of this list and iGPU will be the end.
  If not all GPUs are listed, please check the env var: ONEAPI_DEVICE_SELECTOR and unset it.

  2. Set the iGPU and dGPU

  Set the iGPU and dGPU by `./build/bin/llama-server --device SYCL0,SYCL1,SYCLxxx`.


### **GitHub contribution**:
Please add the `[SYCL]` prefix/tag in issues/PRs titles to help the SYCL contributors to check/address them without delay.

## TODO

- Review ZES_ENABLE_SYSMAN: https://github.com/intel/compute-runtime/blob/master/programmers-guide/SYSMAN.md#support-and-limitations
