#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Build into a private directory. Add its parent to PYTHONPATH before starting vLLM.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
dest="${1:?provide an output directory}/vllm_gr_sid_mlp_ext"
mkdir -p "$dest"
dest="$(cd "$dest" && pwd)"
c="${ASCEND_HOME_PATH:?source the CANN environment}"
t="$c/aarch64-linux/tikcpp/tikcfw"
for rows in 128 512; do
    bisheng -x asc --npu-arch=dav-2201 -O2 -std=c++17 -I"$t" -I"$t/impl" \
      -I"$t/interface" -I"$t/lib" -I"$c/include" -I"$c/aarch64-linux/include" \
      -L"$c/lib64" -lruntime -lascendcl -fPIC -shared "$src/gate_$rows.asc" \
      -o "$dest/libgate_$rows.so"
done
torch_dir=$(python -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent)')
npu_dir=$(python -c 'import torch_npu,pathlib; print(pathlib.Path(torch_npu.__file__).parent)')
abi=$(python -c 'import torch;print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
g++ -std=c++17 -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI="$abi" \
  -I"$torch_dir/include" -I"$torch_dir/include/torch/csrc/api/include" -I"$npu_dir/include" \
  -I"$npu_dir/include/third_party/acl/inc" -I"$c/include" \
  -I"$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')" \
  "$src/op.cpp" -L"$torch_dir/lib" -L"$npu_dir/lib" -L"$c/lib64" -L"$dest" \
  -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$torch_dir/lib:$npu_dir/lib" \
  -ltorch_npu -ltorch_cpu -ltorch -lc10 -lascendcl -lgate_128 -lgate_512 -o "$dest/libsid_mlp.so"
cp "$src/binding.py" "$dest/__init__.py"
