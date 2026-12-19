// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" int launch_nz128(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*);
extern "C" int launch_nz512(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*);

namespace {
at::Tensor nz_head(const at::Tensor& x, const at::Tensor& w, at::Tensor buf) {
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 2048 &&
                  (x.size(0) == 128 || x.size(0) == 512),
              "expected [128 or 512, 2048]");
  TORCH_CHECK(w.dim() == 2 && w.size(0) == 12288 && w.size(1) == 2048,
              "expected gate/up projection");
  TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 &&
                  x.device() == w.device() && x.device() == buf.device(),
              "requires one assigned NPU");
  c10::DeviceGuard guard(x.device());
  for (const auto* t : {&x, &w, static_cast<const at::Tensor*>(&buf)}) {
    TORCH_CHECK(t->is_contiguous() && t->scalar_type() == at::kBFloat16 &&
                    t->storage_offset() == 0,
                "expected contiguous BF16 at storage start");
  }
  int fmt = at_npu::native::get_npu_format(x);
  int sf = at_npu::native::get_npu_format(buf);
  TORCH_CHECK((fmt == 0 || fmt == 2) && (sf == 0 || sf == 2) &&
                  at_npu::native::get_npu_format(w) == 29,
              "expected ND input, NZ weight, ND scratch");
  TORCH_CHECK(buf.numel() >= 20 * 128 * (x.size(0) == 128 ? 2 * 128 : 2 * 256),
              "short workspace");
  at::assert_no_overlap(x, buf);
  at::assert_no_overlap(w, buf);
  auto y = at::empty({x.size(0), 6144}, x.options());
  auto stream = c10_npu::getCurrentNPUStream(x.device().index()).stream();
  auto launch = [x, w, y, buf, stream]() -> int {
    const auto m = x.size(0);
    auto fn = m == 128 ? &launch_nz128 : &launch_nz512;
    return fn(stream, static_cast<uint8_t*>(x.data_ptr()),
              static_cast<uint8_t*>(w.data_ptr()),
              static_cast<uint8_t*>(y.data_ptr()),
              static_cast<uint8_t*>(buf.data_ptr()));
  };
  at_npu::native::OpCommand::RunOpApi("SidNzHead", launch);
  return y;
}
}  // namespace
TORCH_LIBRARY(gr_sid_mlp, m) {
  m.def("head(Tensor x, Tensor w, Tensor(a!) workspace) -> Tensor");
}
TORCH_LIBRARY_IMPL(gr_sid_mlp, PrivateUse1, m) {
  m.impl("head", TORCH_FN(nz_head));
}
