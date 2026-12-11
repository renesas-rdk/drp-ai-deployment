/*
 * extern "C" API over DrpAiRuntimeWrapper for use from Python ctypes.
 *
 * DrpAiRuntimeWrapper reports most failures only through its log and writes
 * input data without a bounds check. Each entry point here checks its
 * arguments, converts failures to a negative status code, and catches every
 * C++ exception so that none crosses the C boundary.
 */

#include "DrpAiRuntimeWrapper.h"

#include <fcntl.h>
#include <linux/drpai.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <tuple>
#include <vector>

namespace {

enum DrpaiStatus {
  DRPAI_OK = 0,
  DRPAI_E_ARG = -1,
  DRPAI_E_STATE = -2,
  DRPAI_E_LOAD = -3,
  DRPAI_E_IO = -4,
  DRPAI_E_EXCEPTION = -6,
  DRPAI_E_DTYPE = -7,
};

const char *const kDevicePath = "/dev/drpai0";

using NodeList = std::vector<std::tuple<std::string, size_t, InOutDataType>>;

struct Handle {
  DrpAiRuntimeWrapper rt;
  bool loaded = false;
  NodeList in;
  NodeList out;
};

Handle *as_handle(void *h) { return static_cast<Handle *>(h); }

int node_info(const NodeList &nodes, int idx, int *dtype, uint64_t *nbytes) {
  if (idx < 0 || idx >= static_cast<int>(nodes.size()) || dtype == nullptr || nbytes == nullptr) {
    return DRPAI_E_ARG;
  }
  *dtype = static_cast<int>(std::get<2>(nodes[idx]));
  *nbytes = std::get<1>(nodes[idx]);
  return DRPAI_OK;
}

/* Checks shared by calls that need a loaded model and a valid node index. */
int check_node(Handle *handle, const NodeList Handle::*list, int idx) {
  if (handle == nullptr) return DRPAI_E_ARG;
  if (!handle->loaded) return DRPAI_E_STATE;
  if (idx < 0 || idx >= static_cast<int>((handle->*list).size())) return DRPAI_E_ARG;
  return DRPAI_OK;
}

}  // namespace

extern "C" {

void *drpai_create(void) {
  try {
    return new (std::nothrow) Handle();
  } catch (...) {
    return nullptr;
  }
}

void drpai_destroy(void *h) {
  try {
    delete as_handle(h);
  } catch (...) {
  }
}

int drpai_load(void *h, const char *model_dir, uint64_t start_address) {
  try {
    Handle *handle = as_handle(h);
    if (handle == nullptr || model_dir == nullptr) return DRPAI_E_ARG;
    /* The wrapper keeps state from the first load, so a handle loads one model only. */
    if (handle->loaded) return DRPAI_E_STATE;
    if (!handle->rt.LoadModel(model_dir, start_address)) return DRPAI_E_LOAD;
    handle->in = handle->rt.GetInputInfo();
    handle->out = handle->rt.GetOutputInfo();
    handle->loaded = true;
    return DRPAI_OK;
  } catch (...) {
    return DRPAI_E_EXCEPTION;
  }
}

int drpai_num_inputs(void *h) {
  Handle *handle = as_handle(h);
  if (handle == nullptr) return DRPAI_E_ARG;
  if (!handle->loaded) return DRPAI_E_STATE;
  return static_cast<int>(handle->in.size());
}

int drpai_num_outputs(void *h) {
  Handle *handle = as_handle(h);
  if (handle == nullptr) return DRPAI_E_ARG;
  if (!handle->loaded) return DRPAI_E_STATE;
  return static_cast<int>(handle->out.size());
}

int drpai_input_info(void *h, int idx, int *dtype, uint64_t *nbytes) {
  Handle *handle = as_handle(h);
  if (handle == nullptr) return DRPAI_E_ARG;
  if (!handle->loaded) return DRPAI_E_STATE;
  return node_info(handle->in, idx, dtype, nbytes);
}

int drpai_output_info(void *h, int idx, int *dtype, uint64_t *nbytes) {
  Handle *handle = as_handle(h);
  if (handle == nullptr) return DRPAI_E_ARG;
  if (!handle->loaded) return DRPAI_E_STATE;
  return node_info(handle->out, idx, dtype, nbytes);
}

int drpai_set_input(void *h, int idx, const void *data, uint64_t nbytes) {
  try {
    Handle *handle = as_handle(h);
    int status = check_node(handle, &Handle::in, idx);
    if (status != DRPAI_OK) return status;
    /* SetInput() reads the full node size from the pointer, so a short buffer is rejected here. */
    if (data == nullptr || nbytes != std::get<1>(handle->in[idx])) return DRPAI_E_ARG;
    switch (std::get<2>(handle->in[idx])) {
      case InOutDataType::FLOAT32:
        handle->rt.SetInput(idx, static_cast<const float *>(data));
        return DRPAI_OK;
      case InOutDataType::FLOAT16:
        handle->rt.SetInput(idx, static_cast<const uint16_t *>(data));
        return DRPAI_OK;
      default:
        return DRPAI_E_DTYPE;
    }
  } catch (...) {
    return DRPAI_E_EXCEPTION;
  }
}

int drpai_run(void *h, int freq_index) {
  try {
    Handle *handle = as_handle(h);
    if (handle == nullptr) return DRPAI_E_ARG;
    if (!handle->loaded) return DRPAI_E_STATE;
    /* Run() returns void and reports a timeout or driver error only in its log. */
    handle->rt.Run(freq_index);
    return DRPAI_OK;
  } catch (...) {
    return DRPAI_E_EXCEPTION;
  }
}

int drpai_get_output(void *h, int idx, void *dst, uint64_t nbytes) {
  try {
    Handle *handle = as_handle(h);
    int status = check_node(handle, &Handle::out, idx);
    if (status != DRPAI_OK) return status;
    if (dst == nullptr || nbytes != std::get<1>(handle->out[idx])) return DRPAI_E_ARG;
    void *src = std::get<1>(handle->rt.GetOutput(idx));
    if (src == nullptr) return DRPAI_E_IO;
    /* GetOutput() reuses its host buffer on the next call, so copy before returning. */
    std::memcpy(dst, src, nbytes);
    return DRPAI_OK;
  } catch (...) {
    return DRPAI_E_EXCEPTION;
  }
}

uint64_t drpai_area_start(void) {
  int fd = ::open(kDevicePath, O_RDWR);
  if (fd < 0) return 0;
  drpai_data_t area{};
  int ret = ioctl(fd, DRPAI_GET_DRPAI_AREA, &area);
  ::close(fd);
  return ret == -1 ? 0 : static_cast<uint64_t>(area.address);
}

}  /* extern "C" */
