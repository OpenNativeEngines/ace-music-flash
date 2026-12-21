#pragma once

#include "weights.hpp"
#include <backend.h>
#include <ggml-cpu.h>
#include <algorithm>

namespace one::flash {

/// Keep the selected device and the CPU scheduler for unsupported operations distinct.
template<class Model>
class Graph {
public:
    Graph(ggml_backend_t device, int nodes) {
        const auto type = ggml_backend_dev_type(ggml_backend_get_device(device));
        if (type != GGML_BACKEND_DEVICE_TYPE_CPU) {
            cpu.reset(ggml_backend_cpu_init());
            if (!cpu) throw std::runtime_error("Cannot initialize CPU operators");
            ggml_backend_cpu_set_n_threads(cpu.get(), backend_cpu_n_threads());
        }
        model.backends = {device, cpu ? cpu.get() : device, bool(cpu)};
        scheduler.reset(backend_sched_new(model.backends, nodes));
        model.sched = scheduler.get();
    }

    ~Graph() {
        ggml_backend_sched_reset(model.sched);
        if (model.graph_ctx) ggml_free(model.graph_ctx);
    }

    Model model{};

private:
    ggml_backend_ptr cpu;
    ggml_backend_sched_ptr scheduler;
};

} // namespace one::flash
