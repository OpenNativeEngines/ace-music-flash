#pragma once

#include "weights.hpp"
#include "inference.hpp"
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

    /// Count scheduled operations in the last graph. Views and metadata changes do no arithmetic.
    GraphStats stats(const Weights &weights) const {
        GraphStats result;
        result.weight_bytes = weights.bytes();
        result.compute_bytes = ggml_backend_sched_get_buffer_size(model.sched, model.backends.backend);
        result.cpu_compute_bytes = ggml_backend_sched_get_buffer_size(model.sched, model.backends.cpu_backend);
        for (int i = 0; i < ggml_graph_n_nodes(model.graph); ++i) {
            auto *node = ggml_graph_node(model.graph, i);
            if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) continue;
            const auto assigned = ggml_backend_sched_get_tensor_backend(model.sched, node);
            if (assigned == model.backends.cpu_backend) {
                ++result.cpu_nodes;
                ++result.cpu_operations[ggml_op_name(node->op)];
            } else if (assigned == model.backends.backend) {
                ++result.vulkan_nodes;
            }
        }
        return result;
    }

    Model model{};

private:
    ggml_backend_ptr cpu;
    ggml_backend_sched_ptr scheduler;
};

} // namespace one::flash
